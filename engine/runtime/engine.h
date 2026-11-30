// The engine: owns the model, the tokenizer and the plan, and runs continuous batching on one
// thread. Requests come in from any thread; each step packs the decoding sequences' tokens and
// the next chunks of waiting prompts into one model step, samples the sequences that produced a
// token, and streams each token back through the request's callback. Callbacks run on the engine
// thread, so they must only hand the data off (a queue, a socket buffer), never block.
#pragma once

#include <stdint.h>

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/config.h"
#include "model/image.h"
#include "model/traffic.h"
#include "runtime/plan.h"
#include "runtime/json_grammar.h"
#include "runtime/tool_grammar.h"
#include "text/tokenizer.h"

namespace lx::offload {
struct OffloadLoadOptions;
}  // namespace lx::offload

namespace lx::runtime {

constexpr int kMaxTopLogprobs = 20;

struct SamplingParams {
  float temperature = 1.0f;         // 0 is greedy
  float top_p = 1.0f;               // (0, 1]
  int top_k = 0;                    // 0 disables
  float min_p = 0.0f;               // 0 disables
  float repetition_penalty = 1.0f;  // 1 disables
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  uint64_t seed = 0;
  bool logprobs = false;            // report each token's log-probability
  int top_logprobs = 0;             // alternatives per token, 0 to 20 (needs logprobs)
};

struct GenerateRequest {
  std::vector<int32_t> prompt;      // the rendered prompt's token ids; at least one
  int max_tokens = 256;             // output tokens; clamped to the room left in the context
  SamplingParams sampling;
  std::vector<int32_t> stop_ids;    // extra ids that end the reply (the tokenizer's end ids always do)
  std::vector<std::string> stop_strings;  // end the reply when one appears; the text before it is kept
  bool thinking = true;             // the reply's reasoning is split off when true, as the template does
  // A thinking reply that samples its end of turn with the reasoning still open goes on instead: that token is taken
  // as the reasoning's end, once (think_close.h). False leaves the reply as the model wrote it.
  bool close_thinking = true;
  bool ignore_eos = false;          // keep going past end ids (benchmarks)
  // When set, the reply after its reasoning is a tool call the grammar allows (tool_choice required
  // or named). Needs a tokenizer.
  std::optional<ToolGrammarSpec> tool_grammar;
  std::string tools_json;           // the request's tools array (OpenAI shape): types each argument by its schema
  // response_format json_object or json_schema: the reply is a JSON value of that shape (see json_grammar.h).
  // Its thinking flag is the request's. Needs a tokenizer.
  std::optional<JsonFormat> json;
  // Read the prompt up to its last cut (prefix_cache.h: the last turn boundary, or grid line, before its end), keep the
  // state there, and generate nothing: the request ends as Prefilled. A client sends the next request's conversation
  // with an empty final message while the learner writes it, so the request that follows reads only the new message.
  // A request that arrives while this one is still reading, and shares what it has read, takes its place mid-read; one
  // that shares nothing and finds no slot free takes its slot (it only saves a later request time, so it never makes
  // a request that answers wait). One for a prefix already read, or already being read, ends at once.
  bool prefill_only = false;
  // The prompt's images, in order (model/image.h, prepare). Each takes the next run of images[i]->tokens
  // <|image_pad|> ids in the prompt, which must hold exactly as many as the images take. Needs an engine with
  // images on (Engine::images).
  std::vector<std::shared_ptr<const lx::vision::Image>> images;
};

// What one generated token brings to the caller. Text is what is now safe to show: the
// tokenizer holds back incomplete UTF-8, and the output parser splits reasoning, content and
// tool calls. A delta is produced for every token, so the token's own fields are always set.
struct TokenDelta {
  std::string reasoning;
  std::string content;
  std::vector<lx::text::ToolCall> tool_calls;  // calls completed by this token
  int32_t token = -1;
  std::string piece;                           // the token's own text, for logprobs
  float logprob = 0.0f;
  std::vector<std::pair<int32_t, float>> top;  // the most likely tokens, when logprobs are wanted
};

enum class FinishReason { Stop, Length, Cancelled, Error, Prefilled };

struct RequestResult {
  FinishReason reason = FinishReason::Stop;
  std::string error;                 // when Error
  int prompt_tokens = 0;
  int cached_tokens = 0;     // of prompt_tokens, those the prefix cache restored (from memory or disk), not read
  int prefilled_tokens = 0;  // a prefill-only request: the prompt's tokens now held, read or restored
  int completion_tokens = 0;
  double time_to_first_token = 0.0;  // seconds from submit to the first sampled token (0 if none)
  double seconds = 0.0;              // seconds from submit to the finish
  double first_token_at = 0.0;       // engine clock, seconds, for throughput over a set of requests
  double finished_at = 0.0;
  // Prompt-lookup speculation on this request (zero when it never ran a verify step): the verify steps, the draft
  // tokens proposed to them, and the draft tokens the target accepted.
  int spec_steps = 0;
  int spec_drafted = 0;
  int spec_accepted = 0;
  // The engine wrote the token that ends this reply's reasoning, in place of an end of turn the model sampled with the
  // reasoning open (think_close.h).
  bool think_closed = false;
};

// How far the prompt has been read, before the reply's first token. `processed` counts the tokens the prefix cache
// restored too, so it runs from `cached` to `total`; the new reading is (processed - cached) of (total - cached).
struct PrefillProgress {
  int total = 0;          // the prompt's tokens
  int cached = 0;         // restored from the prefix cache, not fed
  int processed = 0;      // read so far, the cached ones included
  double seconds = 0.0;   // since the request was submitted
};

struct RequestCallbacks {
  std::function<void(const TokenDelta&)> on_token;
  // When set: once as the request starts (processed == cached), then after each step that read part of its prompt,
  // once that step's work is done on the device, the last time with processed == total. A request set this way costs
  // its prefill steps a device sync each, so the host stops queueing ahead of them; a request without it costs nothing.
  std::function<void(const PrefillProgress&)> on_prefill;
  std::function<void(const RequestResult&)> on_finish;  // always called exactly once
};

struct EngineOptions {
  size_t max_queue = 4096;   // waiting requests beyond this are refused
  bool load_tokenizer = true;
  // Reuse the state of prompts already run: a new request starts from the longest cached prefix of
  // its tokens that ends on one of its cuts. Needs the model's slot state (LX_SLOT_STATE).
  bool prefix_cache = true;
  // Prompts are fed in pieces that end on their cuts (prefix_cache.h: multiples of this, in absolute positions, and
  // where a chat turn ends), and the state is kept at some of them. A request that starts from a snapshot then
  // computes exactly what a cold read computes. 0 feeds prompts in whole chunks, with no snapshots.
  int prefill_grid = 512;
  // The store on disk (prefix_store.h): where snapshots worth keeping go when the engine is idle, and where a request
  // the memory does not cover looks next. Empty: memory only. The budget bounds the folder, every model's together.
  std::string prefix_dir;
  uint64_t prefix_disk_bytes = 4ull << 30;
  // Prompt-lookup speculation for a lone decoding stream: its next tokens are drafted from its own text and checked
  // in one verify step (speculative.h, SpecDecoder::verify). Exact: greedy output is the plain output, and sampling
  // keeps the target's distribution. Off for offloaded plans. Several streams decode plainly.
  bool speculate = true;
};

struct EngineStats {
  uint64_t steps = 0;
  uint64_t decode_steps = 0;     // steps where every entry fed one token
  uint64_t prompt_tokens = 0;    // prompt tokens fed
  uint64_t generated_tokens = 0; // tokens sampled
  int running = 0;
  int waiting = 0;
  int slots = 0;
  uint64_t prefix_hits = 0;           // requests that started from a cached prefix
  uint64_t prefix_tokens_reused = 0;  // prompt tokens not fed because a cached prefix covered them
  uint64_t prefix_snapshots = 0;      // state snapshots taken
  uint64_t prefix_device_bytes = 0;   // snapshot bytes held now, in device memory and pinned host memory
  uint64_t prefix_host_bytes = 0;
  uint64_t prefix_disk_hits = 0;      // requests whose prefix came from the store on disk
  uint64_t prefix_disk_writes = 0;    // snapshots handed to it
  uint64_t prefix_disk_bytes = 0;     // what this model's snapshots hold there now
  uint64_t prefix_disk_entries = 0;
  uint64_t prefix_warm = 0;           // prefill-only requests
  uint64_t prefix_adopted = 0;        // requests that took over a prefill-only request mid-read
  uint64_t prefix_yielded = 0;        // prefill-only requests that gave their slot to a request that answers
  uint64_t constrained_steps = 0;     // sampling steps that had a JSON-constrained row
  uint64_t constrained_rows = 0;      // JSON-constrained rows sampled
  uint64_t constrained_sole = 0;      // rows where exactly one non-stop token was allowed (a jump could have fed it)
  uint64_t mask_samples = 0;          // steps timed for the constrained masks (the ring holds the last ones)
  double mask_us_p50 = 0.0;           // CPU time to build a step's constrained masks: median and 99th percentile
  double mask_us_p99 = 0.0;
  double grammar_compile_ms = 0.0;    // the last schema compiled (cache misses only)
  uint64_t spec_steps = 0;            // verify steps of a lone stream (prompt-lookup drafts checked in one step)
  uint64_t spec_drafted = 0;          // draft tokens those verify steps checked
  uint64_t spec_accepted = 0;         // draft tokens the target accepted
  uint64_t think_closed = 0;          // replies whose reasoning the engine closed (think_close.h)
};

class Engine {
 public:
  // Loads the checkpoint in model_dir in the plan's format (plan.weights: the file's own, or a conversion the
  // plan allowed), builds the model in the plan's formats and maths, and starts the scheduler. An offloaded plan
  // (plan.offload.enabled) runs the routed experts from the offload runtime: RAM, NVMe and a VRAM cache.
  Engine(const std::string& model_dir, const Plan& plan, const EngineOptions& options = {});
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  const lx::MetisConfig& config() const;
  const lx::text::Tokenizer* tokenizer() const;  // null when not loaded
  const Plan& plan() const { return plan_; }
  // Where an offloaded plan's experts live, in lines (empty for a resident plan).
  const std::string& placement() const;
  // One line for serve to print at startup: why speculation is off, or what it does while on. Empty when there is nothing
  // to say.
  const std::string& speculation_note() const;
  // What one decode step moves through memory at `context` cache positions per stream, in this engine's formats
  // (model/traffic.h). The roofline's numerator; an offloaded plan's experts are counted where they are not resident.
  lx::DecodeTraffic decode_traffic(int context) const;
  // The routing census behind the measured experts (metis.h): decode steps count their routed experts while it is on.
  void set_expert_census(bool on);
  // Whether requests may carry images (a vision tower loaded, the plan's room for it), and the token that stands for
  // an image's embeddings in a prompt (-1 when images are off). images_note says why they are off.
  bool images() const;
  int image_token() const;
  const std::string& images_note() const;

  // Queues a request. Throws std::invalid_argument for a request the engine cannot run (empty
  // prompt, a prompt longer than the context, out-of-range sampling values) and std::runtime_error
  // when the queue is full. Returns the request id.
  uint64_t submit(GenerateRequest request, RequestCallbacks callbacks);

  // Ends a request as Cancelled at the next step. Unknown or finished ids are ignored.
  void cancel(uint64_t id);

  EngineStats stats() const;

  // Seconds on the engine's clock (the timestamps in RequestResult use it).
  double now() const;

 private:
  struct Impl;

  Plan plan_;
  std::unique_ptr<Impl> impl_;
  std::atomic<uint64_t> next_id_{1};
};

// The offload runtime's options for a plan: the dense weights' target and the experts' format, the VRAM and RAM budgets,
// the CPU lane's share, and the LX_OFFLOAD_* knobs. Every offloaded run loads with them, spec-check included.
lx::offload::OffloadLoadOptions offload_options(const Plan& plan);

}  // namespace lx::runtime
