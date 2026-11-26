// The prefix cache, end to end on the model: a request that starts from a cached prefix must give what the same
// request gives read cold (no cache), bit for bit (greedy tokens and every top-20 logprob), for every way a
// conversation picks up.
//
//   dromos_prefix_check MODEL_DIR [N] [REPEATS]
//   LX_BATCH_INVARIANT=1 dromos_prefix_check MODEL_DIR [N] [REPEATS]     the same, with the batch-invariant maths
//
// N tokens are generated per request (16 by default). The system turn's instructions are a paragraph REPEATS times
// (30 by default, about 2,700 tokens of prompt with the tools); 150 puts every prompt past 8,000 tokens, where
// Metis-1.7's rope depends on where each step ends (METIS17.md, "Past the base context").
//
// The prompts are a Studio-shaped conversation rendered by the model's own chat template: a system turn of
// instructions and tool definitions, then turns. Engine A (cache on, a store on disk in a fresh folder) runs
//   1. the first message, then a prefill-only request for the conversation with its reply and an empty next message,
//      as the server sends once a reply ends (server.cpp, NextTurns);
//   2. the next turn (the reply, then a new message), which restores at the reply's end;
//   3. a new conversation with the same system turn, which restores at its end;
//   4. a prefill-only request for a third turn, then that turn, which restores where the prefill stopped;
//   5. the tool loop's next round (the first reply and a tool result), which restores at the reply's end too.
// Engine B (cache off) reads each of them cold. Engine C (cache on, the same folder, nothing in memory) runs turn 2
// again from the disk. Exit status 1 when a path differs.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/config.h"
#include "runtime/engine.h"
#include "runtime/plan.h"
#include "text/tokenizer.h"

using namespace lx;
using namespace lx::runtime;

namespace {

struct Run {
  std::vector<int32_t> tokens;
  std::vector<std::vector<std::pair<int32_t, float>>> top;  // per token: the top-20 logprobs
  RequestResult result;
};

Run run(Engine& engine, std::vector<int32_t> prompt, int max_tokens, bool prefill_only = false) {
  GenerateRequest req;
  req.prompt = std::move(prompt);
  req.max_tokens = max_tokens;
  req.sampling.temperature = 0.0f;
  req.sampling.logprobs = true;
  req.sampling.top_logprobs = 20;
  req.thinking = false;
  req.prefill_only = prefill_only;
  Run out;
  std::promise<RequestResult> done;
  RequestCallbacks cb;
  cb.on_token = [&out](const TokenDelta& d) {
    if (d.token >= 0) {
      out.tokens.push_back(d.token);
      out.top.push_back(d.top);
    }
  };
  cb.on_finish = [&done](const RequestResult& r) { done.set_value(r); };
  engine.submit(std::move(req), std::move(cb));
  out.result = done.get_future().get();
  if (out.result.reason == FinishReason::Error) throw std::runtime_error("a request failed: " + out.result.error);
  return out;
}

// Top-20 KL(cold || cached) at one position, over the cold run's top 20 (the cached run's mass outside them is the
// floor of what it gives them).
double top_kl(const std::vector<std::pair<int32_t, float>>& cold, const std::vector<std::pair<int32_t, float>>& warm) {
  std::map<int32_t, float> w;
  float floor = 0.0f;
  for (const auto& [id, lp] : warm) {
    w[id] = lp;
    floor = std::min(floor, lp);
  }
  double kl = 0.0;
  for (const auto& [id, lp] : cold) {
    const auto it = w.find(id);
    const double q = it == w.end() ? floor : it->second;
    kl += std::exp(lp) * (lp - q);
  }
  return kl;
}

int failures = 0;

// The same tokens and the same logprobs, bit for bit; when not, the tokens until they part, and the KL while the two
// read the same text.
void report(const char* label, const Run& warm, const Run& cold) {
  size_t same = 0;
  while (same < warm.tokens.size() && same < cold.tokens.size() && warm.tokens[same] == cold.tokens[same]) ++same;
  bool bits = same == warm.tokens.size() && same == cold.tokens.size();
  double kl_max = 0.0, kl_sum = 0.0;
  for (size_t i = 0; i < same; ++i) {
    bits = bits && warm.top[i] == cold.top[i];
    const double kl = top_kl(cold.top[i], warm.top[i]);
    kl_max = std::max(kl_max, kl);
    kl_sum += kl;
  }
  std::printf("%-58s cached %5d of %5d  %s  tokens %zu/%zu  top-20 KL mean %.2e max %.2e\n", label,
              warm.result.cached_tokens, warm.result.prompt_tokens,
              bits ? "bit-identical" : (same == cold.tokens.size() ? "same tokens  " : "DIFFERENT    "), same,
              cold.tokens.size(), same ? kl_sum / same : 0.0, kl_max);
  if (!bits) failures += 1;
}

std::string tools_json() {
  // A Studio-sized tool list: definitions long enough that the system turn spans several grid lines.
  std::string out = "[";
  for (int i = 0; i < 12; ++i) {
    if (i) out += ",";
    out += "{\"type\":\"function\",\"function\":{\"name\":\"tool_" + std::to_string(i) +
           "\",\"description\":\"Reads, writes or searches the learner's project files. Paths are relative to the "
           "project root and use forward slashes; the result says what changed and what to look at next.\","
           "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The "
           "file or folder, relative to the project root.\"},\"text\":{\"type\":\"string\",\"description\":\"What to "
           "write or search for.\"}},\"required\":[\"path\"]}}}";
  }
  return out + "]";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: [LX_BATCH_INVARIANT=1] dromos_prefix_check MODEL_DIR [N] [REPEATS]\n");
    return 2;
  }
  const std::string dir = argv[1];
  const int n = argc > 2 ? std::stoi(argv[2]) : 16;
  const int repeats = argc > 3 ? std::stoi(argv[3]) : 30;
  const MetisConfig config = load_config(dir);
  const CheckpointInfo checkpoint = inspect_checkpoint(dir);
  PlanRequest request;
  request.sequences = 2;
  request.context = repeats > 60 ? 16384 : 8192;
  const Plan plan = make_plan(query_device(0), config, checkpoint, request);
  const auto store = std::filesystem::temp_directory_path() / ("dromos-prefix-check-" + std::to_string(std::random_device{}()));

  std::string instructions;
  for (int i = 0; i < repeats; ++i)
    instructions += "You are the agent in a studio where people make things. Look before you change anything, call "
                    "independent tools together, and say in a sentence what you made and where it is. ";
  text::ChatOptions chat;
  chat.model_dir = dir;
  chat.thinking = false;
  chat.tools_json = tools_json();
  const auto msg = [](const char* role, std::string content) {
    text::Message m;
    m.role = role;
    m.content = std::move(content);
    return m;
  };
  const text::Message system = msg("system", instructions);
  const text::Message user1 = msg("user", "The learner sent this at 10:41 AM. Why do leaves look green? Explain it in a "
                                          "paragraph.");
  const text::Message user2 = msg("user", "The learner sent this at 10:44 AM. And what happens to them at night?");
  const text::Message user3 = msg("user", "The learner sent this at 10:49 AM. Thanks. One more: why do they fall?");
  const text::Message other = msg("user", "The learner sent this at 11:02 AM. Write a haiku about rivers.");

  EngineOptions cache_on;
  cache_on.prefix_cache = true;
  cache_on.prefix_dir = store.string();

  std::vector<int32_t> p1, p2, p3, p4, p5, ahead, warm4;
  Run r1, a2, a3, a4, a5, read_ahead, prefilled;
  {
    Engine a(dir, plan, cache_on);
    const text::Tokenizer* tok = a.tokenizer();
    if (!tok) throw std::runtime_error("the model folder has no tokenizer");
    text::ChatOptions before = chat;
    before.add_generation_prompt = false;
    p1 = tok->encode(text::render_chat({system, user1}, chat), true);
    r1 = run(a, p1, std::max(n, 96));  // long enough that its end is a cut of the next prompt
    text::Message reply = msg("assistant", tok->decode(r1.tokens, true));
    // The reply read ahead, as the server reads it once a reply ends.
    ahead = tok->encode(text::render_chat({system, user1, reply, msg("user", "")}, before), true);
    read_ahead = run(a, ahead, 1, true);
    p2 = tok->encode(text::render_chat({system, user1, reply, user2}, chat), true);
    a2 = run(a, p2, n);
    p3 = tok->encode(text::render_chat({system, other}, chat), true);
    a3 = run(a, p3, n);
    // A third turn, its conversation read while the learner writes it.
    text::Message reply2 = msg("assistant", tok->decode(a2.tokens, true));
    warm4 = tok->encode(text::render_chat({system, user1, reply, user2, reply2, msg("user", "")}, before), true);
    prefilled = run(a, warm4, 1, true);
    p4 = tok->encode(text::render_chat({system, user1, reply, user2, reply2, user3}, chat), true);
    a4 = run(a, p4, n);
    // The next round of a tool loop: the conversation with the reply and a tool result. It shares the read-ahead's
    // prefix up to the reply's end.
    p5 = tok->encode(text::render_chat({system, user1, reply, msg("tool", "{\"ok\": true}")}, chat), true);
    a5 = run(a, p5, n);
    const EngineStats st = a.stats();
    std::printf("engine A: %llu hits (%llu prefills), %llu tokens reused, %llu snapshots, %llu written to disk\n",
                static_cast<unsigned long long>(st.prefix_hits), static_cast<unsigned long long>(st.prefix_warm),
                static_cast<unsigned long long>(st.prefix_tokens_reused),
                static_cast<unsigned long long>(st.prefix_snapshots), static_cast<unsigned long long>(st.prefix_disk_writes));
  }
  std::printf("first reply: %zu tokens; read ahead: %d tokens held of %zu (%d restored)\n", r1.tokens.size(),
              read_ahead.result.prefilled_tokens, ahead.size(), read_ahead.result.cached_tokens);
  std::printf("prefill-only: %d tokens held of %zu (%d restored)\n", prefilled.result.prefilled_tokens, warm4.size(),
              prefilled.result.cached_tokens);

  Run c2;
  {
    Engine c(dir, plan, cache_on);  // a new process's memory, the same disk
    c2 = run(c, p2, n);
    const EngineStats st = c.stats();
    std::printf("engine C: %llu hits, %llu from disk\n", static_cast<unsigned long long>(st.prefix_hits),
                static_cast<unsigned long long>(st.prefix_disk_hits));
  }

  EngineOptions cache_off;
  cache_off.prefix_cache = false;
  Run b2, b3, b4, b5;
  {
    Engine b(dir, plan, cache_off);
    b2 = run(b, p2, n);
    b3 = run(b, p3, n);
    b4 = run(b, p4, n);
    b5 = run(b, p5, n);
  }

  std::printf("prompts: first %zu, next turn %zu, new conversation %zu, third turn %zu tokens\n", p1.size(), p2.size(),
              p3.size(), p4.size());
  report("next turn: restored at the reply's end, read ahead", a2, b2);
  report("new conversation: restored at the system turn's end", a3, b3);
  report("third turn: restored where the prefill stopped", a4, b4);
  report("next turn after a restart: restored from disk", c2, b2);
  report("tool loop's next round: restored at the reply's end", a5, b5);
  std::filesystem::remove_all(store);
  if (failures) std::printf("%d path(s) differ from a cold read\n", failures);
  return failures ? 1 : 0;
}
