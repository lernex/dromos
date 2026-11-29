// What the engine needs of a model, whichever architecture it is: Metis-1.6 (model/metis.h) or Metis-1.7
// (model/metis17.h). The engine schedules steps, samples and keeps prefix snapshots through this interface alone;
// what only one architecture has (1.6's speculative verify steps, its feature taps and decode program) stays on that
// class.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/config.h"
#include "cuda/kernels.h"
#include "model/traffic.h"

namespace lx {

namespace offload {
class ExpertOffload;
}
class ModelWeights;  // core/checkpoint.h
struct ModelFormats;  // model/metis.h

// One step: the new tokens of n_seq sequences, concatenated. Each sequence lives in a state
// slot; a slot's first step starts it from empty state, later steps continue it.
struct StepBatch {
  std::vector<int32_t> tokens;      // [T]
  std::vector<int32_t> cu_seqlens;  // [n_seq + 1], token offsets, starting at 0
  std::vector<int32_t> slots;       // [n_seq]
  // Rows whose input is an image's embeddings rather than their token's (Metis-1.7's <|image_pad|> runs, model/vision.h):
  // step tokens [at, at + count) take embeds, bf16 [count, hidden] in device memory that stays valid until the step's
  // work has run. Empty for text.
  struct ImageRows {
    int at = 0, count = 0;
    const void* embeds = nullptr;
  };
  std::vector<ImageRows> images;
};

class Model {
 public:
  virtual ~Model() = default;

  // Forgets a slot's state; its next step starts the sequence over.
  virtual void reset_slot(int slot) = 0;
  virtual int slot_length(int slot) const = 0;

  // A slot's complete state after its first `length` tokens, for the prefix cache: the bytes, a copy out and a copy
  // back. `dst` and `src` are device or pinned host memory; the copies run on `stream` in order with the steps. A
  // restore also gets the prefix's tokens (at least `length` of them): what a model keeps on the host about the text
  // so far (Metis-1.7's n-gram history) comes from them, so a snapshot holds device state alone.
  virtual size_t slot_state_bytes(int length) const = 0;
  virtual void save_slot(int slot, void* dst, int length, void* stream) = 0;
  virtual void restore_slot(int slot, const void* src, int length, const int32_t* tokens, void* stream) = 0;
  // Whether save_slot can take the slot as it stands: Metis-1.6 cannot while a speculative step's positions are
  // pending.
  virtual bool slot_saveable(int slot) const {
    (void)slot;
    return true;
  }
  // What a snapshot's bytes mean, for a store that outlives the process: the model's architecture and every
  // dimension that shapes its state. Two engines whose layouts differ never read each other's snapshots.
  virtual std::string state_layout() const = 0;

  // Runs one step. Writes f32 logits to `logits` (device): every token's row [T, V] when all_rows, otherwise each
  // sequence's last row [n_seq, V].
  virtual void forward(const StepBatch& batch, float* logits, bool all_rows, void* stream) = 0;

  // Text a sequence will feed in a later step: tokens[from, end) are coming, tokens[0, from) come before them. A model
  // that reads host memory for each token (Metis-1.7's n-gram tables) starts those reads now, behind the device's work
  // on the step before, and returns at once; a model that reads nothing of the kind ignores it.
  virtual void read_ahead(const std::vector<int32_t>& tokens, int from, int end) {
    (void)tokens;
    (void)from;
    (void)end;
  }

  // The largest verify step a speculative decoder may run (1 when the model has none).
  virtual int max_verify_tokens() const = 0;

  // What one decode step moves through memory with `context` cache positions per stream (model/traffic.h), and the
  // routing census behind its measured experts.
  virtual DecodeTraffic decode_traffic(int context) const = 0;
  virtual void set_expert_census(bool on) = 0;

  virtual int vocab_size() const = 0;

  // Turns on image input: steps may then carry image rows (StepBatch::images), whose token is `pad_token`. Returns false
  // when the model has no use for images (no vision routing in its checkpoint), and then changes nothing.
  virtual bool enable_images(int pad_token) {
    (void)pad_token;
    return false;
  }

  // Lines for the plan and doctor about where the model keeps what is not on the device (Metis-1.7's n-gram tables),
  // empty when everything is.
  virtual std::vector<std::string> placement_notes() const { return {}; }
};

// The model a config describes, on `weights` (which must outlive it), in `formats`. With `experts`, the routed experts
// run through the offload runtime. `dir` is the model folder (Metis-1.7 reads its n-gram tables from there).
std::unique_ptr<Model> make_model(const std::string& dir, const MetisConfig& config, const ModelWeights& weights,
                                  const ModelFormats& formats, int max_slots, int kv_capacity, int max_tokens,
                                  offload::ExpertOffload* experts, bool speculative);

}  // namespace lx
