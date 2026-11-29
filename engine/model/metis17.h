// The Metis-1.7 forward pass (docs/METIS17.md), built from the kernel library and the n-gram memory on the host.
//
// A step runs both passes over the 24 layers: each layer reads its residual streams through a dynamic
// hyper-connection, runs its mixer (Mamba-3 or compressed attention, each pass its own weights), writes back, and does
// the same around the latent MoE (shared by the passes, routed per pass: top-8 in pass 0, up to 16 slots with null
// slots in pass 1). Pass 1 adds pass 0's streams layer by layer (the cross-pass highway). Two layers take the n-gram
// memory's values, which the host reads from its memory-mapped tables while the device runs the layers before them.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/config.h"
#include "cuda/kernels.h"
#include "model/metis.h"
#include "model/model.h"

namespace lx {

class NgramMemory;

class Metis17Model : public Model {
 public:
  // `dir` holds the n-gram tables (ngram_memory.safetensors and the canonical ids). With `experts`, the routed
  // experts run through the offload runtime instead of `weights`.
  Metis17Model(const std::string& dir, const MetisConfig& config, const ModelWeights& weights,
               const ModelFormats& formats, int max_slots, int kv_capacity, int max_tokens,
               offload::ExpertOffload* experts = nullptr);
  ~Metis17Model() override;
  Metis17Model(const Metis17Model&) = delete;
  Metis17Model& operator=(const Metis17Model&) = delete;

  void reset_slot(int slot) override;
  int slot_length(int slot) const override { return slot_len_[slot]; }
  size_t slot_state_bytes(int length) const override;
  void save_slot(int slot, void* dst, int length, void* stream) override;
  void restore_slot(int slot, const void* src, int length, const int32_t* tokens, void* stream) override;
  std::string state_layout() const override;
  void forward(const StepBatch& batch, float* logits, bool all_rows, void* stream) override;
  void read_ahead(const std::vector<int32_t>& tokens, int from, int end) override;
  int max_verify_tokens() const override { return 1; }
  DecodeTraffic decode_traffic(int context) const override;
  void set_expert_census(bool on) override;
  int vocab_size() const override { return cfg_.vocab_size; }
  bool enable_images(int pad_token) override;
  std::vector<std::string> placement_notes() const override;

  // The n-gram memory, for measurement (its gather statistics).
  NgramMemory& ngram();

  // The device memory a model of this shape allocates: every buffer of the constructor, each on a 256-byte boundary
  // in one arena (no allocation of its own, so none rounds up to the driver's 2 MiB pages), with the lossless BF16X
  // decode copies apart by the unit each belongs to (bf16x_copy_made), so a plan can leave some out. `held` is each
  // projection's format as the weights hold it (ModelWeights::held, or ModelWeights::layout before a load). With
  // `weights` (on the device) a copy is counted exactly, its overflow records too (a row with more outliers than its
  // patch slots, lx_bf16x_bytes); without them, at rows * lx_bf16x_row_bytes(K), which leaves the records out.
  struct Footprint {
    struct Copy {
      size_t bytes = 0;   // the copies' share of the arena
      size_t source = 0;  // the bf16 weights they decode to
    };
    size_t bytes = 0;                     // everything but the copies
    std::map<std::string, Copy> copies;  // by unit
    size_t copy_bytes() const;
    size_t total() const { return bytes + copy_bytes(); }
  };
  static Footprint footprint(const MetisConfig& config, const std::map<std::string, lx_wtype>& held,
                             const ModelFormats& formats, int max_slots, int kv_capacity, int max_tokens,
                             bool offloaded, const ModelWeights* weights = nullptr);
  // What the model took: the arena footprint sized, the bytes it handed out, and the bytes of any allocation of its
  // own a piece the arena had no room for took (0 when footprint counted every allocation).
  struct Arena {
    size_t size = 0, used = 0, outside = 0;
  };
  Arena arena() const;

  struct Impl;

 private:
  void stage(const StepBatch& b, void* stream);
  void gather_ngram(const StepBatch& b, void* stream);
  void run(int T, int n_seq, bool all_rows, float* logits, int part, void* stream);
  void launch(int T, int n_seq, bool all_rows, float* logits, int part, void* stream);

  MetisConfig cfg_;
  std::vector<int> slot_len_;
  std::vector<std::vector<uint32_t>> history_;  // per slot: the last canonical ids its n-gram keys read
  Impl* impl_;
};

}  // namespace lx
