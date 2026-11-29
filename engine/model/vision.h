// Metis-1.7's vision tower on the device: SigLIP2 so400m patch16 NaFlex without its pooling head (27 layers, 1152
// wide, 16 heads of 72), then the projector (2 x 2 pixel-unshuffle, fc1 4608 -> 1536, exact GELU, fc2 1536 -> 1536)
// into the LLM's width. docs/METIS17.md, "Images".
//
// The products are lx_gemm_w's in BF16, whatever format the LLM's weights are in: the tower and projector are BF16 in
// every published folder. LayerNorm, GELU and the attention within each tile are the vision kernels of kernels.h.
// The residual stream is float32 (the training's forward keeps it in bf16); every product's output, the norms' outputs
// and the GELUs are rounded to bf16 where the training's are.
//
// One call encodes any number of images: their tiles go through the tower together, as many as max_patches holds at
// a time (a tile never splits), so images from several requests share every product.
//
// Streamed (a discrete GPU whose plan has no room for the weights): the 27 layers' weights stay in pinned host memory
// and each layer's comes across on a copy stream into one of two device slots while the layer before it runs, so the
// device holds two layers, the embedding and the projector (about 0.2 GB with the workspace, against 0.96 GB).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "core/device.h"
#include "model/image.h"

namespace lx::vision {

struct TowerShape {
  int hidden = 1152, intermediate = 4304, heads = 16, layers = 27, side = 16, out = 1536;
  float eps = 1e-6f;
};

class Tower {
 public:
  // Whether the folder's checkpoint carries a tower and projector (vision_tower.*, vision_projector.*).
  static bool present(const std::filesystem::path& dir);
  // Device bytes the tower takes: its weights (or, streamed, the two layer slots and the rest), and the workspace for
  // max_patches patches at a time. host_bytes: the pinned host memory a streamed tower holds its weights in.
  static size_t device_bytes(int max_patches, bool streamed = false, const TowerShape& shape = {});
  static size_t host_bytes(const TowerShape& shape = {});
  // The patches a call takes at once by default: a 1024 x 1024 image (four tiles of 32 x 32 patches).
  static constexpr int kDefaultMaxPatches = 4096;

  // Loads the tower of the folder's checkpoint; out_dim must be the projector's output (the LLM's width). Throws
  // std::runtime_error for a missing or misshapen tensor.
  Tower(const std::filesystem::path& dir, int out_dim, int max_patches = kDefaultMaxPatches, bool streamed = false);
  ~Tower();
  Tower(const Tower&) = delete;
  Tower& operator=(const Tower&) = delete;

  // Whether the loaded backend has the vision kernels.
  static bool supported();

  // Encodes the images, in order, on `stream`: image i's embeddings, bf16 [images[i]->tokens, out_dim] in the order its
  // <|image_pad|> tokens take them (tile by tile, each tile's cells row by row), go to the device memory outs[i].
  // Returns once the work is queued; the staging is reused only after the device has read it.
  void encode(const std::vector<const Image*>& images, const std::vector<void*>& outs, void* stream);

  int max_patches() const noexcept { return max_patches_; }
  int out_dim() const noexcept { return out_dim_; }
  size_t weight_bytes() const noexcept { return weight_total_; }
  bool streamed() const noexcept { return streamed_; }
  const TowerShape& shape() const noexcept { return shape_; }

  // Per call of encode, when timing is on (the device synchronised at each phase, for dromos vision --profile):
  // seconds in the embedding, each layer's attention, its products, and the projector.
  struct Profile {
    double embed = 0, norms = 0, qkv = 0, attention = 0, out_proj = 0, mlp = 0, projector = 0, total = 0;
  };
  void set_profiling(bool on) { profiling_ = on; }
  const Profile& profile() const { return profile_; }

 private:
  // A layer's tensors as byte offsets from the layer's start (the weights' layout keeps a layer's tensors together).
  struct Layer {
    size_t start = 0, bytes = 0;
    size_t ln1_w, ln1_b, qkv_w, qkv_b, o_w, o_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
  };
  // Where layer l's weights are on the device for this run: in place, or (streamed) the slot its copy goes to.
  const uint8_t* layer_base(int l, void* stream);
  void layer_done(int l, void* stream);
  void run_chunk(const std::vector<std::pair<const Image*, int>>& tiles, int rows,
                 const std::vector<std::pair<void*, int>>& dests, void* stream);
  const std::vector<uint16_t>& positions(int gh, int gw);

  TowerShape shape_;
  int out_dim_ = 0, max_patches_ = 0;
  DeviceBuffer weights_, work_;
  size_t weight_total_ = 0;
  bool streamed_ = false;
  void* h_weights_ = nullptr;  // streamed: every weight, pinned
  uint8_t* slots_[2] = {nullptr, nullptr};
  void* copy_stream_ = nullptr;
  void* loaded_[2] = {nullptr, nullptr};  // a slot's copy is done
  void* free_[2] = {nullptr, nullptr};    // the layer in a slot is done with it
  const void *patch_w_ = nullptr, *patch_b_ = nullptr, *post_w_ = nullptr, *post_b_ = nullptr;
  const void *proj1_w_ = nullptr, *proj1_b_ = nullptr, *proj2_w_ = nullptr, *proj2_b_ = nullptr;
  std::vector<Layer> layers_;
  std::vector<uint16_t> pos_table_;  // bf16 [side * side, hidden], on the host
  std::map<std::pair<int, int>, std::vector<uint16_t>> pos_cache_;
  // Device workspace pieces.
  uint16_t *d_patches_ = nullptr, *d_pos_ = nullptr, *d_h_ = nullptr, *d_qkv_ = nullptr, *d_mlp_ = nullptr,
           *d_proj_ = nullptr;
  float* d_x_ = nullptr;
  int32_t* d_cu_ = nullptr;
  // Pinned host staging of the patches, positions and tile offsets, and the event marking the device's last read.
  void* h_stage_ = nullptr;
  size_t stage_bytes_ = 0;
  void* staged_ = nullptr;
  bool bf16_residual_ = false;  // LX_VISION_RESIDUAL=bf16: the residual stream rounded to bf16, as training ran it
  bool profiling_ = false;
  Profile profile_;
};

}  // namespace lx::vision
