// Metis-1.7's vision tower on the device (model/vision.h).
#include "model/vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "core/safetensors.h"
#include "cuda/kernels.h"
#include "dispatch/dispatch.h"

namespace lx::vision {
namespace {

void check(int status, const char* what) {
  if (status != 0)
    throw std::runtime_error(std::string("vision tower: ") + what + " failed with error " + std::to_string(status) +
                             ": " + lx_rt_error_string(status));
}

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

// The workspace a call of `rows` patches takes, in the order encode lays it out.
struct Work {
  size_t patches, pos, x, h, qkv, mlp, proj, cu, total;
};
Work work_layout(int rows, const TowerShape& s, int max_tiles) {
  const size_t R = static_cast<size_t>(rows), D = static_cast<size_t>(s.hidden);
  Work w{};
  w.patches = align256(R * kPatchDim * 2);
  w.pos = align256(R * D * 2);
  w.x = align256(R * D * 4);
  w.h = align256(R * D * 2);
  w.qkv = align256(R * 3 * D * 2);
  w.mlp = align256(R * static_cast<size_t>(s.intermediate) * 2);
  w.proj = align256(R / 4 * static_cast<size_t>(s.out) * 2);
  w.cu = align256(static_cast<size_t>(max_tiles + 1) * 4);
  w.total = w.patches + w.pos + w.x + w.h + w.qkv + w.mlp + w.proj + w.cu;
  return w;
}

// Every tensor of the tower and projector, in the order they go into the weight buffer: (name, rows, cols), cols 0
// for a vector.
struct Spec {
  std::string name;
  int64_t rows, cols;
};
std::vector<Spec> specs(const TowerShape& s, int out_dim) {
  const int64_t D = s.hidden, I = s.intermediate;
  std::vector<Spec> v;
  v.push_back({"vision_tower.embeddings.patch_embedding.weight", D, kPatchDim});
  v.push_back({"vision_tower.embeddings.patch_embedding.bias", D, 0});
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = "vision_tower.encoder.layers." + std::to_string(l) + ".";
    for (const char* n : {"layer_norm1.weight", "layer_norm1.bias"}) v.push_back({p + n, D, 0});
    // q, k and v one after the other: one product of [3D, D] serves them.
    for (const char* n : {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"})
      v.push_back({p + n, D, D});
    for (const char* n : {"self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"}) v.push_back({p + n, D, 0});
    v.push_back({p + "self_attn.out_proj.weight", D, D});
    v.push_back({p + "self_attn.out_proj.bias", D, 0});
    for (const char* n : {"layer_norm2.weight", "layer_norm2.bias"}) v.push_back({p + n, D, 0});
    v.push_back({p + "mlp.fc1.weight", I, D});
    v.push_back({p + "mlp.fc1.bias", I, 0});
    v.push_back({p + "mlp.fc2.weight", D, I});
    v.push_back({p + "mlp.fc2.bias", D, 0});
  }
  v.push_back({"vision_tower.post_layernorm.weight", D, 0});
  v.push_back({"vision_tower.post_layernorm.bias", D, 0});
  v.push_back({"vision_projector.fc1.weight", out_dim, 4 * D});
  v.push_back({"vision_projector.fc1.bias", out_dim, 0});
  v.push_back({"vision_projector.fc2.weight", out_dim, out_dim});
  v.push_back({"vision_projector.fc2.bias", out_dim, 0});
  return v;
}

// The weight buffer's layout: a tensor's offset. The q, k, v weights (and biases) of a layer are packed with no gap,
// the rest each on a 256-byte boundary.
std::map<std::string, size_t> weight_offsets(const std::vector<Spec>& sp, size_t* total) {
  std::map<std::string, size_t> at;
  size_t off = 0;
  for (const Spec& s : sp) {
    const bool packed = s.name.find("k_proj") != std::string::npos || s.name.find("v_proj") != std::string::npos;
    if (!packed) off = align256(off);
    at[s.name] = off;
    off += static_cast<size_t>(s.rows) * static_cast<size_t>(s.cols ? s.cols : 1) * 2;
  }
  *total = align256(off);
  return at;
}

lx_weight bf16w(const void* p) { return lx_weight{LX_W_BF16, p, nullptr, 1.0f, nullptr}; }

}  // namespace

bool Tower::present(const std::filesystem::path& dir) {
  try {
    const SafetensorsSet set = SafetensorsSet::open(dir);
    return set.find("vision_tower.embeddings.patch_embedding.weight") && set.find("vision_projector.fc2.weight");
  } catch (const std::exception&) {
    return false;
  }
}

bool Tower::supported() {
  return lx::dispatch::has("lx_vision_attention") && lx::dispatch::has("lx_layernorm") && lx::dispatch::has("lx_gelu");
}

namespace {

// The weights' layout split for streaming: the bytes before layer 0 (the embedding), each layer's range, and the
// bytes after the last layer (the post-norm and the projector).
struct Split {
  std::vector<std::pair<size_t, size_t>> layers;  // [start, end)
  size_t head = 0, tail_start = 0, total = 0, widest = 0;
};
Split split_of(const std::map<std::string, size_t>& at, size_t total, int layers) {
  Split sp;
  sp.total = total;
  auto start = [&](int l) { return at.at("vision_tower.encoder.layers." + std::to_string(l) + ".layer_norm1.weight"); };
  sp.head = start(0);
  sp.tail_start = at.at("vision_tower.post_layernorm.weight");
  for (int l = 0; l < layers; ++l) {
    const size_t a = start(l), b = l + 1 < layers ? start(l + 1) : sp.tail_start;
    sp.layers.push_back({a, b});
    sp.widest = std::max(sp.widest, b - a);
  }
  return sp;
}

// Device bytes of a streamed tower's weights: the head, the tail, and two slots of the widest layer.
size_t streamed_bytes(const Split& sp) {
  return align256(sp.head) + align256(sp.total - sp.tail_start) + 2 * align256(sp.widest);
}

}  // namespace

size_t Tower::device_bytes(int max_patches, bool streamed, const TowerShape& shape) {
  size_t wbytes = 0;
  const std::map<std::string, size_t> at = weight_offsets(specs(shape, shape.out), &wbytes);
  if (streamed) wbytes = streamed_bytes(split_of(at, wbytes, shape.layers));
  const int max_tiles = max_patches / 4;  // the smallest tile is 2 x 2 patches
  return wbytes + work_layout(max_patches, shape, max_tiles).total;
}

size_t Tower::host_bytes(const TowerShape& shape) {
  size_t wbytes = 0;
  weight_offsets(specs(shape, shape.out), &wbytes);
  return wbytes;
}

Tower::Tower(const std::filesystem::path& dir, int out_dim, int max_patches, bool streamed)
    : out_dim_(out_dim), streamed_(streamed) {
  shape_.out = out_dim;
  // A whole tile always fits: 32 x 32 patches.
  constexpr int kTilePatches = (kTileMaxPx / kPatchPx) * (kTileMaxPx / kPatchPx);
  max_patches_ = std::max(kTilePatches, max_patches / kTilePatches * kTilePatches);
  if (!supported())
    throw std::runtime_error("this backend (" + lx::dispatch::info().backend + ") has no vision kernels");
  const SafetensorsSet set = SafetensorsSet::open(dir);
  const std::vector<Spec> sp = specs(shape_, out_dim);
  size_t total = 0;
  const std::map<std::string, size_t> at = weight_offsets(sp, &total);
  weight_total_ = total;
  const Split split = split_of(at, total, shape_.layers);
  for (const Spec& s : sp) {
    const TensorInfo* t = set.find(s.name);
    if (!t) throw std::runtime_error("vision tower: missing tensor " + s.name);
    const std::vector<int64_t> want = s.cols ? std::vector<int64_t>{s.rows, s.cols} : std::vector<int64_t>{s.rows};
    if (t->dtype != DType::BF16 || t->shape != want)
      throw std::runtime_error("vision tower: " + s.name + " is not BF16 of the expected shape");
  }
  // Resident: the whole layout on the device. Streamed: the whole layout in pinned host memory, and on the device the
  // head, the tail right after it, then the two layer slots.
  uint8_t* base = nullptr;
  size_t tail_at = split.tail_start;  // where the tail's bytes start on the device
  if (!streamed_) {
    weights_ = DeviceBuffer(total);
    base = static_cast<uint8_t*>(weights_.data());
    for (const Spec& s : sp) {
      const TensorInfo* t = set.find(s.name);
      check(lx_rt_copy(base + at.at(s.name), t->data, static_cast<int64_t>(t->bytes), LX_COPY_H2D, nullptr), "weight upload");
    }
  } else {
    check(lx_rt_host_alloc(&h_weights_, static_cast<int64_t>(total)), "pinned memory for the vision tower");
    auto* host = static_cast<uint8_t*>(h_weights_);
    for (const Spec& s : sp) {
      const TensorInfo* t = set.find(s.name);
      std::memcpy(host + at.at(s.name), t->data, t->bytes);
    }
    weights_ = DeviceBuffer(streamed_bytes(split));
    base = static_cast<uint8_t*>(weights_.data());
    tail_at = align256(split.head);
    check(lx_rt_copy(base, host, static_cast<int64_t>(split.head), LX_COPY_H2D, nullptr), "weight upload");
    check(lx_rt_copy(base + tail_at, host + split.tail_start, static_cast<int64_t>(total - split.tail_start), LX_COPY_H2D,
                     nullptr),
          "weight upload");
    slots_[0] = base + tail_at + align256(total - split.tail_start);
    slots_[1] = slots_[0] + align256(split.widest);
    check(lx_rt_stream_create(&copy_stream_), "copy stream");
    for (int k = 0; k < 2; ++k) {
      check(lx_rt_event_create(&loaded_[k]), "event");
      check(lx_rt_event_create(&free_[k]), "event");
      check(lx_rt_event_record(free_[k], nullptr), "event");
    }
  }
  check(lx_rt_stream_sync(nullptr), "weight upload");
  auto w = [&](const std::string& name) -> const void* {
    const size_t off = at.at(name);
    return off >= split.tail_start ? base + tail_at + (off - split.tail_start) : base + off;
  };
  patch_w_ = w("vision_tower.embeddings.patch_embedding.weight");
  patch_b_ = w("vision_tower.embeddings.patch_embedding.bias");
  post_w_ = w("vision_tower.post_layernorm.weight");
  post_b_ = w("vision_tower.post_layernorm.bias");
  proj1_w_ = w("vision_projector.fc1.weight");
  proj1_b_ = w("vision_projector.fc1.bias");
  proj2_w_ = w("vision_projector.fc2.weight");
  proj2_b_ = w("vision_projector.fc2.bias");
  for (int l = 0; l < shape_.layers; ++l) {
    const std::string p = "vision_tower.encoder.layers." + std::to_string(l) + ".";
    const size_t a = split.layers[static_cast<size_t>(l)].first;
    auto o = [&](const char* n) { return at.at(p + n) - a; };
    layers_.push_back(Layer{a, split.layers[static_cast<size_t>(l)].second - a, o("layer_norm1.weight"),
                            o("layer_norm1.bias"), o("self_attn.q_proj.weight"), o("self_attn.q_proj.bias"),
                            o("self_attn.out_proj.weight"), o("self_attn.out_proj.bias"), o("layer_norm2.weight"),
                            o("layer_norm2.bias"), o("mlp.fc1.weight"), o("mlp.fc1.bias"), o("mlp.fc2.weight"),
                            o("mlp.fc2.bias")});
  }
  const TensorInfo* pos = set.find("vision_tower.embeddings.position_embedding.weight");
  const int64_t side2 = static_cast<int64_t>(shape_.side) * shape_.side;
  if (!pos || pos->dtype != DType::BF16 || pos->shape != std::vector<int64_t>{side2, shape_.hidden})
    throw std::runtime_error("vision tower: the position table is missing or misshapen");
  pos_table_.resize(static_cast<size_t>(side2 * shape_.hidden));
  std::memcpy(pos_table_.data(), pos->data, pos->bytes);

  const int max_tiles = max_patches_ / 4;
  const Work wl = work_layout(max_patches_, shape_, max_tiles);
  work_ = DeviceBuffer(wl.total);
  auto* p = static_cast<uint8_t*>(work_.data());
  d_patches_ = reinterpret_cast<uint16_t*>(p);
  d_pos_ = reinterpret_cast<uint16_t*>(p += wl.patches);
  d_x_ = reinterpret_cast<float*>(p += wl.pos);
  d_h_ = reinterpret_cast<uint16_t*>(p += wl.x);
  d_qkv_ = reinterpret_cast<uint16_t*>(p += wl.h);
  d_mlp_ = reinterpret_cast<uint16_t*>(p += wl.qkv);
  d_proj_ = reinterpret_cast<uint16_t*>(p += wl.mlp);
  d_cu_ = reinterpret_cast<int32_t*>(p += wl.proj);
  stage_bytes_ = wl.patches + wl.pos + wl.cu;
  if (const char* e = std::getenv("LX_VISION_RESIDUAL"); e && *e) {
    if (std::string(e) == "bf16")
      bf16_residual_ = true;
    else if (std::string(e) != "f32")
      throw std::runtime_error("LX_VISION_RESIDUAL is bf16 or f32, not " + std::string(e));
  }
  check(lx_rt_host_alloc(&h_stage_, static_cast<int64_t>(stage_bytes_)), "staging allocation");
  check(lx_rt_event_create(&staged_), "event");
}

Tower::~Tower() {
  if (staged_) {
    lx_rt_event_sync(staged_);
    lx_rt_event_destroy(staged_);
  }
  if (h_stage_) lx_rt_host_free(h_stage_);
  if (copy_stream_) lx_rt_stream_sync(copy_stream_);
  for (void* e : {loaded_[0], loaded_[1], free_[0], free_[1]})
    if (e) lx_rt_event_destroy(e);
  if (copy_stream_) lx_rt_stream_destroy(copy_stream_);
  if (h_weights_) lx_rt_host_free(h_weights_);
}

const uint8_t* Tower::layer_base(int l, void* s) {
  const Layer& L = layers_[static_cast<size_t>(l)];
  if (!streamed_) return static_cast<const uint8_t*>(weights_.data()) + L.start;
  // The copy into the slot waits for the layer two before this one to finish with it; the layer waits for the copy.
  const int k = l & 1;
  check(lx_rt_stream_wait(copy_stream_, free_[k]), "stream wait");
  check(lx_rt_copy(slots_[k], static_cast<const uint8_t*>(h_weights_) + L.start, static_cast<int64_t>(L.bytes),
                   LX_COPY_H2D, copy_stream_),
        "layer copy");
  check(lx_rt_event_record(loaded_[k], copy_stream_), "event");
  check(lx_rt_stream_wait(s, loaded_[k]), "stream wait");
  return slots_[k];
}

void Tower::layer_done(int l, void* s) {
  if (streamed_) check(lx_rt_event_record(free_[l & 1], s), "event");
}

const std::vector<uint16_t>& Tower::positions(int gh, int gw) {
  auto it = pos_cache_.find({gh, gw});
  if (it != pos_cache_.end()) return it->second;
  if (pos_cache_.size() >= 256) pos_cache_.clear();
  return pos_cache_[{gh, gw}] = position_rows(pos_table_.data(), shape_.side, shape_.hidden, gh, gw);
}

void Tower::encode(const std::vector<const Image*>& images, const std::vector<void*>& outs, void* stream) {
  if (images.size() != outs.size()) throw std::invalid_argument("vision tower: one destination per image");
  if (profiling_) profile_ = Profile{};
  const auto t0 = std::chrono::steady_clock::now();
  // The tiles in order, packed into chunks of at most max_patches; each chunk's tokens go to the images' destinations.
  std::vector<std::pair<const Image*, int>> chunk;  // (image, tile index)
  std::vector<std::pair<void*, int>> dests;          // per piece of an image in the chunk: (destination, tokens)
  int rows = 0;
  auto flush = [&] {
    if (chunk.empty()) return;
    run_chunk(chunk, rows, dests, stream);
    chunk.clear();
    dests.clear();
    rows = 0;
  };
  for (size_t i = 0; i < images.size(); ++i) {
    const Image* im = images[i];
    uint8_t* dst = static_cast<uint8_t*>(outs[i]);
    for (int t = 0; t < static_cast<int>(im->tiles.size()); ++t) {
      const int n = im->tiles[static_cast<size_t>(t)].gh * im->tiles[static_cast<size_t>(t)].gw;
      if (rows + n > max_patches_) flush();
      if (dests.empty() || chunk.empty() || chunk.back().first != im) dests.push_back({dst, 0});
      chunk.push_back({im, t});
      rows += n;
      dests.back().second += n / 4;
      dst += static_cast<size_t>(n / 4) * out_dim_ * 2;
    }
  }
  flush();
  if (profiling_)
    profile_.total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Tower::run_chunk(const std::vector<std::pair<const Image*, int>>& tiles, int rows,
                      const std::vector<std::pair<void*, int>>& dests, void* s) {
  const TowerShape& S = shape_;
  const int D = S.hidden, I = S.intermediate, n_tiles = static_cast<int>(tiles.size());
  const Work wl = work_layout(max_patches_, S, max_patches_ / 4);
  // The staging may still be read by the device's copy of the chunk before.
  check(lx_rt_event_sync(staged_), "staging");
  auto* hp = static_cast<uint8_t*>(h_stage_);
  auto* h_patches = reinterpret_cast<uint16_t*>(hp);
  auto* h_pos = reinterpret_cast<uint16_t*>(hp + wl.patches);
  auto* h_cu = reinterpret_cast<int32_t*>(hp + wl.patches + wl.pos);
  int at = 0, max_len = 0;
  h_cu[0] = 0;
  for (int t = 0; t < n_tiles; ++t) {
    const Image* im = tiles[static_cast<size_t>(t)].first;
    const int ti = tiles[static_cast<size_t>(t)].second;
    const Image::Tile& tile = im->tiles[static_cast<size_t>(ti)];
    const int n = tile.gh * tile.gw;
    // The tile's patches: those of the tiles before it in the image come first.
    size_t first = 0;
    for (int k = 0; k < ti; ++k) first += static_cast<size_t>(im->tiles[static_cast<size_t>(k)].gh) * im->tiles[static_cast<size_t>(k)].gw;
    std::memcpy(h_patches + static_cast<size_t>(at) * kPatchDim, im->patches.data() + first * kPatchDim,
                static_cast<size_t>(n) * kPatchDim * 2);
    const std::vector<uint16_t>& pos = positions(tile.gh, tile.gw);
    std::memcpy(h_pos + static_cast<size_t>(at) * D, pos.data(), pos.size() * 2);
    at += n;
    h_cu[t + 1] = at;
    max_len = std::max(max_len, n);
  }
  check(lx_rt_copy(d_patches_, h_patches, static_cast<int64_t>(rows) * kPatchDim * 2, LX_COPY_H2D, s), "patch copy");
  check(lx_rt_copy(d_pos_, h_pos, static_cast<int64_t>(rows) * D * 2, LX_COPY_H2D, s), "position copy");
  check(lx_rt_copy(d_cu_, h_cu, static_cast<int64_t>(n_tiles + 1) * 4, LX_COPY_H2D, s), "tile copy");
  check(lx_rt_event_record(staged_, s), "event");

  using Clock = std::chrono::steady_clock;
  auto mark = Clock::now();
  auto lap = [&](double* into) {
    if (!profiling_) return;
    check(lx_rt_stream_sync(s), "profile sync");
    const auto now = Clock::now();
    *into += std::chrono::duration<double>(now - mark).count();
    mark = now;
  };
  auto gemm = [&](const void* x, int ld_x, const void* w, const void* b, void* y, lx_dtype yt, int ld_y, int M, int N,
                  int K, float beta) {
    const lx_weight lw = bf16w(w);
    check(lx_gemm_w(x, LX_BF16, ld_x, &lw, LX_MATH_BF16, b, LX_BF16, y, yt, ld_y, M, N, K, 1.0f, beta, nullptr, s),
          "lx_gemm_w");
  };
  // The embedding: x = patches @ W^T + b + the positions (the tile's resized table).
  const lx_dtype xt = bf16_residual_ ? LX_BF16 : LX_F32;
  check(lx_copy2d(d_pos_, LX_BF16, D, d_x_, xt, D, rows, D, s), "lx_copy2d");
  gemm(d_patches_, kPatchDim, patch_w_, patch_b_, d_x_, xt, D, rows, D, kPatchDim, 1.0f);
  lap(&profile_.embed);
  const float scale = 1.0f / std::sqrt(static_cast<float>(D / S.heads));
  for (int l = 0; l < S.layers; ++l) {
    const uint8_t* b = layer_base(l, s);
    const Layer& o = layers_[static_cast<size_t>(l)];
    struct {
      const void *ln1_w, *ln1_b, *qkv_w, *qkv_b, *o_w, *o_b, *ln2_w, *ln2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
    } L{b + o.ln1_w, b + o.ln1_b, b + o.qkv_w, b + o.qkv_b, b + o.o_w,   b + o.o_b,
        b + o.ln2_w, b + o.ln2_b, b + o.fc1_w, b + o.fc1_b, b + o.fc2_w, b + o.fc2_b};
    check(lx_layernorm(d_x_, xt, L.ln1_w, L.ln1_b, d_h_, LX_BF16, rows, D, S.eps, s), "lx_layernorm");
    lap(&profile_.norms);
    gemm(d_h_, D, L.qkv_w, L.qkv_b, d_qkv_, LX_BF16, 3 * D, rows, 3 * D, D, 0.0f);
    lap(&profile_.qkv);
    // The attention's output reuses h: the norm's output is read by the qkv product alone.
    check(lx_vision_attention(d_qkv_, 3 * D, d_cu_, n_tiles, max_len, d_h_, S.heads, D / S.heads, scale, s),
          "lx_vision_attention");
    lap(&profile_.attention);
    gemm(d_h_, D, L.o_w, L.o_b, d_x_, xt, D, rows, D, D, 1.0f);
    lap(&profile_.out_proj);
    check(lx_layernorm(d_x_, xt, L.ln2_w, L.ln2_b, d_h_, LX_BF16, rows, D, S.eps, s), "lx_layernorm");
    lap(&profile_.norms);
    gemm(d_h_, D, L.fc1_w, L.fc1_b, d_mlp_, LX_BF16, I, rows, I, D, 0.0f);
    check(lx_gelu(d_mlp_, LX_BF16, I, d_mlp_, LX_BF16, I, rows, I, 1, s), "lx_gelu");
    gemm(d_mlp_, I, L.fc2_w, L.fc2_b, d_x_, xt, D, rows, D, I, 1.0f);
    layer_done(l, s);
    lap(&profile_.mlp);
  }
  // The projector: the normalised patches in rows of four (the 2 x 2 unshuffle: they are in token order), fc1, GELU,
  // fc2 into each image's destination.
  check(lx_layernorm(d_x_, xt, post_w_, post_b_, d_h_, LX_BF16, rows, D, S.eps, s), "lx_layernorm");
  const int tokens = rows / 4;
  gemm(d_h_, 4 * D, proj1_w_, proj1_b_, d_proj_, LX_BF16, out_dim_, tokens, out_dim_, 4 * D, 0.0f);
  check(lx_gelu(d_proj_, LX_BF16, out_dim_, d_proj_, LX_BF16, out_dim_, tokens, out_dim_, 0, s), "lx_gelu");
  int row = 0;
  for (const auto& [dst, n] : dests) {
    gemm(d_proj_ + static_cast<size_t>(row) * out_dim_, out_dim_, proj2_w_, proj2_b_, dst, LX_BF16, out_dim_, n,
         out_dim_, out_dim_, 0.0f);
    row += n;
  }
  lap(&profile_.projector);
}

}  // namespace lx::vision
