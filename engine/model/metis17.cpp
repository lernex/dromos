// The Metis-1.7 forward pass (model/metis17.h, docs/METIS17.md).
#include "model/metis17.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

#include "core/checkpoint.h"
#include "dispatch/dispatch.h"
#include "model/ngram.h"
#include "runtime/offload.h"

namespace lx {
namespace {

void check(int status, const char* what) {
  if (status != 0)
    throw std::runtime_error(std::string(what) + " failed with error " + std::to_string(status) + ": " +
                             lx_rt_error_string(status));
}
#define LX_CHECK(expr) check((expr), #expr)

float bf16_to_float(uint16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::string shape_text(const std::vector<int64_t>& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + "]";
}

const void* need(const ModelWeights& weights, const std::string& name, int dtype, const std::vector<int64_t>& shape) {
  const WeightView w = weights.find(name);
  if (!w.data) throw std::runtime_error("missing weight " + name);
  if (w.dtype != dtype)
    throw std::runtime_error("weight " + name + " is " + (w.dtype == LX_F32 ? "F32" : "BF16") + ", expected " +
                             (dtype == LX_F32 ? "F32" : "BF16"));
  if (w.shape != shape)
    throw std::runtime_error("weight " + name + " has shape " + shape_text(w.shape) + ", expected " + shape_text(shape));
  return w.data;
}

// A plain tensor's values on the host as float, whatever it is stored as (for the constants computed at load).
std::vector<float> host_values(const ModelWeights& weights, const std::string& name, const std::vector<int64_t>& shape) {
  const WeightView w = weights.find(name);
  if (!w.data) throw std::runtime_error("missing weight " + name);
  if (w.shape != shape)
    throw std::runtime_error("weight " + name + " has shape " + shape_text(w.shape) + ", expected " + shape_text(shape));
  int64_t n = 1;
  for (auto d : w.shape) n *= d;
  std::vector<float> out(static_cast<size_t>(n));
  if (w.dtype == LX_F32) {
    check(lx_rt_copy(out.data(), w.data, n * 4, LX_COPY_D2H, nullptr), "device to host copy");
  } else {
    std::vector<uint16_t> raw(static_cast<size_t>(n));
    check(lx_rt_copy(raw.data(), w.data, n * 2, LX_COPY_D2H, nullptr), "device to host copy");
    check(lx_rt_stream_sync(nullptr), "device to host copy");
    for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_to_float(raw[static_cast<size_t>(i)]);
  }
  check(lx_rt_stream_sync(nullptr), "device to host copy");
  return out;
}

const char* format_name(lx_wtype t) {
  switch (t) {
    case LX_W_BF16: return "BF16";
    case LX_W_INT8: return "INT8";
    case LX_W_FP8: return "FP8";
    case LX_W_NVFP4: return "NVFP4";
    case LX_W_BF16X: return "BF16X";
  }
  return "?";
}

lx_math math_for(lx_wtype w, lx_math want) {
  switch (want) {
    case LX_MATH_INT8: return w == LX_W_INT8 ? LX_MATH_INT8 : LX_MATH_BF16;
    case LX_MATH_FP8: return w == LX_W_FP8 || w == LX_W_NVFP4 ? LX_MATH_FP8 : LX_MATH_BF16;
    case LX_MATH_FP4: return w == LX_W_NVFP4 ? LX_MATH_FP4 : w == LX_W_FP8 ? LX_MATH_FP8 : LX_MATH_BF16;
    default: return LX_MATH_BF16;
  }
}

bool bf16x_smaller(int64_t K) {
  const int64_t row = lx_bf16x_row_bytes(static_cast<int>(K));
  return row > 0 && row < 2 * K;
}

constexpr int kStreams = 4;
constexpr int kGemvRows = 8;  // decode-sized products run as GEMVs
constexpr int kBatchRows = 64;  // the fused connections take a token for each of up to this many sequences
constexpr int kDecodeExpertsMax = 64;  // the most tokens lx_moe_experts_decode takes on CUDA (moe_decode.cu)
constexpr int kConnOut = 24;  // a connection's logits: 16 mix, 4 read, 4 write
constexpr int kMaxSlots = 16;  // routed slots of a token (pass 1)
// The products a decode step may run on a side stream beside the main one (Impl::side, a mask of these).
constexpr int kSideDt = 1;      // the dt product beside zx
constexpr int kSideRouter = 2;  // the router beside latent_down
constexpr int kSideShared = 4;  // the shared expert beside the routed experts

// A buffer's share of the model's arena (DeviceArena::piece).
size_t arena_piece(size_t bytes) { return DeviceArena::piece(bytes); }

// How many tokens a decode step may have and still run its routed experts on the decode kernels (lx_moe_experts_decode,
// a larger step the grouped GEMM), and how many rows the products chunked_gemv takes run as GEMVs (see linear).
// The crossovers measured on the RTX 5070 Ti, Metis-1.7 decode at 1 to 64 streams (dromos bench, the best of
// interleaved rounds), are at the same count for the experts and the small products: 16 tokens in NVFP4, 12 in FP8.
// The decode experts beat the grouped GEMM to there (NVFP4 by 6% at 12 and 3% at 16, 4% behind at 24 and 9 to 16% from
// 32; FP8 by 1% at 12, 3% behind at 16), and so do GEMVs on the products chunked_gemv takes (NVFP4 by 6% at 12 and 2%
// at 16; FP8 by 3% at 12, 1% behind at 16). Other formats, other backends and batch-invariant runs keep both at
// kGemvRows. LX_M17_EXPERTS_DECODE (0: every step grouped, up to kDecodeExpertsMax) and LX_M17_GEMV_ROWS set others.
struct DecodeRows {
  int experts = kGemvRows, gemv = kGemvRows;
};
DecodeRows decode_rows(lx_wtype experts) {
  DecodeRows r;
  const char* invariant = std::getenv("LX_BATCH_INVARIANT");
  if (lx_rt_backend() == LX_BACKEND_CUDA && !(invariant && *invariant && invariant[0] != '0'))
    r.experts = r.gemv = experts == LX_W_NVFP4 ? 16 : experts == LX_W_FP8 ? 12 : kGemvRows;
  if (const char* e = std::getenv("LX_M17_EXPERTS_DECODE"); e && *e) r.experts = std::clamp(std::atoi(e), 0, kDecodeExpertsMax);
  if (const char* e = std::getenv("LX_M17_GEMV_ROWS"); e && *e) r.gemv = std::clamp(std::atoi(e), kGemvRows, kBatchRows);
  return r;
}

}  // namespace

// A projection: one weight [N, K] as ModelWeights holds it, and the lossless BF16X copy decode reads instead of a
// BF16 one (ModelFormats::bf16x_decode).
struct Proj {
  lx_weight w{LX_W_BF16, nullptr, nullptr, 1.0f, nullptr};
  const void* x16 = nullptr;
  int N = 0, K = 0;
};

struct Metis17Model::Impl {
  // ---- weights -----------------------------------------------------------------------------
  struct Conn {
    lx_weight ctrl{LX_W_BF16, nullptr, nullptr, 1.0f, nullptr};  // bf16 [24, 4D]
    float* base = nullptr;   // f32 [24]: base_logits + controller.bias
    float* alpha = nullptr;  // f32 [3]: gate_scalars
  };
  struct Mixer {
    int kind = Metis17Spec::kMamba3;
    // Mamba-3
    Proj zx, dt, out;
    lx_m17_mamba prm{};
    // attention
    Proj q_down, window_kv, compress, indexer_kv, q_up, out_proj;
    Proj indexer_q, indexer_w;  // CSA past the base context: the indexer's query and head weights
    Proj group[4];
    const void *q_norm = nullptr, *q_head_norm = nullptr, *kv_norm = nullptr, *pos_bias = nullptr;
    const void *idx_norm = nullptr, *idx_bias = nullptr;
    const float* sink = nullptr;
    int C = 0, width = 0;  // the compress columns, and the projection row's width
  };
  struct Layer {
    Mixer mixer[2];  // per pass
    Conn mix_conn[2], moe_conn[2];
    const void* mixer_norm = nullptr;  // bf16 [2, D]
    const void* moe_norm = nullptr;
    Proj latent_down, latent_up, shared_gu, shared_down, router[2];
    const void* latent_norm = nullptr;
    const float* sel_bias[2] = {nullptr, nullptr};
    const float* vis_bias[2] = {nullptr, nullptr};  // an image token's selection bias in place of sel_bias, when stored
    float null_bias = 0.0f;  // pass 1's
    lx_weight gate_up{}, down{};
    const void *gate_up_x16 = nullptr, *down_x16 = nullptr;
  };
  std::vector<Layer> layers;
  std::map<std::string, MatrixDesc> decode_mats;
  const void* embed = nullptr;    // bf16 [V, D]
  const void* zero_se = nullptr;  // bf16 [S, D] zeros: the streams start as copies of the embedding
  const void* final_norm = nullptr;
  Proj head, ng_k, ng_v;
  const void *ng_qnorm = nullptr, *ng_knorm = nullptr;  // bf16 [sites, D]
  float* loom = nullptr;       // f32 [L, 2, D]: tanh of the highway gates
  float* rope = nullptr;       // f32 [64]: inverse frequencies, then the YaRN ramps
  // Past the base context (a capacity beyond rope_base_context): CSA's selection of each token's blocks.
  bool long_context = false;
  int top_k = 0;
  int32_t* selected = nullptr;  // [max_tokens, top_k]
  float* index_scores = nullptr;  // [max_tokens / 16 + 2 * max_slots, the CSA caches' cap]

  // ---- dimensions --------------------------------------------------------------------------
  int D = 0, L = 0, P = 0, V = 0, E = 0, K0 = 0, Slots = 0, Lat = 0, Iexp = 0, Ish = 0;
  int H = 0, Pm = 0, N = 0, R = 0, ctrl_w = 0;  // Mamba-3
  int max_tokens = 0, max_slots = 0, kv_capacity = 0;
  std::vector<int> inject;  // layer -> n-gram site, or -1
  int split = 0;            // the first layer that reads the n-gram memory (part 1 runs the layers before it)
  float eps = 1e-6f, mamba_eps = 1e-5f, residual_scale = 0.5f;
  int sinkhorn = 20;
  bool loom_on = false;

  // ---- state, per (pass, layer) --------------------------------------------------------------
  struct MambaState {
    float *angle = nullptr, *ssm = nullptr, *k = nullptr, *v = nullptr;
  };
  std::vector<MambaState> mamba;     // [P * L], empty for attention layers
  std::vector<lx_m17_cache> caches;  // [P * L], zero for Mamba layers

  // ---- the n-gram memory -------------------------------------------------------------------
  std::unique_ptr<NgramMemory> ngram;
  // ---- images: the token whose rows take an image's embeddings, and the step's image rows -----------------------
  int image_pad = -1;
  std::vector<StepBatch::ImageRows> image_rows;
  // A token's id as the n-gram keys read it: an image's token masks every n-gram it is part of (NgramMemory::kMasked).
  uint32_t canon(int32_t token) const {
    return token == image_pad ? NgramMemory::kMasked : ngram->canonical(token);
  }
  uint16_t* h_rows = nullptr;  // pinned [max_tokens, width] bf16
  void* d_rows = nullptr;      // device copy
  void* rows_copied = nullptr;
  std::vector<NgramMemory::Context> contexts;

  // ---- scratch -----------------------------------------------------------------------------
  std::vector<void*> allocations;
  float *streams = nullptr, *p0 = nullptr, *p0_exit = nullptr, *ctrl = nullptr, *write = nullptr, *update = nullptr;
  float *write_moe = nullptr, *update2 = nullptr;  // the MoE read's write weights, the shared expert's update
  float *ng_kv = nullptr, *zx = nullptr, *mctrl = nullptr, *proj = nullptr, *qfull = nullptr, *att = nullptr;
  float *lat = nullptr, *rlog = nullptr, *rw = nullptr, *routed = nullptr, *sgu = nullptr;
  int rlog_ld = 0;  // the router logits' row stride: E + 1 rounded up to 8, so cuBLAS writes them with aligned stores
  float *last_streams = nullptr, *last_exit = nullptr, *final_rows = nullptr;
  void *h = nullptr, *y = nullptr, *q_lat = nullptr, *key = nullptr, *grp = nullptr, *latent = nullptr;
  void *sact = nullptr, *hidden = nullptr;
  int32_t* ids = nullptr;
  int proj_width = 0;
  void* cast_bf = nullptr;
  size_t cast_capacity = 0;
  void* unpack = nullptr;
  size_t unpack_bytes = 0;
  void *gemm_ws = nullptr, *moe_ws = nullptr, *grouped_ws = nullptr;
  ModelFormats formats;
  lx_math dense_math = LX_MATH_BF16, expert_math = LX_MATH_BF16;
  bool bf16x_kernels = false;
  offload::ExpertOffload* offload = nullptr;

  // ---- the step's metadata -----------------------------------------------------------------
  int32_t* d_meta = nullptr;
  int32_t* h_meta = nullptr;
  size_t meta_count = 0;
  void* meta_copied = nullptr;
  lx_m17_step step{};
  int32_t *d_tokens = nullptr, *d_cu = nullptr;

  // ---- decode steps: fused connections and side streams ------------------------------------
  // A decode step (at most kGemvRows tokens, or a token for each of up to kBatchRows sequences) runs each
  // hyper-connection's write and the read after it as one launch, lx_m17_connect, and the products that share an input
  // beside each other: the dt product beside zx, the router beside latent_down, and the shared expert beside the routed
  // experts (its update joins at the next connection). LX_M17_FUSE_BATCH=0 keeps the decode steps past kGemvRows on the
  // separate kernels.
  bool fused_connect = false;
  bool fuse_batch = true;
  // The routed experts of a step of at most this many tokens run the decode kernels (lx_moe_experts_decode), a larger
  // step the grouped GEMM. LX_M17_EXPERTS_DECODE sets another count, up to kDecodeExpertsMax (0: every step grouped).
  int experts_decode = kGemvRows;
  // A dense product of at most kGemvRows rows runs as a GEMV. Up to this many rows the products whose GEMM sits in its
  // fixed cost (see linear) run as GEMVs too, kGemvRows rows a call, each call reading the weight again; the rest, and
  // every larger product, take the GEMM. LX_M17_GEMV_ROWS sets another count (kGemvRows: GEMVs to kGemvRows alone).
  int gemv_rows = kGemvRows;
  bool route_norm = false;    // lx_m17_route_norm, for the fused steps
  bool mamba_decode = false;  // lx_m17_mamba3_decode, for decode steps
  void *dt_side = nullptr, *dt_fork = nullptr, *dt_join = nullptr;
  void *router_side = nullptr, *router_fork = nullptr, *router_join = nullptr;
  void *shared_side = nullptr, *shared_fork = nullptr, *shared_join = nullptr;
  // Which of them do (LX_M17_SIDE): the shared expert. The dt product's join breaks the programmatic launch chain into
  // the Mamba step, which costs more than the product it hides, and the router gains nothing beside latent_down (a
  // sweep of the mask at one and eight streams).
  int side = kSideShared;

  // ---- graphs: decode steps replay a capture of each part --------------------------------
  using GraphKey = std::tuple<int, int, bool, float*, int>;
  std::set<GraphKey> seen;
  std::map<GraphKey, void*> graphs;
  bool use_graphs = true;

  // ---- measurement ---------------------------------------------------------------------------
  bool census = false;
  std::map<int, std::pair<std::vector<double>, std::vector<int>>> census_by_streams;

  // Everything the model allocates lives in one arena (DeviceArena) that Metis17Model::footprint sizes: the 300-odd
  // buffers of their own the model used to take held up to 2 MiB more each than their bytes, which no plan of the bytes
  // saw. A piece the arena has no room for (a lossless copy with more overflow records than footprint counts) gets an
  // allocation of its own.
  DeviceArena arena;
  size_t outside = 0;
  void reserve(size_t bytes) {
    void* p = nullptr;
    const std::string what = "device allocation of " + std::to_string(bytes) + " bytes (the model's arena)";
    check(lx_rt_alloc(&p, static_cast<int64_t>(bytes)), what.c_str());
    allocations.push_back(p);
    arena.open(p, bytes);
  }
  template <typename T>
  T* alloc(size_t count, size_t elem = sizeof(T)) {
    // zeroed: lx_rt_alloc zeroed the arena, and nothing took this piece before
    if (void* p = arena.take(count * elem)) return static_cast<T*>(p);
    void* p = nullptr;
    const int64_t bytes = static_cast<int64_t>(std::max<size_t>(count * elem, 16));
    const std::string what = "device allocation of " + std::to_string(bytes) + " bytes";
    check(lx_rt_alloc(&p, bytes), what.c_str());
    allocations.push_back(p);
    outside += static_cast<size_t>(bytes);
    return static_cast<T*>(p);
  }
  ~Impl() {
    for (auto& [key, exec] : graphs) lx_rt_graph_destroy(exec);
    for (void* e : {dt_fork, dt_join, router_fork, router_join, shared_fork, shared_join})
      if (e) lx_rt_event_destroy(e);
    for (void* q : {dt_side, router_side, shared_side})
      if (q) lx_rt_stream_destroy(q);
    if (meta_copied) lx_rt_event_destroy(meta_copied);
    if (rows_copied) lx_rt_event_destroy(rows_copied);
    if (h_meta) lx_rt_host_free(h_meta);
    if (h_rows) lx_rt_host_free(h_rows);
    for (void* p : allocations) lx_rt_free(p);
  }
};

namespace {

using Impl = Metis17Model::Impl;

void* encode_bf16x(Impl& m, const void* w, int64_t rows, int64_t K) {
  const int64_t bytes = lx_bf16x_bytes(w, rows, static_cast<int>(K), nullptr);
  if (bytes <= 0) throw std::runtime_error("lx_bf16x_bytes failed");
  void* out = m.alloc<uint8_t>(static_cast<size_t>(bytes));
  LX_CHECK(lx_bf16x_encode(w, rows, static_cast<int>(K), out, bytes, nullptr));
  return out;
}

// A projection [N, K] (`name` as ModelWeights names it), with its BF16X decode copy when the model makes one.
Proj from_weight(Impl& m, const lx_weight& w, const std::string& unit, int64_t N, int64_t K) {
  if (w.type == LX_W_BF16X && !m.bf16x_kernels)
    throw std::runtime_error(unit + " is BF16X: this backend has no BF16X kernels");
  Proj p;
  p.w = w;
  p.N = static_cast<int>(N);
  p.K = static_cast<int>(K);
  if (bf16x_copy_made(m.formats, unit) && w.type == LX_W_BF16 && bf16x_smaller(K)) p.x16 = encode_bf16x(m, w.data, N, K);
  if (w.type == LX_W_BF16X) m.unpack_bytes = std::max(m.unpack_bytes, static_cast<size_t>(N * K * 2));
  m.cast_capacity = std::max(m.cast_capacity, static_cast<size_t>(K));
  return p;
}

Proj make_proj(Impl& m, const ModelWeights& weights, const std::string& name, int64_t N, int64_t K) {
  const lx_weight* w = weights.projection(name);
  if (!w || !w->data) throw std::runtime_error("missing weight " + name);
  const ModelWeights::Shape s = weights.projection_shape(name);
  if (s.stack || s.N != N || s.K != K)
    throw std::runtime_error("weight " + name + " has shape [" + std::to_string(s.N) + ", " + std::to_string(s.K) +
                             "], expected [" + std::to_string(N) + ", " + std::to_string(K) + "]");
  Proj p = from_weight(m, *w, name, N, K);
  m.decode_mats[name] = MatrixDesc{w->type, p.x16 != nullptr, 1, N, K};
  return p;
}

// A router [N, K] as a projection: the loader holds it in bf16 (the reference multiplies it in bf16; the folders store
// it in f32, which the loader rounds).
Proj bf16_proj(Impl& m, const ModelWeights& weights, const std::string& name, int64_t N, int64_t K) {
  const void* w = need(weights, name, LX_BF16, {N, K});
  const std::string key = name.substr(0, name.size() - 7);  // without ".weight"
  Proj p = from_weight(m, lx_weight{LX_W_BF16, w, nullptr, 1.0f, nullptr}, key, N, K);
  m.decode_mats[key] = MatrixDesc{LX_W_BF16, p.x16 != nullptr, 1, N, K};
  return p;
}

float* upload(Impl& m, const std::vector<float>& v) {
  float* d = m.alloc<float>(v.size());
  LX_CHECK(lx_rt_copy(d, v.data(), static_cast<int64_t>(v.size() * 4), LX_COPY_H2D, nullptr));
  LX_CHECK(lx_rt_stream_sync(nullptr));
  return d;
}

Impl::Conn make_conn(Impl& m, const ModelWeights& weights, const std::string& prefix) {
  Impl::Conn c;
  const int64_t in = static_cast<int64_t>(kStreams) * m.D;
  c.ctrl.data = need(weights, prefix + ".controller.weight", LX_BF16, {kConnOut, in});
  std::vector<float> base = host_values(weights, prefix + ".base_logits", {kConnOut});
  const std::vector<float> bias = host_values(weights, prefix + ".controller.bias", {kConnOut});
  for (int i = 0; i < kConnOut; ++i) base[static_cast<size_t>(i)] += bias[static_cast<size_t>(i)];
  c.base = upload(m, base);
  c.alpha = upload(m, host_values(weights, prefix + ".gate_scalars", {3}));
  m.decode_mats[prefix + ".controller"] = MatrixDesc{LX_W_BF16, false, 1, kConnOut, in};
  return c;
}

// An f32 tensor as the kernels read it: the stored one when it is f32, else an f32 copy.
const float* f32_of(Impl& m, const ModelWeights& weights, const std::string& name, const std::vector<int64_t>& shape) {
  const WeightView w = weights.find(name);
  if (w.data && w.dtype == LX_F32 && w.shape == shape) return static_cast<const float*>(w.data);
  return upload(m, host_values(weights, name, shape));
}

// ---- products ------------------------------------------------------------------------------

// Whether a product past kGemvRows rows (up to m.gemv_rows) is cheaper as GEMVs of kGemvRows rows each than as one GEMM.
// The GEMM costs about 7 us however small its weight (on the RTX 5070 Ti, NVFP4 and FP8, M 12 and 16), and a BF16X copy
// would first be decoded whole (lx_bf16x_decode) for it; two GEMVs of a small weight cost less. Measured at 12 and 16
// rows in NVFP4 and FP8, the Metis-1.7 shapes of at most 2M weights (the dt product, latent_down, q_down, compress,
// shared_down) took 3.4 to 7.5 us as GEMVs against 6.2 to 7.5 as the GEMM, a tie at worst, and the larger ones (zx,
// q_up, the shared expert's gate_up, the attention's out_proj, the head) lost by 5 to 30% at 16 rows.
constexpr int64_t kChunkedGemvWeights = 2000000;
bool chunked_gemv(const Proj& l) { return l.x16 || static_cast<int64_t>(l.N) * l.K <= kChunkedGemvWeights; }

// y = x @ W^T (+ beta * y) for M rows: decode-sized products as weight-only GEMVs (the BF16X copy where there is one),
// larger ones on the tensor-core GEMM in the prefill math (bf16 weights through cuBLASLt on a bf16 copy of an f32 x).
void linear(Impl& m, const Proj& l, const void* x, lx_dtype x_dtype, int ld_x, void* y, lx_dtype y_dtype, int ld_y,
            int M, void* s, float beta = 0.0f) {
  if (M <= kGemvRows || (M <= m.gemv_rows && chunked_gemv(l))) {
    const size_t x_row = static_cast<size_t>(ld_x) * (x_dtype == LX_F32 ? 4 : 2);
    const size_t y_row = static_cast<size_t>(ld_y) * (y_dtype == LX_F32 ? 4 : 2);
    for (int r0 = 0; r0 < M; r0 += kGemvRows) {
      const int r = std::min(kGemvRows, M - r0);
      const void* xr = static_cast<const char*>(x) + r0 * x_row;
      void* yr = static_cast<char*>(y) + r0 * y_row;
      if (l.x16)
        LX_CHECK(lx_gemv_bf16x(xr, x_dtype, ld_x, l.x16, nullptr, LX_BF16, yr, y_dtype, ld_y, r, l.N, l.K, 1.0f,
                               beta, s));
      else if (m.bf16x_kernels && l.w.type == LX_W_BF16)
        LX_CHECK(lx_gemv_decode_bf16(xr, x_dtype, ld_x, l.w.data, nullptr, LX_BF16, yr, y_dtype, ld_y, r, l.N, l.K,
                                     1.0f, beta, s));
      else
        LX_CHECK(lx_gemv_w(xr, x_dtype, ld_x, &l.w, nullptr, LX_BF16, yr, y_dtype, ld_y, r, l.N, l.K, 1.0f, beta, s));
    }
    return;
  }
  lx_weight w = l.w;
  if (w.type == LX_W_BF16X) {
    LX_CHECK(lx_bf16x_decode(w.data, l.N, l.K, m.unpack, s));
    w = lx_weight{LX_W_BF16, m.unpack, nullptr, 1.0f, nullptr};
  }
  const lx_math math = math_for(w.type, m.dense_math);
  if (w.type != LX_W_BF16 || math != LX_MATH_BF16) {
    LX_CHECK(lx_gemm_w(x, x_dtype, ld_x, &w, math, nullptr, LX_BF16, y, y_dtype, ld_y, M, l.N, l.K, 1.0f, beta,
                       m.gemm_ws, s));
    return;
  }
  if (x_dtype == LX_F32) {
    if (static_cast<size_t>(M) * l.K > m.cast_capacity * static_cast<size_t>(m.max_tokens))
      throw std::runtime_error("cast scratch too small");
    LX_CHECK(lx_copy2d(x, LX_F32, ld_x, m.cast_bf, LX_BF16, l.K, M, l.K, s));
    x = m.cast_bf;
    ld_x = l.K;
  }
  LX_CHECK(lx_gemm_bf16(x, ld_x, w.data, nullptr, y, y_dtype, ld_y, M, l.N, l.K, 1.0f, beta, s));
}

// The routed experts of a layer for `slots` slots per token (ids < 0 are null slots), on the stacks as the model holds
// them, or through the offload runtime. `decode`: the step holds a token of each of its sequences and nothing else.
void routed_experts(Impl& m, const Impl::Layer& layer, int li, int T, int slots, bool decode, void* s) {
  const int Lat = m.Lat, I = m.Iexp;
  if (m.offload) {
    if (T <= kGemvRows)
      m.offload->decode(li, m.ids, m.rw, m.latent, m.routed, T, s);
    else
      m.offload->prefill(li, m.ids, m.rw, m.latent, m.routed, T, s);
    return;
  }
  // The lossless stacks' decode kernels take at most kGemvRows tokens; the stored formats' take m.experts_decode tokens
  // of a decode step. A step that reads a prompt keeps the grouped GEMM past kGemvRows tokens: a prompt's tokens
  // mostly choose the same experts, whose weights the grouped GEMM reads once and the decode kernels once a token.
  const bool lossless = layer.gate_up_x16 || (m.bf16x_kernels && layer.gate_up.type == LX_W_BF16 &&
                                              layer.down.type == LX_W_BF16);
  if (lossless ? T <= kGemvRows : T <= m.experts_decode && (T <= kGemvRows || decode)) {
    if (layer.gate_up_x16)
      LX_CHECK(lx_moe_experts_bf16x(m.latent, m.ids, m.rw, layer.gate_up_x16, layer.down_x16, m.routed, m.moe_ws, T,
                                    Lat, I, slots, s));
    else if (lossless)
      LX_CHECK(lx_moe_experts_decode_bf16(m.latent, m.ids, m.rw, layer.gate_up.data, layer.down.data, m.routed,
                                          m.moe_ws, T, Lat, I, slots, s));
    else
      LX_CHECK(lx_moe_experts_decode(m.latent, m.ids, m.rw, &layer.gate_up, &layer.down, m.routed,
                                     T <= kGemvRows ? m.moe_ws : m.grouped_ws, T, Lat, I, slots, s));
    return;
  }
  lx_weight gu = layer.gate_up, dn = layer.down;
  if (gu.type == LX_W_BF16X) {
    LX_CHECK(lx_bf16x_decode(gu.data, static_cast<int64_t>(m.E) * 2 * I, Lat, m.unpack, s));
    gu = lx_weight{LX_W_BF16, m.unpack, nullptr, 1.0f, nullptr};
  }
  if (dn.type == LX_W_BF16X) {
    char* at = static_cast<char*>(m.unpack);
    if (layer.gate_up.type == LX_W_BF16X) at += (static_cast<size_t>(m.E) * 2 * I * Lat * 2 + 255) / 256 * 256;
    LX_CHECK(lx_bf16x_decode(dn.data, static_cast<int64_t>(m.E) * Lat, I, at, s));
    dn = lx_weight{LX_W_BF16, at, nullptr, 1.0f, nullptr};
  }
  lx_math math = math_for(gu.type, m.expert_math);
  if (math_for(dn.type, math) != math) math = LX_MATH_BF16;
  LX_CHECK(lx_moe_experts_grouped(m.latent, m.ids, m.rw, &gu, &dn, math, m.routed, m.grouped_ws, T, Lat, I, m.E, slots,
                                  s));
}

}  // namespace

// ---- the footprint -------------------------------------------------------------------------

size_t Metis17Model::Footprint::copy_bytes() const {
  size_t total = 0;
  for (const auto& [unit, copy] : copies) total += copy.bytes;
  return total;
}

// Every allocation the constructor makes, in the same terms (arena_piece), walked in its order. A change to what the
// constructor allocates changes this with it: tests/unit/memory_test.cpp builds the model and checks the arena held
// exactly this.
Metis17Model::Footprint Metis17Model::footprint(const MetisConfig& c, const std::map<std::string, lx_wtype>& held,
                                                const ModelFormats& formats, int max_slots, int kv_capacity,
                                                int max_tokens, bool offloaded, const ModelWeights* weights) {
  if (!c.metis17) throw std::logic_error("Metis17Model::footprint needs a Metis-1.7 config");
  const Metis17Spec& x = c.m17;
  Footprint f;
  size_t& b = f.bytes;
  auto add = [&](size_t bytes) { b += arena_piece(bytes); };
  auto format_of = [&](const std::string& key) {
    const auto it = held.find(key);
    return it == held.end() ? LX_W_BF16 : it->second;
  };
  const size_t D = static_cast<size_t>(c.hidden_size), L = static_cast<size_t>(c.num_hidden_layers);
  const int P = c.num_passes;
  const size_t V = static_cast<size_t>(c.vocab_size), E = static_cast<size_t>(c.n_routed_experts);
  const size_t Lat = static_cast<size_t>(c.latent_dim), I = static_cast<size_t>(c.expert_intermediate_size);
  const size_t Ish = static_cast<size_t>(c.shared_expert_intermediate_size), Pm = static_cast<size_t>(x.mamba_head_dim);
  const size_t H = static_cast<size_t>(c.hidden_size * x.mamba_expand / x.mamba_head_dim), N = static_cast<size_t>(x.mamba_d_state);
  const size_t R = static_cast<size_t>(x.mamba_d_state * x.mamba_rope_fraction) / 2, ctrl_w = 2 * N + 3 * H + R;
  const size_t D4 = static_cast<size_t>(kStreams) * D, width = static_cast<size_t>(x.ngram_width());
  const size_t S = static_cast<size_t>(max_slots), T = static_cast<size_t>(max_tokens);
  const bool loom_on = x.loom_highway && P > 1;
  const bool long_context = kv_capacity > x.rope_base_context &&
                            std::find(x.layer_kinds.begin(), x.layer_kinds.end(), Metis17Spec::kCsa) != x.layer_kinds.end();
  size_t unpack = 0, cast = 0;
  // A lossless copy's bytes: its rows, and with the weights at hand the overflow records their data asks for
  // (lx_bf16x_bytes, what encode_bf16x allocates); without them, the rows alone.
  auto copy_size = [&](const void* w, size_t rows, size_t k) {
    if (w)
      if (const int64_t exact = lx_bf16x_bytes(w, static_cast<int64_t>(rows), static_cast<int>(k), nullptr); exact > 0)
        return arena_piece(static_cast<size_t>(exact));
    return arena_piece(rows * static_cast<size_t>(lx_bf16x_row_bytes(static_cast<int>(k))));
  };
  // The device weight a copy is made from: a projection, a group of a stack (out_group), or a router (a plain tensor).
  auto source = [&](const std::string& key, int group) -> const void* {
    if (!weights) return nullptr;
    if (group >= 0) return weights->projection_expert(key, group).data;
    if (const lx_weight* w = weights->projection(key)) return w->data;
    return weights->find(key + ".weight").data;
  };
  // from_weight: a projection's lossless copy, and what its format asks of the scratch.
  auto proj = [&](const std::string& key, const std::string& unit, size_t n, size_t k, int group = -1) {
    const lx_wtype t = format_of(key);
    if (bf16x_copy_made(formats, unit) && t == LX_W_BF16 && bf16x_smaller(static_cast<int64_t>(k))) {
      Footprint::Copy& copy = f.copies[unit];
      copy.bytes += copy_size(source(key, group), n, k);
      copy.source += n * k * 2;
    }
    if (t == LX_W_BF16X) unpack = std::max(unpack, n * k * 2);
    cast = std::max(cast, k);
  };
  // ---- weights ----
  add(static_cast<size_t>(kStreams) * D * 2);  // zero_se
  proj("lm_head", "lm_head", V, D);
  proj("ngram_memory.w_k", "ngram_memory.w_k", D, width);
  proj("ngram_memory.w_v", "ngram_memory.w_v", D, width);
  if (loom_on) add(L * 2 * D * 4);
  add(64 * 4);  // rope
  size_t proj_width = 0, unpack_experts = 0;
  for (size_t l = 0; l < L; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const int kind = x.layer_kinds[l];
    for (int pass = 0; pass < P; ++pass) {
      const std::string a = p + (pass ? "pass_mixer" : "mixer");
      for (int conn = 0; conn < 2; ++conn) add(kConnOut * 4), add(3 * 4);  // make_conn: base, alpha
      // f32_of copies nothing: the published folders store the biases, D and the sinks in f32.
      if (kind == Metis17Spec::kMamba3) {
        proj(a + ".zx_proj", a + ".zx_proj", 2 * H * Pm, D);
        proj(a + ".dt_proj", a + ".dt_proj", ctrl_w, D);
        proj(a + ".out_proj", a + ".out_proj", D, H * Pm);
      } else {
        const bool csa = kind == Metis17Spec::kCsa;
        const size_t C = csa ? 4 * 256 : 2 * 256;
        proj_width = std::max(proj_width, 768 + C + (csa ? 256 : 0) + (csa && long_context ? 1024 + 16 : 0));
        proj(a + ".q_down", a + ".q_down", 512, D);
        proj(a + ".window_kv", a + ".window_kv", 256, D);
        proj(a + ".compress_proj", a + ".compress_proj", C, D);
        if (csa) proj(a + ".indexer_kv_proj", a + ".indexer_kv_proj", 256, D);
        if (csa && long_context) {
          proj(a + ".indexer_q_proj", a + ".indexer_q_proj", 1024, 512);
          proj(a + ".indexer_head_weights", a + ".indexer_head_weights", 16, D);
        }
        proj(a + ".q_up", a + ".q_up", 16 * 256, 512);
        for (int g = 0; g < 4; ++g) proj(a + ".out_group", a + ".out_group", 512, 1024, g);
        proj(a + ".out_proj", a + ".out_proj", D, 4 * 512);
      }
    }
    const std::string moe = p + "moe.";
    proj(moe + "latent_down", moe + "latent_down", Lat, D);
    proj(moe + "latent_up", moe + "latent_up", D, Lat);
    proj(moe + "shared_expert.gate_up", moe + "shared_expert.gate_up", 2 * Ish, D);
    proj(moe + "shared_expert.down", moe + "shared_expert.down", D, Ish);
    proj(moe + "router", moe + "router", E + 1, D);  // held in bf16 (bf16_proj)
    if (P > 1) proj(moe + "pass_router", moe + "pass_router", E + 1, D);
    if (!offloaded) {
      const lx_wtype g = format_of(moe + "local_experts.gate_up"), d = format_of(moe + "local_experts.down");
      const std::string unit = moe + "local_experts";
      if (bf16x_copy_made(formats, unit) && g == LX_W_BF16 && d == LX_W_BF16) {
        Footprint::Copy& copy = f.copies[unit];
        copy.bytes += copy_size(source(moe + "local_experts.gate_up", -1), E * 2 * I, Lat);
        copy.bytes += copy_size(source(moe + "local_experts.down", -1), E * Lat, I);
        copy.source += (E * 2 * I * Lat + E * Lat * I) * 2;
      }
      size_t u = 0;
      if (g == LX_W_BF16X) u += (E * 2 * I * Lat * 2 + 255) / 256 * 256;
      if (d == LX_W_BF16X) u += E * Lat * I * 2;
      unpack_experts = std::max(unpack_experts, u);
    }
  }
  unpack = std::max(unpack, unpack_experts);
  if (unpack) add(unpack);
  // ---- state ----
  for (int pass = 0; pass < P; ++pass)
    for (size_t l = 0; l < L; ++l) {
      const int kind = x.layer_kinds[l];
      if (kind == Metis17Spec::kMamba3) {
        add(S * H * R * 4);
        add(S * H * Pm * N * 4);
        add(S * H * N * 4);
        add(S * H * Pm * 4);
      } else {
        const bool csa = kind == Metis17Spec::kCsa;
        const size_t ratio = static_cast<size_t>(csa ? x.csa_ratio : x.hca_ratio);
        const size_t ring = csa ? 8 : static_cast<size_t>(x.hca_ratio);
        const size_t raw_width = (csa ? 4 * 256 : 2 * 256) + (csa ? 256 : 0);
        const size_t cap = static_cast<size_t>(kv_capacity) / ratio + 1;
        add(S * 128 * 256 * 2);
        add(S * ring * raw_width * 4);
        add(S * cap * 256 * 2);
        if (csa) add(S * cap * 64 * 2);
        if (csa && long_context) add(S * 1040 * 4);
      }
    }
  // ---- the n-gram memory's rows ----
  add(T * width * 2);
  // ---- scratch ----
  add(T * D4 * 4);                        // streams
  if (loom_on) add(L * T * D4 * 4);       // p0
  add(T * D * 4);                         // p0_exit
  add(T * kConnOut * 4);                  // ctrl
  add(T * kStreams * 4);                  // write
  add(T * kStreams * 4);                  // write_moe
  add(T * D * 4);                         // update
  add(std::min<size_t>(T, kBatchRows) * D * 4);  // update2
  add(T * D * 2);                         // h
  add(T * 2 * D * 4);                     // ng_kv
  add(T * 2 * H * Pm * 4);                // zx
  add(T * ctrl_w * 4);                    // mctrl
  add(T * H * Pm * 2);                    // y
  if (proj_width > 0) {
    add(T * proj_width * 4);
    add(T * 512 * 2);
    add(T * 256 * 2);
    add(T * 4096 * 4);
    add(T * 4096 * 4);
    add(T * 2048 * 2);
  }
  if (long_context) {
    add(T * static_cast<size_t>(x.csa_top_k) * 4);
    add((T / 16 + 2 * S) * (static_cast<size_t>(kv_capacity) / static_cast<size_t>(x.csa_ratio) + 1) * 4);
  }
  add(T * Lat * 4);                       // lat
  add(T * Lat * 2);                       // latent
  add(T * ((E + 1 + 7) / 8 * 8) * 4);     // rlog
  add(T * kMaxSlots * 4);                 // ids
  add(T * kMaxSlots * 4);                 // rw
  add(T * Lat * 4);                       // routed
  add(T * 2 * Ish * 4);                   // sgu
  add(T * Ish * 2);                       // sact
  add(S * D4 * 4);                        // last_streams
  add(S * D * 4);                         // last_exit
  add(T * D * 4);                         // final_rows
  add(T * D * 2);                         // hidden
  cast = std::max(cast, D4);
  add(T * cast * 2);                      // cast_bf
  {
    const int slots = std::max(x.expert_slots, c.num_experts_per_tok);
    const int i = static_cast<int>(I), lat = static_cast<int>(Lat), e = static_cast<int>(E), t = max_tokens;
    const DecodeRows rows = decode_rows(offloaded ? LX_W_BF16 : format_of("layers.0.moe.local_experts.gate_up"));
    add(static_cast<size_t>(std::max(lx_moe_decode_workspace_bytes(kGemvRows, i, slots),
                                     lx_moe_bf16x_workspace_bytes(kGemvRows, i, slots))));
    int64_t ws = 0, grouped = 0;
    const int kmax = std::max({static_cast<int>(D4), static_cast<int>(2 * H * Pm), 4096, 2048, static_cast<int>(Ish),
                               lat, static_cast<int>(width), static_cast<int>(D)});
    for (lx_math math : {LX_MATH_BF16, formats.prefill_math, LX_MATH_FP8})
      ws = std::max(ws, lx_gemm_workspace_bytes(t, kmax, math));
    for (lx_math math : {LX_MATH_BF16, formats.expert_math, LX_MATH_FP8})
      grouped = std::max(grouped, lx_moe_grouped_workspace_bytes(t, lat, i, e, slots, math));
    if (rows.experts > kGemvRows) grouped = std::max(grouped, lx_moe_decode_workspace_bytes(std::min(t, rows.experts), i, slots));
    add(static_cast<size_t>(std::max<int64_t>(ws, 256)));
    add(static_cast<size_t>(std::max<int64_t>(grouped, 256)));
  }
  add((3 * T + (S + 1) + 3 * S) * 4);     // the step's metadata
  return f;
}

// ---- construction --------------------------------------------------------------------------

Metis17Model::Metis17Model(const std::string& dir, const MetisConfig& c, const ModelWeights& weights,
                           const ModelFormats& formats, int max_slots, int kv_capacity, int max_tokens,
                           offload::ExpertOffload* experts)
    : cfg_(c), slot_len_(max_slots, 0), history_(max_slots), impl_(new Impl) {
  struct FreeOnThrow {
    Impl*& impl;
    bool armed = true;
    ~FreeOnThrow() {
      if (armed) {
        delete impl;
        impl = nullptr;
      }
    }
  } free_on_throw{impl_};
  if (!c.metis17) throw std::runtime_error("Metis17Model needs a Metis-1.7 config");
  const Metis17Spec& x = c.m17;
  Impl& m = *impl_;
  m.offload = experts;
  m.formats = formats;
  m.dense_math = formats.prefill_math;
  m.expert_math = formats.expert_math;
  m.bf16x_kernels = lx_bf16x_row_bytes(1024) > 0;
  if (formats.bf16x_decode && !m.bf16x_kernels) throw std::runtime_error("bf16x_decode: this backend has no BF16X kernels");
  if (c.n_streams != kStreams) throw std::runtime_error("Metis-1.7 has 4 residual streams");
  m.D = c.hidden_size;
  m.L = c.num_hidden_layers;
  m.P = c.num_passes;
  m.V = c.vocab_size;
  m.E = c.n_routed_experts;
  m.K0 = c.num_experts_per_tok;
  m.Slots = x.expert_slots;
  m.Lat = c.latent_dim;
  m.Iexp = c.expert_intermediate_size;
  m.Ish = c.shared_expert_intermediate_size;
  m.Pm = x.mamba_head_dim;
  m.H = c.hidden_size * x.mamba_expand / x.mamba_head_dim;
  m.N = x.mamba_d_state;
  m.R = static_cast<int>(x.mamba_d_state * x.mamba_rope_fraction) / 2;
  m.ctrl_w = 2 * m.N + 3 * m.H + m.R;
  m.max_tokens = max_tokens;
  m.max_slots = max_slots;
  m.kv_capacity = kv_capacity;
  m.eps = c.rms_norm_eps;
  m.mamba_eps = x.mamba_norm_eps;
  m.residual_scale = x.residual_scale;
  m.sinkhorn = x.mhc_sinkhorn_iterations;
  m.loom_on = x.loom_highway && m.P > 1;
  if (m.P < 1 || m.P > 2) throw std::runtime_error("Metis-1.7 runs one or two passes");
  if (m.N != 128 || m.Pm != 64 || m.R != 32 || x.mamba_n_groups != 1)
    throw std::runtime_error("the Mamba-3 kernels are built for 128 state dims, heads of 64 and one group");
  if (m.Slots > kMaxSlots || m.K0 > kMaxSlots) throw std::runtime_error("more routed slots than the kernels take");
  if (c.num_attention_heads != 16 || c.head_dim != 256 || x.attention_rope_dims != 64 || x.attention_window != 128 ||
      x.attention_query_rank != 512 || x.attention_output_groups != 4 || x.attention_group_rank != 512 ||
      x.rope_base_context != 4096 || x.hca_ratio != 128 || x.csa_ratio != 4)
    throw std::runtime_error("the attention kernels are built for Metis-1.7's geometry (docs/METIS17.md)");
  const int D = m.D, V = m.V, E = m.E;
  const int64_t D4 = static_cast<int64_t>(kStreams) * D;
  // Past the base context the CSA layers select their blocks with the indexer (docs/METIS17.md).
  m.long_context = kv_capacity > x.rope_base_context &&
                   std::find(x.layer_kinds.begin(), x.layer_kinds.end(), Metis17Spec::kCsa) != x.layer_kinds.end();
  if (m.long_context) {
    if (x.csa_select_stride != 16 || x.indexer_heads != 16 || x.indexer_head_dim != 64 || x.csa_top_k < 1 ||
        x.csa_top_k > 2048)
      throw std::runtime_error("the CSA indexer kernels are built for groups of 16, 16 heads of 64 and up to 2048 "
                               "selected blocks (docs/METIS17.md)");
    m.top_k = x.csa_top_k;
  }

  // One arena for every allocation below, sized by footprint, which walks them in the same terms.
  m.reserve(footprint(c, weights.held(), formats, max_slots, kv_capacity, max_tokens, experts != nullptr, &weights).total());

  // ---- weights ----
  m.embed = need(weights, "embed_tokens.weight", LX_BF16, {V, D});
  m.zero_se = m.alloc<uint16_t>(static_cast<size_t>(kStreams) * D);
  m.final_norm = need(weights, "final_norm.weight", LX_BF16, {2, D});
  m.head = make_proj(m, weights, "lm_head", V, D);
  const int width = x.ngram_width();
  m.ng_k = make_proj(m, weights, "ngram_memory.w_k", D, width);
  m.ng_v = make_proj(m, weights, "ngram_memory.w_v", D, width);
  const int64_t sites = static_cast<int64_t>(x.ngram_injection_layers.size());
  m.ng_qnorm = need(weights, "ngram_memory.query_norms", LX_BF16, {sites, D});
  m.ng_knorm = need(weights, "ngram_memory.key_norms", LX_BF16, {sites, D});
  m.inject.assign(static_cast<size_t>(m.L), -1);
  for (size_t i = 0; i < x.ngram_injection_layers.size(); ++i) m.inject[static_cast<size_t>(x.ngram_injection_layers[i])] = static_cast<int>(i);
  m.split = m.L;
  for (int l : x.ngram_injection_layers) m.split = std::min(m.split, l);
  if (m.loom_on) {
    std::vector<float> g = host_values(weights, "loom_highway_gate", {m.L, 2, D});
    for (float& v : g) v = std::tanh(v);
    m.loom = upload(m, g);
  }
  {
    // RoPE on the 64-dim tail: inverse frequencies theta^(-2i/64), and the YaRN ramp of each (the reference's
    // _get_yarn_inv_freq_and_ramp): ramp = clamp((base / wavelength - 1) / 31, 0, 1).
    std::vector<float> rope(64);
    for (int i = 0; i < 32; ++i) {
      const float inv = 1.0f / std::pow(x.rope_theta, static_cast<float>(2 * i) / 64.0f);
      const float wavelength = 2.0f * 3.14159265358979323846f / inv;
      const float ratio = static_cast<float>(x.rope_base_context) / wavelength;
      rope[static_cast<size_t>(i)] = inv;
      rope[static_cast<size_t>(32 + i)] = std::min(1.0f, std::max(0.0f, (ratio - 1.0f) / 31.0f));
    }
    m.rope = upload(m, rope);
  }

  const int Lat = m.Lat, I = m.Iexp, Ish = m.Ish, H = m.H, Pm = m.Pm, N = m.N;
  size_t unpack_experts = 0;
  for (int l = 0; l < m.L; ++l) {
    Impl::Layer layer;
    const std::string p = "layers." + std::to_string(l) + ".";
    layer.mixer_norm = need(weights, p + "mixer_norm.weight", LX_BF16, {2, D});
    layer.moe_norm = need(weights, p + "moe_norm.weight", LX_BF16, {2, D});
    const int kind = x.layer_kinds[static_cast<size_t>(l)];
    for (int pass = 0; pass < m.P; ++pass) {
      const std::string a = p + (pass ? "pass_mixer" : "mixer");
      layer.mix_conn[pass] = make_conn(m, weights, p + (pass ? "pass_mixer_connection" : "mixer_connection"));
      layer.moe_conn[pass] = make_conn(m, weights, p + (pass ? "pass_moe_connection" : "moe_connection"));
      Impl::Mixer& mx = layer.mixer[pass];
      mx.kind = kind;
      if (kind == Metis17Spec::kMamba3) {
        mx.zx = make_proj(m, weights, a + ".zx_proj", 2 * H * Pm, D);
        mx.dt = make_proj(m, weights, a + ".dt_proj", m.ctrl_w, D);
        mx.out = make_proj(m, weights, a + ".out_proj", D, H * Pm);
        mx.prm.dt_bias = f32_of(m, weights, a + ".dt_bias", {H});
        mx.prm.B_norm = need(weights, a + ".B_norm.weight", LX_BF16, {N});
        mx.prm.C_norm = need(weights, a + ".C_norm.weight", LX_BF16, {N});
        mx.prm.B_bias = f32_of(m, weights, a + ".B_bias", {H, N});
        mx.prm.C_bias = f32_of(m, weights, a + ".C_bias", {H, N});
        mx.prm.D = f32_of(m, weights, a + ".D", {H});
        mx.prm.gate_w = need(weights, a + ".gate_norm.weight", LX_BF16, {H * Pm});
      } else {
        const bool csa = kind == Metis17Spec::kCsa;
        mx.C = csa ? 4 * 256 : 2 * 256;
        // CSA's row: the indexer's keys, and past the base context its query and head weights (kernels.h)
        mx.width = 768 + mx.C + (csa ? 256 : 0) + (csa && m.long_context ? 1024 + 16 : 0);
        m.proj_width = std::max(m.proj_width, mx.width);
        mx.q_down = make_proj(m, weights, a + ".q_down", 512, D);
        mx.window_kv = make_proj(m, weights, a + ".window_kv", 256, D);
        mx.compress = make_proj(m, weights, a + ".compress_proj", mx.C, D);
        if (csa) mx.indexer_kv = make_proj(m, weights, a + ".indexer_kv_proj", 256, D);
        if (csa && m.long_context) {
          mx.indexer_q = make_proj(m, weights, a + ".indexer_q_proj", 1024, 512);
          mx.indexer_w = make_proj(m, weights, a + ".indexer_head_weights", 16, D);
        }
        mx.q_up = make_proj(m, weights, a + ".q_up", 16 * 256, 512);
        const std::string og = a + ".out_group";
        const ModelWeights::Shape gs = weights.projection_shape(og);
        if (!gs.stack || gs.E != 4 || gs.N != 512 || gs.K != 1024)
          throw std::runtime_error(og + " does not have the shape [4, 512, 1024]");
        for (int g = 0; g < 4; ++g) mx.group[g] = from_weight(m, weights.projection_expert(og, g), og, 512, 1024);
        m.decode_mats[og] = MatrixDesc{mx.group[0].w.type, mx.group[0].x16 != nullptr, 4, 512, 1024};
        mx.out_proj = make_proj(m, weights, a + ".out_proj", D, 4 * 512);
        mx.q_norm = need(weights, a + ".q_norm.weight", LX_BF16, {512});
        mx.q_head_norm = need(weights, a + ".q_head_norm.weight", LX_BF16, {256});
        mx.kv_norm = need(weights, a + ".kv_norm.weight", LX_BF16, {256});
        mx.pos_bias = need(weights, a + ".compress_pos_bias", LX_BF16,
                           csa ? std::vector<int64_t>{2, 4, 256} : std::vector<int64_t>{128, 256});
        mx.sink = f32_of(m, weights, a + ".sink", {16});
        if (csa) {
          mx.idx_norm = need(weights, a + ".indexer_norm.weight", LX_BF16, {64});
          mx.idx_bias = need(weights, a + ".indexer_pos_bias", LX_BF16, {2, 4, 64});
        }
      }
    }
    const std::string moe = p + "moe.";
    layer.latent_down = make_proj(m, weights, moe + "latent_down", Lat, D);
    layer.latent_norm = need(weights, moe + "latent_norm.weight", LX_BF16, {Lat});
    layer.latent_up = make_proj(m, weights, moe + "latent_up", D, Lat);
    layer.shared_gu = make_proj(m, weights, moe + "shared_expert.gate_up", 2 * Ish, D);
    layer.shared_down = make_proj(m, weights, moe + "shared_expert.down", D, Ish);
    layer.router[0] = bf16_proj(m, weights, moe + "router.weight", E + 1, D);
    layer.sel_bias[0] = f32_of(m, weights, moe + "selection_bias", {E});
    // The image tokens' biases (checkpoints with a vision tower): used once enable_images turns images on.
    if (weights.find(moe + "vision_selection_bias").data) {
      layer.vis_bias[0] = f32_of(m, weights, moe + "vision_selection_bias", {E});
      if (m.P > 1) layer.vis_bias[1] = f32_of(m, weights, moe + "pass_vision_selection_bias", {E});
    }
    if (m.P > 1) {
      layer.router[1] = bf16_proj(m, weights, moe + "pass_router.weight", E + 1, D);
      layer.sel_bias[1] = f32_of(m, weights, moe + "pass_selection_bias", {E});
      layer.null_bias = host_values(weights, moe + "null_bias", {2})[1];
    }
    const std::string gu = moe + "local_experts.gate_up", dn = moe + "local_experts.down";
    const ModelWeights::Shape gs = weights.projection_shape(gu), ds = weights.projection_shape(dn);
    if (!gs.stack || gs.E != E || gs.N != 2 * I || gs.K != Lat || !ds.stack || ds.E != E || ds.N != Lat || ds.K != I)
      throw std::runtime_error("the expert stacks of layer " + std::to_string(l) + " do not have the config's shape");
    if (!experts) {
      const lx_weight* g = weights.projection(gu);
      const lx_weight* d = weights.projection(dn);
      if (!g || !d) throw std::runtime_error("missing expert stacks of layer " + std::to_string(l));
      layer.gate_up = *g;
      layer.down = *d;
      const std::string unit = moe + "local_experts";
      if (bf16x_copy_made(m.formats, unit) && g->type == LX_W_BF16 && d->type == LX_W_BF16) {
        layer.gate_up_x16 = encode_bf16x(m, g->data, static_cast<int64_t>(E) * 2 * I, Lat);
        layer.down_x16 = encode_bf16x(m, d->data, static_cast<int64_t>(E) * Lat, I);
      }
      if (g->type == LX_W_BF16X || d->type == LX_W_BF16X) {
        size_t b = 0;
        if (g->type == LX_W_BF16X) b += (static_cast<size_t>(E) * 2 * I * Lat * 2 + 255) / 256 * 256;
        if (d->type == LX_W_BF16X) b += static_cast<size_t>(E) * Lat * I * 2;
        unpack_experts = std::max(unpack_experts, b);
      }
      m.decode_mats[gu] = MatrixDesc{g->type, layer.gate_up_x16 != nullptr, E, 2 * I, Lat};
      m.decode_mats[dn] = MatrixDesc{d->type, layer.down_x16 != nullptr, E, Lat, I};
    }
    m.layers.push_back(std::move(layer));
  }
  m.unpack_bytes = std::max(m.unpack_bytes, unpack_experts);
  if (m.unpack_bytes) m.unpack = m.alloc<uint8_t>(m.unpack_bytes);

  // ---- state ----
  const size_t S = static_cast<size_t>(max_slots);
  m.mamba.resize(static_cast<size_t>(m.P * m.L));
  m.caches.resize(static_cast<size_t>(m.P * m.L));
  for (int pass = 0; pass < m.P; ++pass)
    for (int l = 0; l < m.L; ++l) {
      const size_t li = static_cast<size_t>(pass * m.L + l);
      const Impl::Mixer& mx = m.layers[static_cast<size_t>(l)].mixer[pass];
      if (mx.kind == Metis17Spec::kMamba3) {
        Impl::MambaState& st = m.mamba[li];
        st.angle = m.alloc<float>(S * H * m.R);
        st.ssm = m.alloc<float>(S * H * Pm * N);
        st.k = m.alloc<float>(S * H * N);
        st.v = m.alloc<float>(S * H * Pm);
      } else {
        const bool csa = mx.kind == Metis17Spec::kCsa;
        lx_m17_cache& cc = m.caches[li];
        cc.ratio = csa ? x.csa_ratio : x.hca_ratio;
        cc.ring = csa ? 8 : x.hca_ratio;
        cc.raw_width = mx.C + (csa ? 256 : 0);
        cc.cap = kv_capacity / cc.ratio + 1;
        cc.window = m.alloc<uint16_t>(S * 128 * 256);
        cc.raw = m.alloc<float>(S * cc.ring * cc.raw_width);
        cc.blocks = m.alloc<uint16_t>(S * cc.cap * 256);
        cc.index = csa ? m.alloc<uint16_t>(S * cc.cap * 64) : nullptr;
        cc.entry = csa && m.long_context ? m.alloc<float>(S * 1040) : nullptr;
        cc.pos_bias = mx.pos_bias;
        cc.kv_norm = mx.kv_norm;
        cc.idx_bias = mx.idx_bias;
        cc.idx_norm = mx.idx_norm;
      }
    }

  // ---- the n-gram memory ----
  m.ngram = std::make_unique<NgramMemory>(dir, x);
  if (m.ngram->width() != width) throw std::runtime_error("the n-gram memory's width differs from the config's");
  check(lx_rt_host_alloc(reinterpret_cast<void**>(&m.h_rows), static_cast<int64_t>(max_tokens) * width * 2),
        "pinned n-gram rows");
  m.d_rows = m.alloc<uint16_t>(static_cast<size_t>(max_tokens) * width);
  check(lx_rt_event_create(&m.rows_copied), "event");
  m.contexts.resize(static_cast<size_t>(max_tokens));

  // ---- scratch ----
  const size_t T = static_cast<size_t>(max_tokens);
  m.streams = m.alloc<float>(T * D4);
  if (m.loom_on) m.p0 = m.alloc<float>(static_cast<size_t>(m.L) * T * D4);
  m.p0_exit = m.alloc<float>(T * D);
  m.ctrl = m.alloc<float>(T * kConnOut);
  m.write = m.alloc<float>(T * kStreams);
  m.write_moe = m.alloc<float>(T * kStreams);
  m.update = m.alloc<float>(T * D);
  m.update2 = m.alloc<float>(std::min<size_t>(T, kBatchRows) * D);  // fused steps only
  m.h = m.alloc<uint16_t>(T * D);
  m.ng_kv = m.alloc<float>(T * 2 * D);
  m.zx = m.alloc<float>(T * 2 * H * Pm);
  m.mctrl = m.alloc<float>(T * m.ctrl_w);
  m.y = m.alloc<uint16_t>(T * H * Pm);
  if (m.proj_width > 0) {
    m.proj = m.alloc<float>(T * m.proj_width);
    m.q_lat = m.alloc<uint16_t>(T * 512);
    m.key = m.alloc<uint16_t>(T * 256);
    m.qfull = m.alloc<float>(T * 4096);
    m.att = m.alloc<float>(T * 4096);
    m.grp = m.alloc<uint16_t>(T * 2048);
  }
  if (m.long_context) {
    m.selected = m.alloc<int32_t>(T * static_cast<size_t>(m.top_k));
    const size_t rows = T / 16 + 2 * S, cap = static_cast<size_t>(kv_capacity / x.csa_ratio + 1);
    m.index_scores = m.alloc<float>(rows * cap);
  }
  m.lat = m.alloc<float>(T * Lat);
  m.latent = m.alloc<uint16_t>(T * Lat);
  m.rlog_ld = (E + 1 + 7) / 8 * 8;
  m.rlog = m.alloc<float>(T * m.rlog_ld);
  m.ids = m.alloc<int32_t>(T * kMaxSlots);
  m.rw = m.alloc<float>(T * kMaxSlots);
  m.routed = m.alloc<float>(T * Lat);
  m.sgu = m.alloc<float>(T * 2 * Ish);
  m.sact = m.alloc<uint16_t>(T * Ish);
  m.last_streams = m.alloc<float>(S * D4);
  m.last_exit = m.alloc<float>(S * D);
  m.final_rows = m.alloc<float>(T * D);
  m.hidden = m.alloc<uint16_t>(T * D);
  m.cast_capacity = std::max<size_t>(m.cast_capacity, static_cast<size_t>(D4));
  m.cast_bf = m.alloc<uint16_t>(T * m.cast_capacity);
  {
    const int slots = std::max(m.Slots, m.K0);
    const DecodeRows rows = decode_rows(m.layers.empty() ? LX_W_BF16 : m.layers.front().gate_up.type);
    m.experts_decode = rows.experts;
    m.gemv_rows = rows.gemv;
    m.moe_ws = m.alloc<uint8_t>(static_cast<size_t>(std::max(lx_moe_decode_workspace_bytes(kGemvRows, I, slots),
                                                             lx_moe_bf16x_workspace_bytes(kGemvRows, I, slots))));
    int64_t ws = 0, grouped = 0;
    const int kmax = std::max({static_cast<int>(D4), 2 * H * Pm, 4096, 2048, Ish, Lat, width, D});
    for (lx_math math : {LX_MATH_BF16, m.dense_math, LX_MATH_FP8})
      ws = std::max(ws, lx_gemm_workspace_bytes(max_tokens, kmax, math));
    for (lx_math math : {LX_MATH_BF16, m.expert_math, LX_MATH_FP8})
      grouped = std::max(grouped, lx_moe_grouped_workspace_bytes(max_tokens, Lat, I, E, slots, math));
    // The decode experts past kGemvRows tokens run in the grouped GEMM's workspace, which a step that takes them leaves
    // unused.
    if (m.experts_decode > kGemvRows) {
      const int wide = std::min(static_cast<int>(T), m.experts_decode);
      grouped = std::max(grouped, lx_moe_decode_workspace_bytes(wide, I, slots));
    }
    m.gemm_ws = m.alloc<uint8_t>(static_cast<size_t>(std::max<int64_t>(ws, 256)));
    m.grouped_ws = m.alloc<uint8_t>(static_cast<size_t>(std::max<int64_t>(grouped, 256)));
  }

  // ---- metadata: tokens | tok_seq | tok_pos [T] | cu [S + 1] | slots | start | has_state [S] ----
  m.meta_count = 3 * T + (S + 1) + 3 * S;
  m.d_meta = m.alloc<int32_t>(m.meta_count);
  check(lx_rt_host_alloc(reinterpret_cast<void**>(&m.h_meta), static_cast<int64_t>(m.meta_count * 4)), "pinned metadata");
  std::memset(m.h_meta, 0, m.meta_count * 4);
  check(lx_rt_event_create(&m.meta_copied), "event");
  m.d_tokens = m.d_meta;
  m.step.tok_seq = m.d_meta + T;
  m.step.tok_pos = m.d_meta + 2 * T;
  m.d_cu = m.d_meta + 3 * T;
  m.step.cu = m.d_cu;
  m.step.slots = m.d_cu + S + 1;
  m.step.start = m.d_cu + S + 1 + S;
  m.step.has_state = m.d_cu + S + 1 + 2 * S;
  if (std::getenv("LX_NO_GRAPHS")) m.use_graphs = false;
  // The fused decode connections: CUDA's and Metal's (a probe with no tokens answers 0 where the kernel runs).
  // LX_M17_FUSE=0 keeps the kernel-by-kernel path, for an A/B in one binary.
  const char* fuse_env = std::getenv("LX_M17_FUSE");
  const bool fuse_off = fuse_env && fuse_env[0] == '0';
  m.fused_connect = !fuse_off && lx::dispatch::has("lx_m17_connect") && lx_m17_connect(nullptr, nullptr, 0, D, nullptr) == 0;
  m.route_norm = m.fused_connect && lx::dispatch::has("lx_m17_route_norm") &&
                 lx_m17_route_norm(nullptr, 0, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0.0f, nullptr, nullptr, 0.0f,
                                   nullptr, m.Lat, nullptr) == 0;
  m.mamba_decode = !fuse_off && lx::dispatch::has("lx_m17_mamba3_decode");
  if (const char* e = std::getenv("LX_M17_FUSE_BATCH"); e && e[0] == '0') m.fuse_batch = false;
  if (const char* e = std::getenv("LX_M17_SIDE"); e && *e) m.side = std::atoi(e) & (kSideDt | kSideRouter | kSideShared);
  if (m.fused_connect) {
    for (void** q : {&m.dt_side, &m.router_side, &m.shared_side}) check(lx_rt_stream_create(q), "stream create");
    for (void** e : {&m.dt_fork, &m.dt_join, &m.router_fork, &m.router_join, &m.shared_fork, &m.shared_join})
      check(lx_rt_event_create(e), "event create");
  }
  free_on_throw.armed = false;
}

Metis17Model::~Metis17Model() { delete impl_; }

Metis17Model::Arena Metis17Model::arena() const { return Arena{impl_->arena.size, impl_->arena.used(), impl_->outside}; }

NgramMemory& Metis17Model::ngram() { return *impl_->ngram; }

bool Metis17Model::enable_images(int pad_token) {
  Impl& m = *impl_;
  for (const Impl::Layer& layer : m.layers)
    if (!layer.vis_bias[0] || (m.P > 1 && !layer.vis_bias[1])) return false;
  if (pad_token < 0 || pad_token >= cfg_.vocab_size) return false;
  m.image_pad = pad_token;
  return true;
}

void Metis17Model::reset_slot(int slot) {
  slot_len_[static_cast<size_t>(slot)] = 0;
  history_[static_cast<size_t>(slot)].clear();
}

std::vector<std::string> Metis17Model::placement_notes() const { return {impl_->ngram->placement()}; }

void Metis17Model::set_expert_census(bool on) {
  impl_->census = on;
  if (on) impl_->census_by_streams.clear();
}

// ---- the step ------------------------------------------------------------------------------

// The step's metadata, into pinned memory and across in one copy.
void Metis17Model::stage(const StepBatch& b, void* s) {
  Impl& m = *impl_;
  const int T = static_cast<int>(b.tokens.size());
  const int n_seq = static_cast<int>(b.slots.size());
  const size_t MT = static_cast<size_t>(m.max_tokens), S = static_cast<size_t>(m.max_slots);
  check(lx_rt_event_sync(m.meta_copied), "metadata copy");
  int32_t* tokens = m.h_meta;
  int32_t* tok_seq = m.h_meta + MT;
  int32_t* tok_pos = m.h_meta + 2 * MT;
  int32_t* cu = m.h_meta + 3 * MT;
  int32_t* slots = cu + S + 1;
  int32_t* start = slots + S;
  int32_t* has = start + S;
  std::memcpy(tokens, b.tokens.data(), 4 * static_cast<size_t>(T));
  std::memcpy(cu, b.cu_seqlens.data(), 4 * static_cast<size_t>(n_seq + 1));
  std::memcpy(slots, b.slots.data(), 4 * static_cast<size_t>(n_seq));
  for (int i = 0; i < n_seq; ++i) {
    const int slot = b.slots[static_cast<size_t>(i)];
    const int n = b.cu_seqlens[static_cast<size_t>(i) + 1] - b.cu_seqlens[static_cast<size_t>(i)];
    start[i] = slot_len_[static_cast<size_t>(slot)];
    has[i] = start[i] > 0;
    if (start[i] + n > m.kv_capacity) throw std::runtime_error("sequence longer than the context capacity");
    for (int t = b.cu_seqlens[static_cast<size_t>(i)]; t < b.cu_seqlens[static_cast<size_t>(i) + 1]; ++t) {
      tok_seq[t] = i;
      tok_pos[t] = start[i] + (t - b.cu_seqlens[static_cast<size_t>(i)]);
    }
  }
  check(lx_rt_copy(m.d_meta, m.h_meta, static_cast<int64_t>(m.meta_count * 4), LX_COPY_H2D, s), "metadata copy");
  check(lx_rt_event_record(m.meta_copied, s), "event");
}

// The n-gram values of every token of the step: decoded on the host while the device runs the layers before the first
// injection site, then sent across.
void Metis17Model::gather_ngram(const StepBatch& b, void* s) {
  Impl& m = *impl_;
  const int T = static_cast<int>(b.tokens.size());
  const int n_seq = static_cast<int>(b.slots.size());
  const int hist = m.ngram->history();
  for (int i = 0; i < n_seq; ++i) {
    const std::vector<uint32_t>& before = history_[static_cast<size_t>(b.slots[static_cast<size_t>(i)])];
    const int t0 = b.cu_seqlens[static_cast<size_t>(i)], t1 = b.cu_seqlens[static_cast<size_t>(i) + 1];
    for (int t = t0; t < t1; ++t) {
      NgramMemory::Context& c = m.contexts[static_cast<size_t>(t)];
      // the earlier ids: the slot's history, then the step's own tokens before this one
      const int own = t - t0;
      const int avail = static_cast<int>(before.size()) + own;
      c.n = std::min(hist, avail);
      for (int j = 0; j < c.n; ++j) {
        const int idx = avail - c.n + j;  // index into before ++ step tokens
        c.ids[j] = idx < static_cast<int>(before.size())
                       ? before[static_cast<size_t>(idx)]
                       : m.canon(b.tokens[static_cast<size_t>(t0 + idx - static_cast<int>(before.size()))]);
      }
      c.ids[c.n] = m.canon(b.tokens[static_cast<size_t>(t)]);
    }
  }
  check(lx_rt_event_sync(m.rows_copied), "n-gram copy");
  m.ngram->gather(m.contexts.data(), T, m.h_rows);
  check(lx_rt_copy(m.d_rows, m.h_rows, static_cast<int64_t>(T) * m.ngram->width() * 2, LX_COPY_H2D, s), "n-gram copy");
  check(lx_rt_event_record(m.rows_copied, s), "event");
}

void Metis17Model::read_ahead(const std::vector<int32_t>& tokens, int from, int end) {
  Impl& m = *impl_;
  from = std::max(0, from);
  end = std::min(end, static_cast<int>(tokens.size()));
  if (end <= from) return;
  const int hist = m.ngram->history();
  std::vector<NgramMemory::Context> ahead(static_cast<size_t>(end - from));
  for (int t = from; t < end; ++t) {
    NgramMemory::Context& c = ahead[static_cast<size_t>(t - from)];
    c.n = std::min(hist, t);
    for (int j = 0; j < c.n; ++j) c.ids[j] = m.canon(tokens[static_cast<size_t>(t - c.n + j)]);
    c.ids[c.n] = m.canon(tokens[static_cast<size_t>(t)]);
  }
  m.ngram->read_ahead(ahead.data(), static_cast<int>(ahead.size()));
}

void Metis17Model::forward(const StepBatch& b, float* logits, bool all_rows, void* s) {
  Impl& m = *impl_;
  const int T = static_cast<int>(b.tokens.size());
  const int n_seq = static_cast<int>(b.slots.size());
  if (T == 0) return;
  if (T > m.max_tokens) throw std::runtime_error("step has more tokens than max_tokens");
  if (n_seq > m.max_slots || static_cast<int>(b.cu_seqlens.size()) != n_seq + 1) throw std::runtime_error("bad step batch");
  if (!b.images.empty() && m.image_pad < 0) throw std::runtime_error("a step with image rows, and images are not on");
  for (const StepBatch::ImageRows& r : b.images) {
    if (r.count <= 0 || r.at < 0 || r.at + r.count > T || !r.embeds) throw std::runtime_error("bad image rows");
    for (int t = r.at; t < r.at + r.count; ++t)
      if (b.tokens[static_cast<size_t>(t)] != m.image_pad) throw std::runtime_error("image rows over a text token");
  }
  m.image_rows = b.images;
  struct Clear {
    std::vector<StepBatch::ImageRows>& rows;
    ~Clear() { rows.clear(); }
  } clear{m.image_rows};
  stage(b, s);
  // Part 1 (the layers before the first injection site) runs while the host decodes the n-gram rows.
  launch(T, n_seq, all_rows, logits, 1, s);
  gather_ngram(b, s);
  launch(T, n_seq, all_rows, logits, 2, s);
  const int hist = m.ngram->history();
  for (int i = 0; i < n_seq; ++i) {
    const size_t slot = static_cast<size_t>(b.slots[static_cast<size_t>(i)]);
    const int t0 = b.cu_seqlens[static_cast<size_t>(i)], t1 = b.cu_seqlens[static_cast<size_t>(i) + 1];
    slot_len_[slot] += t1 - t0;
    std::vector<uint32_t>& h = history_[slot];
    for (int t = std::max(t0, t1 - hist); t < t1; ++t) h.push_back(m.canon(b.tokens[static_cast<size_t>(t)]));
    if (static_cast<int>(h.size()) > hist) h.erase(h.begin(), h.end() - hist);
  }
}

// Replays a captured graph of the part for decode shapes (one token per sequence), else runs it eagerly.
void Metis17Model::launch(int T, int n_seq, bool all_rows, float* logits, int part, void* s) {
  Impl& m = *impl_;
  const bool capturable =
      m.use_graphs && T == n_seq && !m.census && !(m.offload && T > kGemvRows) && m.image_rows.empty();
  if (!capturable) {
    run(T, n_seq, all_rows, logits, part, s);
    return;
  }
  const Impl::GraphKey key{T, n_seq, all_rows, logits, part};
  auto it = m.graphs.find(key);
  if (it == m.graphs.end() && m.seen.count(key)) {
    const int capture = lx_rt_capture_begin(s);
    if (capture == LX_ERR_NOT_SUPPORTED) {
      m.use_graphs = false;
    } else {
      check(capture, "graph capture start");
      run(T, n_seq, all_rows, logits, part, s);
      void* exec = nullptr;
      check(lx_rt_capture_end(s, &exec), "graph capture end");
      it = m.graphs.emplace(key, exec).first;
    }
  }
  if (it != m.graphs.end()) {
    check(lx_rt_graph_launch(it->second, s), "graph launch");
  } else {
    run(T, n_seq, all_rows, logits, part, s);
    m.seen.insert(key);
  }
}

namespace {

// One hyper-connection read: the controller product, then the kernel (the mix into the streams in place, the mixer
// input h, the write weights into write_out).
void conn_read(Impl& m, const Impl::Conn& c, const void* norm, float* write_out, int T, void* s) {
  const int D4 = kStreams * m.D;
  if (T <= kGemvRows)
    LX_CHECK(lx_gemv_w(m.streams, LX_F32, D4, &c.ctrl, nullptr, LX_BF16, m.ctrl, LX_F32, kConnOut, T, kConnOut, D4, 1.0f,
                       0.0f, s));
  else
    linear(m, Proj{c.ctrl, nullptr, kConnOut, D4}, m.streams, LX_F32, D4, m.ctrl, LX_F32, kConnOut, T, s);
  LX_CHECK(lx_m17_mhc_read(m.streams, m.ctrl, kConnOut, c.base, c.alpha, m.sinkhorn, norm, m.eps, m.h, LX_BF16, write_out,
                           m.residual_scale, T, m.D, s));
}

// The write that ends an op, as a decode step defers it to the connection after it (lx_m17_connect): the write
// weights, the update (and the shared expert's, when it ran beside the routed experts), and the highway's parts.
struct PendingWrite {
  const float* write = nullptr;
  const float* update = nullptr;
  const float* update2 = nullptr;
  float* save = nullptr;
  float* mean = nullptr;
  const float* gate = nullptr;
  const float* src = nullptr;
};

// The deferred write and the read after it in one launch.
void connect(Impl& m, const Impl::Conn& c, const void* norm, const PendingWrite& w, float* write_out, int T, void* s) {
  lx_m17_connect_args a{};
  a.write = w.write;
  a.update = w.update;
  a.update2 = w.update2;
  a.save = w.save;
  a.mean = w.mean;
  a.gate = w.gate;
  a.src = w.src;
  a.controller = c.ctrl.data;
  a.base = c.base;
  a.alpha = c.alpha;
  a.iters = m.sinkhorn;
  a.norm_w = norm;
  a.eps = m.eps;
  a.h = m.h;
  a.write_out = write_out;
  a.scale = m.residual_scale;
  LX_CHECK(lx_m17_connect(m.streams, &a, T, m.D, s));
}

// Runs `body` on `side` beside the stream s: side waits for what s has issued so far, and s waits at join_into for what
// side issued (the caller places that wait).
template <typename Fn>
void fork(void* s, void* side, void* fork_event, void* join_event, Fn&& body) {
  check(lx_rt_event_record(fork_event, s), "event record");
  check(lx_rt_stream_wait(side, fork_event), "stream wait");
  body(side);
  check(lx_rt_event_record(join_event, side), "event record");
}
void join(void* s, void* join_event) { check(lx_rt_stream_wait(s, join_event), "stream wait"); }

void mamba_mixer(Impl& m, const Impl::Mixer& mx, Impl::MambaState& st, int T, int n_seq, bool beside, void* s) {
  const int D = m.D, HP = m.H * m.Pm;
  if (beside && T <= kGemvRows && (m.side & kSideDt)) {
    fork(s, m.dt_side, m.dt_fork, m.dt_join,
         [&](void* side) { linear(m, mx.dt, m.h, LX_BF16, D, m.mctrl, LX_F32, m.ctrl_w, T, side); });
    linear(m, mx.zx, m.h, LX_BF16, D, m.zx, LX_F32, 2 * HP, T, s);
    join(s, m.dt_join);
  } else {
    linear(m, mx.zx, m.h, LX_BF16, D, m.zx, LX_F32, 2 * HP, T, s);
    linear(m, mx.dt, m.h, LX_BF16, D, m.mctrl, LX_F32, m.ctrl_w, T, s);
  }
  // A decode step (a token per sequence) takes the decode kernel where the backend has it: the same bits.
  if (T == n_seq && m.mamba_decode)
    LX_CHECK(lx_m17_mamba3_decode(m.zx, 2 * HP, m.mctrl, m.ctrl_w, &mx.prm, st.angle, st.ssm, st.k, st.v, &m.step, n_seq,
                                  m.y, LX_BF16, m.H, m.mamba_eps, s));
  else
    LX_CHECK(lx_m17_mamba3(m.zx, 2 * HP, m.mctrl, m.ctrl_w, &mx.prm, st.angle, st.ssm, st.k, st.v, &m.step, n_seq, m.y,
                           LX_BF16, m.H, m.mamba_eps, s));
  linear(m, mx.out, m.y, LX_BF16, HP, m.update, LX_F32, D, T, s);
}

void attention_mixer(Impl& m, const Metis17Spec& x, const Impl::Mixer& mx, const lx_m17_cache& cache, int T, int n_seq,
                     void* s) {
  const int D = m.D, W = mx.width;
  float* pr = m.proj;
  linear(m, mx.q_down, m.h, LX_BF16, D, pr, LX_F32, W, T, s);
  linear(m, mx.window_kv, m.h, LX_BF16, D, pr + 512, LX_F32, W, T, s);
  linear(m, mx.compress, m.h, LX_BF16, D, pr + 768, LX_F32, W, T, s);
  const bool select = mx.kind == Metis17Spec::kCsa && m.long_context;
  if (mx.kind == Metis17Spec::kCsa) linear(m, mx.indexer_kv, m.h, LX_BF16, D, pr + 768 + mx.C, LX_F32, W, T, s);
  LX_CHECK(lx_m17_attn_prep(pr, W, mx.q_norm, mx.kv_norm, m.eps, m.q_lat, m.key, T, s));
  linear(m, mx.q_up, m.q_lat, LX_BF16, 512, m.qfull, LX_F32, 4096, T, s);
  if (select) {
    // Every token's indexer query: a group's first token selects for the group, and the cache keeps the last one.
    linear(m, mx.indexer_q, m.q_lat, LX_BF16, 512, pr + 2048, LX_F32, W, T, s);
    linear(m, mx.indexer_w, m.h, LX_BF16, D, pr + 3072, LX_F32, W, T, s);
  }
  // Blocks a sequence can complete in the step: one per token in a decode step, T / ratio + 1 at most otherwise.
  const int max_blocks = T == n_seq ? 1 : T / cache.ratio + 1;
  LX_CHECK(lx_m17_attn_pool(pr, W, &cache, &m.step, n_seq, max_blocks, m.eps, s));
  // Which sequences select (their end past the base context) is the device's decision, so a captured decode step
  // serves every length.
  if (select)
    LX_CHECK(lx_m17_index_select(pr, W, &cache, m.rope, m.top_k, &m.step, n_seq, m.selected, m.index_scores, T, s));
  LX_CHECK(lx_m17_attention(m.qfull, mx.q_head_norm, m.eps, m.key, &cache, mx.sink, m.rope, x.csa_compressed_horizon,
                            select ? m.selected : nullptr, m.top_k, &m.step, m.att, T, s));
  LX_CHECK(lx_m17_attn_store(pr, W, m.key, &cache, &m.step, T, s));
  for (int g = 0; g < 4; ++g)
    linear(m, mx.group[g], m.att + g * 1024, LX_F32, 4096, static_cast<uint16_t*>(m.grp) + g * 512, LX_BF16, 2048, T, s);
  linear(m, mx.out_proj, m.grp, LX_BF16, 2048, m.update, LX_F32, D, T, s);
}

// The MoE of a layer-pass into m.update. `decode`: a token of each sequence (routed_experts). `beside` (a fused
// step): the routing and the latent's norm take one launch, and in a step of at most kGemvRows tokens the router may
// run beside latent_down and the shared expert beside the routed experts (m.side); with `deferred` the shared
// expert's down product goes to m.update2 for the next connection to add (which waits for it), else it adds into
// m.update here.
void moe(Impl& m, const Impl::Layer& layer, int l, int pass, int T, bool decode, bool beside, bool deferred, void* s) {
  const int D = m.D, Lat = m.Lat, E = m.E;
  // An image's rows route again with the image tokens' bias in place of the text's, over the same logits (the
  // training's routing takes the bias per token); every other row keeps the routing it has.
  auto route_images = [&](int slots, int width) {
    for (const StepBatch::ImageRows& r : m.image_rows) {
      const size_t at = static_cast<size_t>(r.at);
      LX_CHECK(lx_m17_route(m.rlog + at * static_cast<size_t>(m.rlog_ld), m.rlog_ld, layer.vis_bias[pass],
                            m.ids + at * static_cast<size_t>(width), m.rw + at * static_cast<size_t>(width), r.count, E,
                            slots, m.K0, width, layer.null_bias, s));
    }
  };
  auto shared_up = [&](void* q) {
    linear(m, layer.shared_gu, m.h, LX_BF16, D, m.sgu, LX_F32, 2 * m.Ish, T, q);
    LX_CHECK(lx_silu_mul(m.sgu, 2 * m.Ish, m.sact, LX_BF16, T, m.Ish, q));
  };
  // The offload runtime reads every pass 16 wide (pass 0's last 8 slots null); the resident kernels take each pass's
  // own width.
  const int slots = pass == 0 ? m.K0 : m.Slots;
  const int width = m.offload ? m.Slots : slots;
  if (!beside) {
    linear(m, layer.latent_down, m.h, LX_BF16, D, m.lat, LX_F32, Lat, T, s);
    LX_CHECK(lx_rmsnorm(m.lat, LX_F32, layer.latent_norm, m.latent, LX_BF16, T, Lat, m.eps, s));
    linear(m, layer.router[pass], m.h, LX_BF16, D, m.rlog, LX_F32, m.rlog_ld, T, s);
    LX_CHECK(lx_m17_route(m.rlog, m.rlog_ld, layer.sel_bias[pass], m.ids, m.rw, T, E, slots, m.K0, width,
                          layer.null_bias, s));
    route_images(slots, width);
    routed_experts(m, layer, l, T, width, decode, s);
    linear(m, layer.latent_up, m.routed, LX_F32, Lat, m.update, LX_F32, D, T, s);
    shared_up(s);
    linear(m, layer.shared_down, m.sact, LX_BF16, m.Ish, m.update, LX_F32, D, T, s, 1.0f);
    return;
  }
  // Side streams only for GEMV-sized steps: past kGemvRows some products are GEMMs, which share the step's workspaces.
  const bool sides = T <= kGemvRows;
  const bool shared_side = sides && (m.side & kSideShared) != 0, router_side = sides && (m.side & kSideRouter) != 0;
  auto shared = [&](void* q) {
    shared_up(q);
    if (deferred) linear(m, layer.shared_down, m.sact, LX_BF16, m.Ish, m.update2, LX_F32, D, T, q);
  };
  if (shared_side)
    fork(s, m.shared_side, m.shared_fork, m.shared_join, shared);
  else
    shared(s);
  auto router = [&](void* q) { linear(m, layer.router[pass], m.h, LX_BF16, D, m.rlog, LX_F32, m.rlog_ld, T, q); };
  if (router_side) fork(s, m.router_side, m.router_fork, m.router_join, router);
  linear(m, layer.latent_down, m.h, LX_BF16, D, m.lat, LX_F32, Lat, T, s);
  if (router_side)
    join(s, m.router_join);
  else
    router(s);
  // the routing and the latent's norm in one launch where the backend has it (the same bits as the two calls)
  if (m.route_norm) {
    LX_CHECK(lx_m17_route_norm(m.rlog, m.rlog_ld, layer.sel_bias[pass], m.ids, m.rw, T, E, slots, m.K0, width,
                               layer.null_bias, m.lat, layer.latent_norm, m.eps, m.latent, Lat, s));
  } else {
    LX_CHECK(lx_rmsnorm(m.lat, LX_F32, layer.latent_norm, m.latent, LX_BF16, T, Lat, m.eps, s));
    LX_CHECK(lx_m17_route(m.rlog, m.rlog_ld, layer.sel_bias[pass], m.ids, m.rw, T, E, slots, m.K0, width,
                          layer.null_bias, s));
  }
  route_images(slots, width);
  routed_experts(m, layer, l, T, width, decode, s);
  linear(m, layer.latent_up, m.routed, LX_F32, Lat, m.update, LX_F32, D, T, s);
  if (shared_side) join(s, m.shared_join);
  if (!deferred) linear(m, layer.shared_down, m.sact, LX_BF16, m.Ish, m.update, LX_F32, D, T, s, 1.0f);
}

}  // namespace

// The step's device work. Part 1: the embedding and pass 0's layers before the first n-gram site. Part 2: the n-gram
// values' projections and everything after. Every host decision depends only on (T, n_seq, all_rows, part).
void Metis17Model::run(int T, int n_seq, bool all_rows, float* logits, int part, void* s) {
  Impl& m = *impl_;
  const Metis17Spec& x = cfg_.m17;
  const int D = m.D, L = m.L;
  const size_t D4 = static_cast<size_t>(kStreams) * D, TD4 = static_cast<size_t>(T) * D4;
  const size_t MTD4 = static_cast<size_t>(m.max_tokens) * D4;
  auto p0 = [&](int l) { return m.p0 + static_cast<size_t>(l) * MTD4; };

  // A fused step (fuse) defers each write to the connection after it (lx_m17_connect), so the write of the MoE of the
  // layer-pass before (pass, l) is the first thing the mixer's connection does; otherwise each write runs where it ends
  // its op. The last layer-pass's write runs alone before the final state.
  const bool fuse = m.fused_connect && (T <= kGemvRows || (m.fuse_batch && T == n_seq && T <= kBatchRows));
  auto is_last = [&](int pass, int l) { return pass == m.P - 1 && l == L - 1; };
  // The MoE write of layer-pass (pass, l): its update, the save of pass 0's streams for the highway, the highway's add for
  // the next layer of pass 1 (pass 0's last layer adds layer 0's, which pass 1 reads first), and pass 0's mean output.
  auto moe_write = [&](int pass, int l) {
    PendingWrite w;
    w.write = m.write_moe;
    w.update = m.update;
    if (fuse && !is_last(pass, l)) w.update2 = m.update2;
    if (m.loom_on) {
      if (pass == 0) w.save = p0(l);
      const int next = pass == 0 ? (l == L - 1 ? 0 : -1) : (l < L - 1 ? l + 1 : -1);
      if (next >= 0) {
        w.gate = m.loom + static_cast<size_t>(next) * 2 * D;  // tanh(gate[next, 0])
        w.src = p0(next);
      }
      if (pass == 0 && l == L - 1) w.mean = m.p0_exit;
    }
    return w;
  };
  auto apply = [&](const PendingWrite& w) {
    LX_CHECK(lx_m17_mhc_write(m.streams, w.write, w.update, w.save, w.gate, w.src, T, D, s));
    if (w.mean) LX_CHECK(lx_stream_mean(w.save, w.mean, T, kStreams, D, s));
  };

  auto layer_pass = [&](int pass, int l) {
    const Impl::Layer& layer = m.layers[static_cast<size_t>(l)];
    const size_t li = static_cast<size_t>(pass * L + l);
    const Impl::Mixer& mx = layer.mixer[pass];
    const void* mixer_norm = static_cast<const uint16_t*>(layer.mixer_norm) + static_cast<size_t>(pass) * D;
    const void* moe_norm = static_cast<const uint16_t*>(layer.moe_norm) + static_cast<size_t>(pass) * D;
    if (fuse) {
      PendingWrite before;
      if (pass > 0 || l > 0) before = l > 0 ? moe_write(pass, l - 1) : moe_write(pass - 1, L - 1);
      connect(m, layer.mix_conn[pass], mixer_norm, before, m.write, T, s);
    } else {
      conn_read(m, layer.mix_conn[pass], mixer_norm, m.write, T, s);
    }
    const int site = m.inject[static_cast<size_t>(l)];
    if (site >= 0)
      LX_CHECK(lx_m17_engram(m.h, LX_BF16, m.ng_kv, 2 * D, static_cast<const uint16_t*>(m.ng_qnorm) + site * D,
                             static_cast<const uint16_t*>(m.ng_knorm) + site * D, m.eps, T, D, s));
    if (mx.kind == Metis17Spec::kMamba3)
      mamba_mixer(m, mx, m.mamba[li], T, n_seq, fuse, s);
    else
      attention_mixer(m, x, mx, m.caches[li], T, n_seq, s);
    if (fuse) {
      PendingWrite w;
      w.write = m.write;
      w.update = m.update;
      connect(m, layer.moe_conn[pass], moe_norm, w, m.write_moe, T, s);
    } else {
      LX_CHECK(lx_m17_mhc_write(m.streams, m.write, m.update, nullptr, nullptr, nullptr, T, D, s));
      conn_read(m, layer.moe_conn[pass], moe_norm, m.write_moe, T, s);
    }
    moe(m, layer, l, pass, T, T == n_seq, fuse, fuse && !is_last(pass, l), s);
    if (!fuse || is_last(pass, l)) apply(moe_write(pass, l));
  };

  if (part == 1) {
    LX_CHECK(lx_embed_streams(m.embed, m.d_tokens, m.zero_se, m.streams, T, kStreams, D, s));
    // An image's rows start as copies of its embeddings in every stream, as a token's start as its embedding's.
    for (const StepBatch::ImageRows& r : m.image_rows)
      for (int k = 0; k < kStreams; ++k)
        LX_CHECK(lx_copy2d(r.embeds, LX_BF16, D, m.streams + (static_cast<size_t>(r.at) * kStreams + k) * D, LX_F32,
                           kStreams * D, r.count, D, s));
    for (int l = 0; l < m.split; ++l) layer_pass(0, l);
    return;
  }
  // the n-gram values' keys and values, for every site and pass
  const int width = x.ngram_width();
  linear(m, m.ng_k, m.d_rows, LX_BF16, width, m.ng_kv, LX_F32, 2 * D, T, s);
  linear(m, m.ng_v, m.d_rows, LX_BF16, width, m.ng_kv + D, LX_F32, 2 * D, T, s);
  for (int pass = 0; pass < m.P; ++pass)
    for (int l = pass == 0 ? m.split : 0; l < L; ++l) layer_pass(pass, l);

  // The final state: the streams' mean plus the highway's share of pass 0's mean output, normalized, through the head.
  const int rows = all_rows ? T : n_seq;
  const float* fs = m.streams;
  const float* fe = m.p0_exit;
  if (!all_rows) {
    LX_CHECK(lx_gather_last(m.streams, m.d_cu, m.last_streams, n_seq, static_cast<int>(D4), s));
    if (m.loom_on) LX_CHECK(lx_gather_last(m.p0_exit, m.d_cu, m.last_exit, n_seq, D, s));
    fs = m.last_streams;
    fe = m.last_exit;
  }
  (void)TD4;
  LX_CHECK(lx_m17_final(fs, m.loom_on ? m.loom + (static_cast<size_t>(L - 1) * 2 + 1) * D : nullptr,
                        m.loom_on ? fe : nullptr, m.final_rows, rows, D, s));
  LX_CHECK(lx_rmsnorm(m.final_rows, LX_F32, static_cast<const uint16_t*>(m.final_norm) + static_cast<size_t>(m.P - 1) * D,
                      m.hidden, LX_BF16, rows, D, m.eps, s));
  linear(m, m.head, m.hidden, LX_BF16, D, logits, LX_F32, m.V, rows, s);
}

// ---- prefix snapshots ----------------------------------------------------------------------

// A slot's state after `length` tokens is fixed-size recurrent state and the attention caches' rings, plus the
// compressed blocks completed so far; nothing in it depends on the context capacity, so a snapshot taken by an engine
// with one capacity restores into another. Per (pass, layer), in order:
//   Mamba-3     angle [H, R], ssm [H, P, N], k [H, N], v [H, P]           f32
//   attention   window [128, 256] bf16, raw [ring, raw_width] f32 (both indexed by position, so a restore at the
//               same length lines up), blocks [length / ratio, 256] bf16, CSA: index [length / ratio, 64] bf16 and,
//               past the base context, entry [1040] f32
// The host's part, the canonical ids the next token's n-gram keys read, comes back from the prefix's tokens.
namespace {

template <typename Fn>
void each_piece17(const Metis17Model::Impl& m, int slot, int length, Fn&& piece) {
  const size_t S = static_cast<size_t>(slot);
  const size_t H = static_cast<size_t>(m.H), R = static_cast<size_t>(m.R), Pm = static_cast<size_t>(m.Pm),
               N = static_cast<size_t>(m.N);
  for (int pass = 0; pass < m.P; ++pass)
    for (int l = 0; l < m.L; ++l) {
      const size_t li = static_cast<size_t>(pass * m.L + l);
      if (m.layers[static_cast<size_t>(l)].mixer[pass].kind == Metis17Spec::kMamba3) {
        const Metis17Model::Impl::MambaState& st = m.mamba[li];
        piece(st.angle + S * H * R, sizeof(float) * H * R);
        piece(st.ssm + S * H * Pm * N, sizeof(float) * H * Pm * N);
        piece(st.k + S * H * N, sizeof(float) * H * N);
        piece(st.v + S * H * Pm, sizeof(float) * H * Pm);
      } else {
        const lx_m17_cache& c = m.caches[li];
        const size_t blocks = static_cast<size_t>(std::min(length / c.ratio, c.cap));
        piece(static_cast<uint16_t*>(c.window) + S * 128 * 256, sizeof(uint16_t) * 128 * 256);
        piece(c.raw + S * static_cast<size_t>(c.ring) * c.raw_width, sizeof(float) * c.ring * c.raw_width);
        if (blocks > 0) piece(static_cast<uint16_t*>(c.blocks) + S * c.cap * 256, sizeof(uint16_t) * blocks * 256);
        if (c.index && blocks > 0) piece(static_cast<uint16_t*>(c.index) + S * c.cap * 64, sizeof(uint16_t) * blocks * 64);
        if (c.entry) piece(c.entry + S * 1040, sizeof(float) * 1040);
      }
    }
}

}  // namespace

size_t Metis17Model::slot_state_bytes(int length) const {
  size_t total = 0;
  each_piece17(*impl_, 0, length, [&total](const void*, size_t bytes) { total += bytes; });
  return total;
}

void Metis17Model::save_slot(int slot, void* dst, int length, void* stream) {
  const Impl& m = *impl_;
  if (slot < 0 || slot >= m.max_slots || length < 0 || length > m.kv_capacity)
    throw std::runtime_error("save_slot: slot or length out of range");
  if (slot_len_.at(static_cast<size_t>(slot)) != length)
    throw std::runtime_error("save_slot: a Metis-1.7 slot is saved at the length it holds");
  char* out = static_cast<char*>(dst);
  size_t off = 0;
  each_piece17(m, slot, length, [&](const void* src, size_t bytes) {
    check(lx_rt_copy(out + off, src, static_cast<int64_t>(bytes), LX_COPY_DEFAULT, stream), "slot state copy");
    off += bytes;
  });
}

void Metis17Model::restore_slot(int slot, const void* src, int length, const int32_t* tokens, void* stream) {
  Impl& m = *impl_;
  if (slot < 0 || slot >= m.max_slots || length < 0 || length > m.kv_capacity)
    throw std::runtime_error("restore_slot: slot or length out of range");
  if (length > 0 && tokens == nullptr) throw std::runtime_error("restore_slot: Metis-1.7 needs the prefix's tokens");
  const char* in = static_cast<const char*>(src);
  size_t off = 0;
  each_piece17(m, slot, length, [&](const void* dst, size_t bytes) {
    check(lx_rt_copy(const_cast<void*>(dst), in + off, static_cast<int64_t>(bytes), LX_COPY_DEFAULT, stream),
          "slot state copy");
    off += bytes;
  });
  slot_len_.at(static_cast<size_t>(slot)) = length;
  // The n-gram keys of the next token read the canonical ids of the last history() tokens.
  std::vector<uint32_t>& h = history_.at(static_cast<size_t>(slot));
  h.clear();
  for (int t = std::max(0, length - m.ngram->history()); t < length; ++t)
    h.push_back(m.canon(tokens[static_cast<size_t>(t)]));
}

std::string Metis17Model::state_layout() const {
  const Impl& m = *impl_;
  std::string out = "metis17/1 passes=" + std::to_string(m.P) + " layers=" + std::to_string(m.L) + " mamba=" +
                    std::to_string(m.H) + "," + std::to_string(m.R) + "," + std::to_string(m.Pm) + "," +
                    std::to_string(m.N) + " ngram=" + std::to_string(m.ngram->history());
  for (int pass = 0; pass < m.P; ++pass)
    for (int l = 0; l < m.L; ++l) {
      const size_t li = static_cast<size_t>(pass * m.L + l);
      if (m.layers[static_cast<size_t>(l)].mixer[pass].kind == Metis17Spec::kMamba3) {
        out += " m";
      } else {
        const lx_m17_cache& c = m.caches[li];
        out += " a" + std::to_string(c.ratio) + "," + std::to_string(c.ring) + "," + std::to_string(c.raw_width) +
               (c.index ? ",i" : "") + (c.entry ? ",e" : "");
      }
    }
  return out;
}

// ---- traffic -------------------------------------------------------------------------------

DecodeTraffic Metis17Model::decode_traffic(int context) const {
  const Impl& m = *impl_;
  // The matrices as this model holds them (their formats, their decode copies); one it does not hold is not read
  // (traffic.cpp: CSA's indexer query within the base context, the routed experts when they are offloaded).
  return count_decode_traffic(
      cfg_,
      [&m](const std::string& name, int64_t E, int64_t N, int64_t K) {
        const auto it = m.decode_mats.find(name);
        if (it == m.decode_mats.end()) return MatrixDesc{};
        if (it->second.E != E || it->second.N != N || it->second.K != K)
          throw std::runtime_error("decode traffic: " + name + " is not the shape its config gives");
        return it->second;
      },
      context);
}

// ---- the factory ---------------------------------------------------------------------------

std::unique_ptr<Model> make_model(const std::string& dir, const MetisConfig& config, const ModelWeights& weights,
                                  const ModelFormats& formats, int max_slots, int kv_capacity, int max_tokens,
                                  offload::ExpertOffload* experts, bool speculative) {
  if (config.metis17)
    return std::make_unique<Metis17Model>(dir, config, weights, formats, max_slots, kv_capacity, max_tokens, experts);
  return std::make_unique<MetisModel>(config, weights, formats, max_slots, kv_capacity, max_tokens, experts, speculative);
}

}  // namespace lx
