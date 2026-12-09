// Metis-1.7's kernels on Metal (kernels/metis17.metal): the contracts of kernels.h's "Metis-1.7" section, as
// engine/cuda/metis17.cu implements them. One dispatch per kernel. Every output is written by one thread, so a row's
// bits never depend on the other rows of its step.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "metal/backend.h"
#include "metal/kernels/args.h"

using namespace lx::metal;

namespace {

constexpr int kS = 4;            // residual streams
constexpr int kP = 64;           // Mamba-3 head dim
constexpr int kN = 128;          // state dims
constexpr int kR = 32;           // rotary angles
constexpr int kHeads = 16;       // attention heads
constexpr int kDh = 256;         // attention head dim
constexpr int kWindow = 128;     // the window ring
constexpr int kMhcMaxD = 2048;   // the hyper-connection kernel: 256 threads x 8 columns
constexpr int kConnMixCols = 256;  // and its mix: columns per threadgroup
constexpr int kConnPart = 36;    // floats per column group's sums (kernels/metis17.metal, kM17ConnPart)
constexpr int kAttnSplit = 16;     // most ranks of a token's attention (kernels/metis17.metal, kM17AttnSplit)
constexpr int kMaxSlots = 16;    // routed slots per token
constexpr int kMaxExperts = 512; // routing: 32 lanes x 16 experts
constexpr int kStride = 16;      // tokens of a CSA selection group
constexpr int kIdxQ = 2048;      // the indexer query's columns in a projection row
constexpr int kEntry = 1040;     // an entry row: the 16 x 64 query and 16 head-weight logits
constexpr int kScoreThreads = 256;
constexpr int kPickThreads = 512;
constexpr int kMaxTopK = 2048;

// The step's arrays. A count the caller does not know (-1) gives its array an unknown extent: the range then runs to
// the end of the buffer that holds it. The tokens, starts and has_state arrays are taken only when the kernel reads them.
M17StepArgs step_args(void* stream, const lx_m17_step* s, int T, int n_seq, bool tokens, bool starts, bool has_state) {
  const size_t tb = T >= 0 ? size_t(T) * 4 : kUnknownExtent;
  const size_t sb = n_seq >= 0 ? size_t(n_seq) * 4 : kUnknownExtent;
  M17StepArgs r{};
  if (tokens) {
    r.tok_seq = addr(stream, s->tok_seq, tb);
    r.tok_pos = addr(stream, s->tok_pos, tb);
  }
  r.cu = addr(stream, s->cu, n_seq >= 0 ? size_t(n_seq + 1) * 4 : kUnknownExtent);
  r.slots = addr(stream, s->slots, sb);
  if (starts) r.start = addr(stream, s->start, sb);
  if (has_state) r.has_state = addr(stream, s->has_state, sb);
  return r;
}

// The cache's sizes and ring geometry; its arrays are added by the caller, for the access it makes.
M17CacheArgs cache_shape(const lx_m17_cache* c) {
  M17CacheArgs r{};
  r.ring = c->ring;
  r.raw_width = c->raw_width;
  r.cap = c->cap;
  r.ratio = c->ratio;
  return r;
}

// Per-stream scratch, one buffer per use (kScratch*), so two uses never look like a hazard to each other. Old buffers
// are kept when one grows: a recorded step may still point into them.
enum { kScratchConnect, kScratchAttention, kScratchCount };
void* m17_scratch(void* stream, int which, size_t bytes) {
  struct Scratch {
    void* ptr = nullptr;
    size_t bytes = 0;
    std::vector<void*> old;
  };
  static std::mutex mu;
  static std::unordered_map<Stream*, std::array<Scratch, kScratchCount>> scratch;
  std::lock_guard<std::mutex> g(mu);
  Scratch& s = scratch[stream_of(stream)][which];
  if (s.bytes < bytes) {
    if (s.ptr) s.old.push_back(s.ptr);
    void* p = nullptr;
    // Doubling, so a step count that creeps up keeps few old buffers.
    const size_t want = std::max({bytes, 2 * s.bytes, size_t{256} << 10});
    if (Device::get().alloc(&p, want) != kOk) return nullptr;
    s.ptr = p;
    s.bytes = want;
  }
  return s.ptr;
}

}  // namespace

extern "C" {

int lx_m17_mhc_read(float* streams, const float* proj, int ld_proj, const float* base, const float* alpha, int iters,
                    const void* norm_w, float eps, void* h, lx_dtype h_dtype, float* write_out, float scale, int T, int D,
                    void* stream) {
  static Kernel k("m17_mhc_read");
  if (T <= 0) return kOk;
  if (!streams || !proj || !base || !alpha || !norm_w || !h || !write_out || D <= 0 || D > kMhcMaxD || ld_proj < 24 ||
      !valid_dtype(h_dtype))
    return kInvalidValue;
  M17MhcReadArgs a{};
  a.streams = addr_w(stream, streams, size_t(T) * kS * D * 4);
  a.proj = addr(stream, proj, span(T, 24, ld_proj, 4));
  a.base = addr(stream, base, 24 * 4);
  a.alpha = addr(stream, alpha, 3 * 4);
  a.norm_w = addr(stream, norm_w, size_t(D) * 2);
  a.h = addr_w(stream, h, size_t(T) * D * dtype_size(h_dtype));
  a.write_out = addr_w(stream, write_out, size_t(T) * kS * 4);
  a.eps = eps;
  a.scale = scale;
  a.ld_proj = ld_proj;
  a.iters = iters;
  a.D = D;
  a.h_bf16 = h_dtype == LX_BF16;
  return k.launch(stream, a, size1(NSUInteger(T)), size1(256));
}

int lx_m17_mhc_write(float* streams, const float* write, const float* update, float* save, const float* gate,
                     const float* src, int T, int D, void* stream) {
  static Kernel k("m17_mhc_write");
  if (T <= 0) return kOk;
  if (!streams || !write || !update || (gate && !src) || D <= 0) return kInvalidValue;
  const size_t sb = size_t(T) * kS * D * 4;
  M17MhcWriteArgs a{};
  a.streams = addr_w(stream, streams, sb);
  a.write = addr(stream, write, size_t(T) * kS * 4);
  a.update = addr(stream, update, size_t(T) * D * 4);
  a.save = addr_w(stream, save, save ? sb : 0);
  a.gate = addr(stream, gate, gate ? size_t(D) * 4 : 0);
  a.src = addr(stream, src, gate ? sb : 0);
  a.T = T;
  a.D = D;
  return k.launch(stream, a, size2(ceil_div(D, 256), NSUInteger(T)), size2(256, 1));
}

// The fused decode connection (kernels/metis17.metal, m17_connect_part and m17_connect_mix): the column groups' sums go
// through a per-stream scratch buffer [T, G, 36].
int lx_m17_connect(float* streams, const lx_m17_connect_args* args, int T, int D, void* stream) {
  static Kernel part_k("m17_connect_part"), mix_k("m17_connect_mix");
  if (D <= 0 || D > kMhcMaxD) return kNotSupported;
  if (T <= 0) return kOk;
  if (!args) return kInvalidValue;
  const lx_m17_connect_args& c = *args;
  if (!streams || !c.controller || !c.base || !c.alpha || !c.norm_w || !c.h || !c.write_out || (c.write && !c.update) ||
      (c.gate && !c.src))
    return kInvalidValue;
  // Columns per threadgroup: 32 in the sums (four simdgroups, six controller rows each), kConnMixCols in the mix.
  const int G = int(ceil_div(D, 32));
  const int W2 = std::min(kConnMixCols, (D + 31) / 32 * 32);
  const size_t part_bytes = size_t(T) * G * kConnPart * 4;
  void* part = m17_scratch(stream, kScratchConnect, part_bytes);
  if (!part) return kOutOfMemory;
  const size_t sb = size_t(T) * kS * D * 4;
  M17ConnectArgs a{};
  a.streams = addr_w(stream, streams, sb);
  a.write = addr(stream, c.write, c.write ? size_t(T) * kS * 4 : 0);
  a.update = addr(stream, c.update, c.write ? size_t(T) * D * 4 : 0);
  a.update2 = addr(stream, c.update2, c.write && c.update2 ? size_t(T) * D * 4 : 0);
  a.save = addr_w(stream, c.save, c.write && c.save ? sb : 0);
  a.mean = addr_w(stream, c.mean, c.write && c.mean ? size_t(T) * D * 4 : 0);
  a.gate = addr(stream, c.gate, c.write && c.gate ? size_t(D) * 4 : 0);
  a.src = addr(stream, c.src, c.write && c.gate ? sb : 0);
  a.controller = addr(stream, c.controller, size_t(24) * kS * D * 2);
  a.base = addr(stream, c.base, 24 * 4);
  a.alpha = addr(stream, c.alpha, 3 * 4);
  a.norm_w = addr(stream, c.norm_w, size_t(D) * 2);
  a.h = addr_w(stream, c.h, size_t(T) * D * 2);
  a.write_out = addr_w(stream, c.write_out, size_t(T) * kS * 4);
  a.part = addr_w(stream, part, part_bytes);
  a.eps = c.eps;
  a.scale = c.scale;
  a.iters = c.iters;
  a.D = D;
  a.G = G;
  a.W2 = W2;
  if (int e = part_k.launch(stream, a, size2(NSUInteger(G), NSUInteger(T)), size1(128))) return e;
  stream_of(stream)->again();
  return mix_k.launch(stream, a, size2(ceil_div(D, W2), NSUInteger(T)), size1(NSUInteger(W2)));
}

int lx_m17_final(const float* streams, const float* gate, const float* exit, float* out, int T, int D, void* stream) {
  static Kernel k("m17_final");
  if (T <= 0) return kOk;
  if (!streams || !out || (gate && !exit) || D <= 0) return kInvalidValue;
  M17FinalArgs a{};
  a.streams = addr(stream, streams, size_t(T) * kS * D * 4);
  a.gate = addr(stream, gate, gate ? size_t(D) * 4 : 0);
  a.exit = addr(stream, exit, gate ? size_t(T) * D * 4 : 0);
  a.out = addr_w(stream, out, size_t(T) * D * 4);
  a.T = T;
  a.D = D;
  return k.launch(stream, a, size2(ceil_div(D, 256), NSUInteger(T)), size2(256, 1));
}

int lx_m17_mamba3(const float* zx, int ld_zx, const float* ctrl, int ld_ctrl, const lx_m17_mamba* params, float* angle,
                  float* ssm, float* k, float* v, const lx_m17_step* step, int n_seq, void* out, lx_dtype out_dtype,
                  int H, float eps, void* stream) {
  static Kernel kern("m17_mamba3");
  if (n_seq <= 0) return kOk;
  if (!zx || !ctrl || !params || !angle || !ssm || !k || !v || !step || !out || H <= 0 ||
      ld_ctrl < 2 * kN + 3 * H + kR || ld_zx < 2 * H * kP || !valid_dtype(out_dtype))
    return kInvalidValue;
  M17MambaArgs a{};
  // The token rows are not counted on the ABI: their extents run to the end of their buffers.
  a.zx = addr(stream, zx, kUnknownExtent);
  a.ctrl = addr(stream, ctrl, kUnknownExtent);
  a.dt_bias = addr(stream, params->dt_bias, size_t(H) * 4);
  a.B_norm = addr(stream, params->B_norm, size_t(kN) * 2);
  a.C_norm = addr(stream, params->C_norm, size_t(kN) * 2);
  a.B_bias = addr(stream, params->B_bias, size_t(H) * kN * 4);
  a.C_bias = addr(stream, params->C_bias, size_t(H) * kN * 4);
  a.D = addr(stream, params->D, size_t(H) * 4);
  a.gate_w = addr(stream, params->gate_w, size_t(H) * kP * 2);
  a.angle = addr_w(stream, angle, kUnknownExtent);
  a.ssm = addr_w(stream, ssm, kUnknownExtent);
  a.kst = addr_w(stream, k, kUnknownExtent);
  a.vst = addr_w(stream, v, kUnknownExtent);
  a.cu = addr(stream, step->cu, size_t(n_seq + 1) * 4);
  a.slots = addr(stream, step->slots, size_t(n_seq) * 4);
  a.has_state = addr(stream, step->has_state, size_t(n_seq) * 4);
  a.out = addr_w(stream, out, kUnknownExtent);
  a.ld_zx = ld_zx;
  a.ld_ctrl = ld_ctrl;
  a.H = H;
  a.out_bf16 = out_dtype == LX_BF16;
  a.eps = eps;
  return kern.launch(stream, a, size2(NSUInteger(H), NSUInteger(n_seq)), size1(256));
}

int lx_m17_attn_prep(const float* proj, int ld, const void* q_norm, const void* kv_norm, float eps, void* q_lat,
                     void* key, int T, void* stream) {
  static Kernel k("m17_attn_prep");
  if (T <= 0) return kOk;
  if (!proj || ld < 768 || !q_norm || !kv_norm || !q_lat || !key) return kInvalidValue;
  M17PrepArgs a{};
  a.proj = addr(stream, proj, span(T, 768, ld, 4));
  a.q_norm = addr(stream, q_norm, 512 * 2);
  a.kv_norm = addr(stream, kv_norm, kDh * 2);
  a.q_lat = addr_w(stream, q_lat, size_t(T) * 512 * 2);
  a.key = addr_w(stream, key, size_t(T) * kDh * 2);
  a.ld = ld;
  a.eps = eps;
  return k.launch(stream, a, size1(NSUInteger(T)), size1(256));
}

int lx_m17_attn_pool(const float* proj, int ld, const lx_m17_cache* cache, const lx_m17_step* step, int n_seq,
                     int max_blocks, float eps, void* stream) {
  static Kernel k("m17_attn_pool");
  if (n_seq <= 0 || max_blocks <= 0) return kOk;
  if (!proj || !cache || !step || (cache->ratio != 128 && cache->ratio != 4)) return kInvalidValue;
  M17PoolArgs a{};
  a.proj = addr(stream, proj, kUnknownExtent);
  a.cache = cache_shape(cache);
  a.cache.raw = addr(stream, cache->raw, kUnknownExtent);
  a.cache.blocks = addr_w(stream, cache->blocks, kUnknownExtent);
  a.cache.index = addr_w(stream, cache->index, cache->index ? kUnknownExtent : 0);
  const bool csa = cache->ratio == 4;
  a.cache.pos_bias = addr(stream, cache->pos_bias, csa ? size_t(2) * 4 * kDh * 2 : size_t(kWindow) * kDh * 2);
  a.cache.kv_norm = addr(stream, cache->kv_norm, size_t(kDh) * 2);
  if (cache->index) {
    a.cache.idx_bias = addr(stream, cache->idx_bias, size_t(2) * 4 * 64 * 2);
    a.cache.idx_norm = addr(stream, cache->idx_norm, size_t(64) * 2);
  }
  a.step = step_args(stream, step, -1, n_seq, false, true, false);
  a.ld = ld;
  a.eps = eps;
  return k.launch(stream, a, size2(NSUInteger(n_seq), NSUInteger(max_blocks)), size1(256));
}

int lx_m17_attention(const float* qfull, const void* q_head_norm, float eps, const void* key, const lx_m17_cache* cache,
                     const float* sink, const float* rope, int horizon, const int32_t* selected, int top_k,
                     const lx_m17_step* step, float* out, int T, void* stream) {
  static Kernel k("m17_attention"), ranked_k("m17_attention_ranked"), split_k("m17_attention_split"),
      merge_k("m17_attention_merge");
  if (T <= 0) return kOk;
  if (!qfull || !q_head_norm || !key || !cache || !sink || !rope || !step || !out) return kInvalidValue;
  // A step of few tokens (decode) leaves most of the GPU idle a threadgroup per token: there each token's keys are
  // dealt to up to kAttnSplit threadgroups and merged after (kernels/metis17.metal). On a 10-core M5 that takes 3.1 to
  // 3.3x less GPU time at one token, 1.1x at five, ties at six and loses past it, so a step takes it while it has a
  // token for every two cores or fewer; a larger step runs a threadgroup per token, as one softmax over the token's
  // keys. Batch-invariant runs (LX_BATCH_INVARIANT=1, as cuda/common.cuh reads it) run a larger step's tokens ranked,
  // with the split form's bits, so a token's bits never depend on its step. LX_M17_ATTN_SPLIT=0 keeps a threadgroup
  // per token.
  static const int cores = [] {
    lx_device_props p{};
    return lx_rt_device_props(0, &p) == 0 && p.sms > 0 ? p.sms : 10;
  }();
  const char* inv = std::getenv("LX_BATCH_INVARIANT");
  const bool invariant = inv && inv[0] && inv[0] != '0';
  const char* env = std::getenv("LX_M17_ATTN_SPLIT");
  const bool split = 2 * T <= cores && !(env && env[0] == '0');
  const size_t acc_bytes = size_t(T) * kAttnSplit * kHeads * kDh * 4;
  const size_t ml_bytes = size_t(T) * kAttnSplit * kHeads * 2 * 4;
  char* part = nullptr;
  if (split) {
    part = static_cast<char*>(m17_scratch(stream, kScratchAttention, acc_bytes + ml_bytes));
    if (!part) return kOutOfMemory;
  }
  M17AttnArgs a{};
  a.qfull = addr(stream, qfull, size_t(T) * kHeads * kDh * 4);
  a.q_head_norm = addr(stream, q_head_norm, size_t(kDh) * 2);
  a.key = addr(stream, key, size_t(T) * kDh * 2);
  a.sink = addr(stream, sink, size_t(kHeads) * 4);
  a.rope = addr(stream, rope, 64 * 4);
  // A non-null selected is taken even at top_k 0: the kernel's test for it is the presence of the array.
  a.selected = addr(stream, selected, size_t(T) * size_t(std::max(top_k, 0)) * 4);
  a.out = addr_w(stream, out, size_t(T) * kHeads * kDh * 4);
  a.cache = cache_shape(cache);
  a.cache.window = addr(stream, cache->window, kUnknownExtent);
  a.cache.blocks = addr(stream, cache->blocks, kUnknownExtent);
  a.step = step_args(stream, step, T, -1, true, true, false);
  a.horizon = horizon;
  a.top_k = top_k;
  a.eps = eps;
  if (!split) return (invariant ? ranked_k : k).launch(stream, a, size1(NSUInteger(T)), size1(512));
  a.part_acc = addr_w(stream, part, acc_bytes);
  a.part_ml = addr_w(stream, part + acc_bytes, ml_bytes);
  if (int e = split_k.launch(stream, a, size2(NSUInteger(kAttnSplit), NSUInteger(T)), size1(512))) return e;
  stream_of(stream)->again();
  return merge_k.launch(stream, a, size2(NSUInteger(kHeads), NSUInteger(T)), size1(NSUInteger(kDh)));
}

int lx_m17_attn_store(const float* proj, int ld, const void* key, const lx_m17_cache* cache, const lx_m17_step* step,
                      int T, void* stream) {
  static Kernel k("m17_attn_store");
  if (T <= 0) return kOk;
  if (!proj || !key || !cache || !step) return kInvalidValue;
  M17StoreArgs a{};
  a.proj = addr(stream, proj, span(T, cache->entry ? kIdxQ + kEntry : 768 + cache->raw_width, ld, 4));
  a.key = addr(stream, key, size_t(T) * kDh * 2);
  a.cache = cache_shape(cache);
  a.cache.window = addr_w(stream, cache->window, kUnknownExtent);
  a.cache.raw = addr_w(stream, cache->raw, kUnknownExtent);
  a.cache.entry = addr_w(stream, cache->entry, cache->entry ? kUnknownExtent : 0);
  a.step = step_args(stream, step, T, -1, true, true, false);
  a.ld = ld;
  return k.launch(stream, a, size1(NSUInteger(T)), size1(256));
}

int lx_m17_index_select(const float* proj, int ld, const lx_m17_cache* cache, const float* rope, int top_k,
                        const lx_m17_step* step, int n_seq, int32_t* selected, float* scores, int T, void* stream) {
  static Kernel score_k("m17_index_score");
  static Kernel pick_k("m17_index_pick");
  if (T <= 0 || n_seq <= 0) return kOk;
  if (!proj || ld < kIdxQ + kEntry || !cache || cache->ratio != 4 || !cache->index || !cache->entry || !rope || !step ||
      !selected || !scores || top_k < 1 || top_k > kMaxTopK)
    return kInvalidValue;
  // Groups of a step: T / 16 + 2 per sequence bounds them. A group's blocks are scored by `ys` threadgroups, enough
  // together to fill the GPU when the step has few groups (decode); the scores do not depend on it.
  const int rows = T / kStride + 2 * n_seq;
  const size_t score_bytes = size_t(rows) * size_t(cache->cap) * 4;
  const int chunks = (cache->cap + kScoreThreads - 1) / kScoreThreads;
  const int ys = std::max(1, std::min(chunks, (64 + rows - 1) / rows));
  M17IndexArgs a{};
  a.proj = addr(stream, proj, kUnknownExtent);
  a.rope = addr(stream, rope, 64 * 4);
  a.scores = addr_w(stream, scores, score_bytes);
  a.cache = cache_shape(cache);
  a.cache.index = addr(stream, cache->index, kUnknownExtent);
  a.cache.entry = addr(stream, cache->entry, kUnknownExtent);
  a.step = step_args(stream, step, -1, n_seq, false, true, false);
  a.ld = ld;
  a.top_k = top_k;
  a.n_seq = n_seq;
  if (const int err = score_k.launch(stream, a, size2(NSUInteger(rows), NSUInteger(ys)), size1(kScoreThreads))) return err;
  // An address names a range for the next dispatch only, so the pick takes its own.
  M17IndexArgs b{};
  b.scores = addr(stream, scores, score_bytes);
  b.selected = addr_w(stream, selected, size_t(T) * size_t(top_k) * 4);
  b.cache = cache_shape(cache);
  b.step = step_args(stream, step, -1, n_seq, false, true, false);
  b.top_k = top_k;
  b.n_seq = n_seq;
  return pick_k.launch(stream, b, size1(NSUInteger(rows)), size1(kPickThreads));
}

int lx_m17_route(const float* logits, int ld, const float* bias, int32_t* ids, float* weights, int T, int E, int slots,
                 int top_k, int width, float null_bias, void* stream) {
  static Kernel k("m17_route");
  if (T <= 0) return kOk;
  if (!logits || !bias || !ids || !weights || E <= 0 || E > kMaxExperts || slots < top_k || width < slots ||
      width > kMaxSlots || top_k < 1 || ld < E + (slots > top_k ? 1 : 0))
    return kInvalidValue;
  const bool has_null = slots > top_k;
  M17RouteArgs a{};
  a.logits = addr(stream, logits, span(T, E + (has_null ? 1 : 0), ld, 4));
  a.bias = addr(stream, bias, size_t(E) * 4);
  a.ids = addr_w(stream, ids, size_t(T) * width * 4);
  a.weights = addr_w(stream, weights, size_t(T) * width * 4);
  a.ld = ld;
  a.T = T;
  a.E = E;
  a.slots = slots;
  a.top_k = top_k;
  a.width = width;
  a.null_bias = null_bias;
  return k.launch(stream, a, size1(ceil_div(T, 8)), size1(256));
}

int lx_m17_engram(void* h, lx_dtype h_dtype, const float* kv, int ld_kv, const void* qw, const void* kw, float eps, int T,
                  int D, void* stream) {
  static Kernel k("m17_engram");
  if (T <= 0) return kOk;
  if (!h || !kv || !qw || !kw || D <= 0 || ld_kv < 2 * D || !valid_dtype(h_dtype)) return kInvalidValue;
  M17EngramArgs a{};
  a.h = addr_w(stream, h, size_t(T) * D * dtype_size(h_dtype));
  a.kv = addr(stream, kv, span(T, 2 * D, ld_kv, 4));
  a.qw = addr(stream, qw, size_t(D) * 2);
  a.kw = addr(stream, kw, size_t(D) * 2);
  a.ld_kv = ld_kv;
  a.T = T;
  a.D = D;
  a.h_bf16 = h_dtype == LX_BF16;
  a.eps = eps;
  return k.launch(stream, a, size1(NSUInteger(T)), size1(256));
}

}  // extern "C"
