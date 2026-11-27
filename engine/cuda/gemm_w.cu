// Tensor-core GEMM on any weight format and math (kernels.h, lx_gemm_w):
//   y[M, N] = alpha * (x[M, K] @ W[N, K]^T + bias[N]) + beta * y
//
// The activations are brought to the math's operand type first (lx_quantize_act into the workspace for
// INT8 / FP8 / FP4, a bf16 copy for an f32 x under BF16 math), then one gemm_tc.cuh kernel runs with
// the weight read as stored. Plain BF16 weights under BF16 math go to cuBLASLt (lx_gemm_bf16), which
// already runs at the bf16 tensor-core peak; every other pair is a kernel here:
//
//   math \ weight   BF16        INT8         FP8           NVFP4
//   BF16            cuBLASLt    W8A16        W8A16         W4A16          sm_80+
//   INT8            -           IMMA         -             -              sm_80+
//   FP8             -           -            FP8 MMA       W4A8           sm_89+ (W4A8: sm_120)
//   FP4             -           -            -             block-scaled   sm_120
//
// Kernel families by architecture (lx_arch, so an override runs an older family on a newer card):
//   sm_80  bf16 and int8 mma.sync, cp.async, ldmatrix; weight expansion through f32 and prmt
//   sm_89  adds the e4m3 mma.sync (FP8 math at the legacy rate)
//   sm_90  as sm_89, plus split-K over thread block clusters for small problems (wgmma is not used: it
//          cannot be tested here; dense BF16 stays on cuBLASLt)
//   sm_120 FP8 through the block-scaled kind (twice the legacy rate), FP4 and W4A8, and the
//          single-instruction e4m3 -> bf16 conversion for W8A16 on FP8 weights
// Each family has tile variants registered with the tuner as "gemm_w.<kind>.sm<arch>"; lx_tune_get picks
// one per shape, and a measured default (default_tile, then split_for on sm_90+) stands in when the
// table has no entry.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "cuda/gemm_w.cuh"
#include "cuda/tunable.h"

namespace {

using namespace lx::tc;
using lx::gemmw::act_layout;
using lx::gemmw::act_math;
using lx::gemmw::ActLayout;
using lx::gemmw::DenseEpi;
using lx::gemmw::DenseProb;
using lx::gemmw::Family;
using lx::gemmw::k_ok;
using lx::gemmw::kind_for;
using lx::gemmw::Variant;
using lx::gemmw::weight_bits;

// TunableRegistration takes an initializer list: expand the family's names into one.
template <size_t... I>
void register_names(const char* kernel, const char* const* m, std::index_sequence<I...>) {
  lx::TunableRegistration(kernel, {m[I]...});
}
template <int N = 1>
void register_n(const char* kernel, const char* const* m, int n) {
  if (n == N) register_names(kernel, m, std::make_index_sequence<N>{});
  else if constexpr (N < 16) register_n<N + 1>(kernel, m, n);
}

template <int kKind, int kArch>
struct Registered {
  Registered() {
    int n = 0;
    const Variant* v = Family<kKind, kArch>::variants(n);
    const char* names[16] = {};
    for (int i = 0; i < n && i < 16; ++i) names[i] = v[i].name;
    register_n(Family<kKind, kArch>::name(), names, n);
  }
};
const Registered<kBF16, 80> reg_bf16;
const Registered<kI8, 80> reg_i8;
const Registered<kF8, 89> reg_f8_89;
const Registered<kF8, 120> reg_f8_120;
const Registered<kF4, 120> reg_f4;
const Registered<kW8I8, 80> reg_w8i8;
const Registered<kW8F8, 80> reg_w8f8_80;
const Registered<kW8F8, 120> reg_w8f8_120;
const Registered<kW4A16, 80> reg_w4a16;
const Registered<kW4A8, 120> reg_w4a8;

// The row count every shape's variant and split are chosen at: the prefill chunk (speculative.h prefill_chunk).
// Every row count of a shape then runs that one variant, so a row's reduction depends on (N, K) and not on the step.
constexpr int kPinRows = 512;

// The default tile when the tuner has no entry: the variant measured fastest on an RTX 5070 Ti at the
// nearest of Praxis's shapes (N = 256 to 10304, M = 64 to 8192; bench/tune_gemm_w.py). The W8A16 and
// W4A16 kernels are bound by expanding the weight to bf16, so the narrow tile, which expands each weight
// once per 32 rows on a single warp row, wins at every shape. The others want CTAs enough to fill the GPU
// at small M, and the largest tiles once there are plenty.
int sm_count() {
  static const int sms = [] {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n > 0 ? n : 1;
  }();
  return sms;
}

const char* default_tile(int kind, int M, int N) {
  if (kind == kW8I8 || kind == kW8F8 || kind == kW4A16) return "32x128_w1x4_s4_k128";
  if (kind == kW4A8) {
    // One CTA of each W4A8 tile fits an SM, and once the GPU is full they run at about 74, 81 and 86
    // TFLOPS: the pick is the fewest waves of tiles, weighted by that rate, which matches the measured
    // best at every Praxis shape from M = 64 to 8192.
    const int sms = sm_count();
    struct Option {
      const char* name;
      int bm;
      float rate;
    };
    const Option options[] = {{"32x128_w1x4_s4_k128", 32, 74.0f},
                              {"64x128_w2x4_s4_k128", 64, 81.0f},
                              {"128x128_w2x4_s3_k128", 128, 86.0f}};
    const char* best = options[0].name;
    float best_cost = 0.0f;
    for (const Option& o : options) {
      const int tiles = (M + o.bm - 1) / o.bm * ((N + 127) / 128);
      const float cost = static_cast<float>((tiles + sms - 1) / sms) * o.bm / o.rate;
      if (best_cost == 0.0f || cost < best_cost) best = o.name, best_cost = cost;
    }
    return best;
  }
  const bool f4 = kind == kF4;
  if (M <= 128) {
    if (N >= 4096 || (M > 64 && N >= 3072)) return f4 ? "64x128_w2x4_s3_k64" : "64x128_w2x4_s4_k64";
    return f4 ? "32x128_w1x4_s4_k64" : "32x128_w1x4_s4_k128";
  }
  if (M <= 512) {
    if (N >= 4096) return f4 ? "64x128_w2x4_s3_k64" : "128x128_w2x2_s3_k64";
    if (N >= 2048) return f4 ? "64x128_w2x4_s3_k64" : "64x128_w2x4_s4_k64";
    return f4 ? "32x128_w1x4_s4_k64" : "32x128_w1x4_s4_k128";
  }
  if (M <= 2048) {
    if (N >= 4096) return f4 ? "128x256_w2x4_s3_k64" : "128x128_w2x2_s3_k64";
    if (N >= 2048) return f4 ? "256x128_w4x2_s3_k64" : "256x128_w4x2_s4_k64";
    if (N >= 768) return f4 ? "128x128_w2x4_s3_k64" : "128x128_w2x4_s3_k64";
    return f4 ? "32x128_w1x4_s4_k64" : "32x128_w1x4_s4_k128";
  }
  return f4 ? "256x128_w4x2_s3_k64" : "128x128_w2x2_s3_k64";
}

// Small problems on sm_90+: the 32x128 tile split along K over a cluster of 2 or 4 CTAs when its tiles
// alone would leave SMs idle (measured, bench/tune_gemm_w.py: at most one CTA per SM after the split).
// The kernels that expand weights in the mainloop (W8A16, W4A16, W4A8) are bound by that arithmetic and
// gain from any more CTAs (up to 2.7x at M = 16), even with a couple of K tiles each. The homogeneous
// kinds are reading weights at small M and gain up to ~25%, but only while each CTA's K loop stays long
// against the cluster's sum: 4-way from 8 K tiles each with a handful of tiles (16 each up to 17 tiles),
// 2-way from 8 each up to 24 tiles and 16 each up to 35; past that a split costs up to 11% (measured on
// the RTX 5070 Ti, int8, fp8 and fp4, M 16 to 96, N 1024 to 4096, K 1024 to 8192). A split is a rank-ordered
// sum over the cluster (gemm_tc.cuh); batch-invariant, run_family chooses it once per shape, so it keeps invariance.
//
// The products of a step of at most 512 rows (a decode step, or a prompt's step on Metis-1.7) on NVFP4 and FP8 weights
// with bf16 rows (W4A16, W8F8) have their own rule, measured with the weights cold as a step reads them (each call on
// its own copy, three times L2 in all; the rule above was read off weights L2 held). On the RTX 5070 Ti (70 SMs), M 12
// to 64, N 256 to 131072 and K 256 to 5120 (every Metis-1.7 and Logos product in these formats among them), a split
// pays once each CTA keeps a long enough K loop. Up to one tile per SM, a 2-way split ran 8 to 63% slower with 2 K
// tiles (of 128) and anywhere from 23% faster to 25% slower with 4, took up to 35% off with 6 (one shape 1% slower)
// and 4 to 62% from 8 on; at 17 tiles or fewer, 4 ways beat 2 by 2 to 30% from 10 K tiles. Past one tile per SM it
// ran from 27% faster to 40% slower by shape at 72 to 202 tiles, but an LM head's shape, N in the tens of thousands,
// is its own case: in one row tile (M up to 32) the 2-way split took 7 to 30% off from 256 tiles to 1024 (N 32768 to
// 131072, K 1536 and 2560), and in two it ran from 1% faster to 9% slower. At 128 to 512 rows, on the Metis-1.7 shapes
// that take the 32x128 tile there (N 512 to 2560, K 1280 to 2048), the limit of one tile per SM held: a 2-way split
// took 28 to 38% off at 48 and 64 tiles, where the rule before took none past 35, and past it ran from 12% faster to
// 24% slower. Batch-invariant runs, pinned at kPinRows, keep the rule above, so their bits do not move.
// LX_GEMM_W_SPLIT2_TILES=N runs the rule above for these too, with its 2-way limit at N tiles (35: the rule before).
int forced_split2_tiles() {
  static const int forced = [] {
    const char* e = std::getenv("LX_GEMM_W_SPLIT2_TILES");
    return e && *e ? std::atoi(e) : -1;
  }();
  return forced;
}

int split_for(int kind, int rows, int tiles, int k_tiles, int arch) {
  if (arch < 90) return 1;
  const bool mixed = kind == kW8I8 || kind == kW8F8 || kind == kW4A16 || kind == kW4A8;
  const int forced = forced_split2_tiles();
  if (mixed && forced < 0 && rows <= kPinRows && (kind == kW4A16 || kind == kW8F8) && !lx::batch_invariant()) {
    if (tiles <= 17 && k_tiles >= 10) return 4;
    if (tiles <= sm_count() && k_tiles >= 6) return 2;
    if (rows <= 32 && tiles >= 3 * sm_count() && k_tiles >= 12) return 2;
    return 1;
  }
  if (mixed) {
    if (tiles <= 17 && k_tiles >= 8) return 4;
    if (tiles <= (forced >= 0 ? forced : 35) && k_tiles >= 4) return 2;
    return 1;
  }
  if (k_tiles >= 64 ? tiles <= 17 : (tiles <= 8 && k_tiles >= 32)) return 4;
  if (k_tiles >= 32 ? tiles <= 35 : (tiles <= 24 && k_tiles >= 16)) return 2;
  return 1;
}

// The variant and its split: the tuner's or the default's at the step's rows. Batch-invariant, at kPinRows for every row
// count, as cuBLASLt's algorithm is pinned (gemm.cu, pinned_algo), so the variant reduces K in the same order at any M.
template <int kKind, int kArch>
int run_family(const DenseProb::Params& pp, const DenseEpi::Params& ep, cudaStream_t s) {
  int n = 0;
  const Variant* v = Family<kKind, kArch>::variants(n);
  const int arch = lx_arch();
  const int rows = lx::batch_invariant() ? kPinRows : pp.M;
  int pick = lx_tune_get(Family<kKind, kArch>::name(), rows, pp.N, pp.K);
  if (pick < 0 || pick >= n || v[pick].min_arch > arch) {
    const char* want = default_tile(kKind, rows, pp.N);
    pick = 0;
    for (int i = 0; i < n; ++i)
      if (!std::strcmp(v[i].name, want)) pick = i;
    const int k_tile = lx::tc::Config<kKind, kArch, 32, 128, 1, 4, 4, (kKind == kF4 ? 64 : 128)>::kKTile;
    const int tiles = ((rows + 31) / 32) * ((pp.N + 127) / 128);
    const int split = v[pick].bm == 32 ? split_for(kKind, rows, tiles, (pp.K + k_tile - 1) / k_tile, arch) : 1;
    for (int i = 0; split > 1 && i < n; ++i)
      if (v[i].split == split && v[i].bm == 32) pick = i;
  }
  return v[pick].fn(pp, ep, s);
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

}  // namespace

extern "C" int64_t lx_gemm_workspace_bytes(int M, int K, lx_math math) {
  if (M <= 0 || K <= 0) return 0;
  return act_layout(M, K, math).total;
}

extern "C" int lx_gemm_w(const void* x, lx_dtype x_dtype, int ld_x, const lx_weight* w, lx_math math, const void* bias,
                         lx_dtype bias_dtype, void* y, lx_dtype y_dtype, int ld_y, int M, int N, int K, float alpha,
                         float beta, void* workspace, void* stream) {
  if (M < 0 || N < 0 || K <= 0 || ld_x < K || ld_y < N || !w) return static_cast<int>(cudaErrorInvalidValue);
  if (M == 0 || N == 0) return 0;
  if (!x || !y || !w->data) return static_cast<int>(cudaErrorInvalidValue);
  if ((x_dtype != LX_F32 && x_dtype != LX_BF16) || (y_dtype != LX_F32 && y_dtype != LX_BF16) ||
      (bias && bias_dtype != LX_F32 && bias_dtype != LX_BF16))
    return static_cast<int>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  const int arch = lx_arch();
  const bool sm120 = arch >= 120 && arch < 130;
  if (math < LX_MATH_BF16 || math > LX_MATH_FP4) return static_cast<int>(cudaErrorInvalidValue);
  const int kind = kind_for(math, w->type, arch);
  if (kind < 0) return static_cast<int>(cudaErrorNotSupported);
  if (w->type != LX_W_BF16 && !w->scale) return static_cast<int>(cudaErrorInvalidValue);

  // Plain BF16: cuBLASLt, at the bf16 peak, when its bias rules fit (bf16 bias); x converted if f32.
  const ActLayout lay = act_layout(M, K, math);
  uint8_t* ws = static_cast<uint8_t*>(workspace);
  if (kind == kBF16 && (!bias || bias_dtype == LX_BF16)) {
    if (x_dtype == LX_F32) {
      if (!ws) return static_cast<int>(cudaErrorInvalidValue);
      const int ld = static_cast<int>(lay.ld_q / 2);
      if (int e = lx_copy2d(x, LX_F32, ld_x, ws, LX_BF16, ld, M, K, stream)) return e;
      return lx_gemm_bf16(ws, ld, w->data, bias, y, y_dtype, ld_y, M, N, K, alpha, beta, stream);
    }
    return lx_gemm_bf16(x, ld_x, w->data, bias, y, y_dtype, ld_y, M, N, K, alpha, beta, stream);
  }

  // The tensor-core kernels read 16-byte chunks of rows: see k_ok.
  const int wbits = weight_bits(w->type);
  if (!k_ok(kind, w->type, K) || !aligned16(w->data)) return static_cast<int>(cudaErrorNotSupported);

  DenseProb::Params pp{};
  pp.M = M;
  pp.N = N;
  pp.K = K;
  pp.b = static_cast<const uint8_t*>(w->data);
  pp.ldb = static_cast<int64_t>(K) * wbits / 8;
  pp.b_global = w->type == LX_W_NVFP4 ? w->global : 1.0f;
  if (w->type == LX_W_INT8 || w->type == LX_W_FP8) pp.b_scale = static_cast<const float*>(w->scale);
  if (w->type == LX_W_NVFP4) {
    pp.b_sf = static_cast<const uint8_t*>(w->scale);
    pp.ld_bsf = K / 16;
  }

  // Operand A: bf16 as given when aligned, else a bf16 copy; otherwise quantized per token.
  const bool a_bf16 = kind == kBF16 || kind == kW8I8 || kind == kW8F8 || kind == kW4A16;
  if (a_bf16) {
    if (x_dtype == LX_BF16 && aligned16(x) && (static_cast<int64_t>(ld_x) * 2) % 16 == 0) {
      pp.a = static_cast<const uint8_t*>(x);
      pp.lda = static_cast<int64_t>(ld_x) * 2;
    } else {
      if (!ws) return static_cast<int>(cudaErrorInvalidValue);
      if (int e = lx_copy2d(x, x_dtype, ld_x, ws, LX_BF16, static_cast<int>(lay.ld_q / 2), M, K, stream)) return e;
      pp.a = ws;
      pp.lda = lay.ld_q;
    }
  } else {
    if (!ws) return static_cast<int>(cudaErrorInvalidValue);
    const lx_math qmath = act_math(kind);
    const ActLayout ql = act_layout(M, K, qmath);
    if (int e = lx_quantize_act(x, x_dtype, ld_x, qmath, ws + ql.q_off, static_cast<int>(ql.ld_q),
                                reinterpret_cast<float*>(ws + ql.scale_off), ws + ql.bs_off, static_cast<int>(ql.ld_bs),
                                M, K, stream))
      return e;
    pp.a = ws + ql.q_off;
    pp.lda = ql.ld_q;
    pp.a_scale = reinterpret_cast<const float*>(ws + ql.scale_off);
    pp.a_sf = ws + ql.bs_off;
    pp.ld_asf = ql.ld_bs;
  }

  DenseEpi::Params ep{};
  ep.y = y;
  ep.ld_y = ld_y;
  ep.y_bf16 = y_dtype == LX_BF16;
  ep.pair_ok = ld_y % 2 == 0 && (reinterpret_cast<uintptr_t>(y) & (ep.y_bf16 ? 3 : 7)) == 0;
  ep.bias = bias;
  ep.bias_bf16 = bias_dtype == LX_BF16;
  ep.alpha = alpha;
  ep.beta = beta;

  switch (kind) {
    case kBF16: return run_family<kBF16, 80>(pp, ep, s);
    case kI8: return run_family<kI8, 80>(pp, ep, s);
    case kF8: return sm120 ? run_family<kF8, 120>(pp, ep, s) : run_family<kF8, 89>(pp, ep, s);
    case kF4: return run_family<kF4, 120>(pp, ep, s);
    case kW8I8: return run_family<kW8I8, 80>(pp, ep, s);
    case kW8F8: return sm120 ? run_family<kW8F8, 120>(pp, ep, s) : run_family<kW8F8, 80>(pp, ep, s);
    case kW4A16: return run_family<kW4A16, 80>(pp, ep, s);
    default: return run_family<kW4A8, 120>(pp, ep, s);
  }
}
