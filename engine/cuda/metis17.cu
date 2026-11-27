// Metis-1.7's own kernels (kernels.h, "Metis-1.7"): the dynamic hyper-connections, the Mamba-3 SISO scan, the
// compressed attention and its caches, the null-slot routing and the n-gram gate. The rest of a 1.7 step (every
// product, the experts, the norms of the stream ends, sampling) runs on the kernels 1.6 already has.
//
// Every kernel here works on one token, one (sequence, head) or one (sequence, block) at a time, with its sums in a
// fixed order, so a row's bits never depend on the other rows of the step: the batch invariance dromos spec-check
// asks of every decode kernel.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "cuda/common.cuh"
#include "cuda/kernels.h"

namespace {

using bf16 = __nv_bfloat16;

constexpr int kS = 4;  // residual streams

// Mamba-3 geometry (the only one Metis-1.7 has).
constexpr int kP = 64;   // head dim
constexpr int kN = 128;  // state dims
constexpr int kR = 32;   // rotary angles (pairs over the first 64 state dims)

// Attention geometry.
constexpr int kHeads = 16;
constexpr int kDh = 256;
constexpr int kRope = 64;    // the rotary tail [192, 256)
static_assert(kDh - kRope == 192, "the rotary tail starts at 192");
constexpr int kWindow = 128;
constexpr int kBase = 4096;  // YaRN's base context
constexpr float kPi = 3.14159265358979323846f;

__device__ __forceinline__ float ld_bf16(const void* p, int64_t i) {
  return __bfloat162float(static_cast<const bf16*>(p)[i]);
}

template <typename T>
__device__ __forceinline__ void st(void* p, int64_t i, float v) {
  static_cast<T*>(p)[i] = lx::from_f32<T>(v);
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// The IEEE reciprocal 1.0f / x and quotient x / y as ptxas expands them, the fast path alone: MUFU.RCP and its Newton
// step, then for the quotient its product and one correction. The compiled operation also branches to a slow path for
// operands at the ends of the exponent range, and that branch keeps one thread from overlapping several of them: a
// connection's twenty Sinkhorn sweeps, eight reciprocals each, ran one reciprocal at a time. Where the matching *_exact
// holds these are the operation's bits, so callers check it over a whole computation and redo that computation with
// the operation where it fails, which leaves every result as it was. Other targets take the operation itself.
__device__ __forceinline__ float rcp_fast(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return fmaf(r, -fmaf(x, r, -1.0f), r);
#else
  return 1.0f / x;
#endif
}
__device__ __forceinline__ float div_fast(float x, float y) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
  r = fmaf(r, fmaf(-y, r, 1.0f), r);
  const float q = fmaf(x, r, 0.0f);
  return fmaf(r, fmaf(-y, q, x), q);
#else
  return x / y;
#endif
}
// The reciprocal's fast path is taken for every x whose exponent field is not 0, 253, 254 or 255. For x >= 0 (or NaN)
// that is lo >= 0x00800000 and hi < 0x7e800000 over the bits of a set of them, a NaN or a negative value counting as
// high: the running bounds cost two integer operations a reciprocal.
struct RcpRange {
  unsigned lo = 0xffffffffu, hi = 0u;
  __device__ __forceinline__ void add(float x) {
    const unsigned b = __float_as_uint(x);
    lo = min(lo, b);
    hi = max(hi, b);
  }
  __device__ __forceinline__ bool exact() const { return lo >= 0x00800000u && hi < 0x7e800000u; }
};
// A stricter condition than the quotient's own check (FCHK): x is +0 or within 2^-64 to 2^64 in magnitude and y
// within 2^-32 to 2^32, so the quotient and every step of the fast path stay far inside the normal range.
__device__ __forceinline__ bool div_exact(float x, float y) {
  const unsigned bx = __float_as_uint(x), by = __float_as_uint(y);
  return (bx == 0u || ((bx >> 23) & 0xffu) - 63u <= 128u) && ((by >> 23) & 0xffu) - 95u <= 64u;
}

// ---- hyper-connections -------------------------------------------------------------------------------------------

constexpr int kMhcThreads = 256;
constexpr int kMhcCols = 8;  // columns per thread: D <= 2048

// One block per token. Every thread holds its columns of the four streams in registers; warp 0 computes the token's
// coefficients (16 lanes run the Sinkhorn sweeps on the 4 x 4 matrix, one entry each).
template <typename HT>
__global__ void __launch_bounds__(kMhcThreads) mhc_read_kernel(float* __restrict__ streams, const float* __restrict__ proj,
                                                               int ld_proj, const float* __restrict__ base,
                                                               const float* __restrict__ alpha, int iters,
                                                               const bf16* __restrict__ norm_w, float eps, void* h,
                                                               float* __restrict__ write_out, float scale, int D) {
  lx::pdl_trigger();
  lx::pdl_wait();
  __shared__ float red[32];
  __shared__ float coef[24];
  const int t = blockIdx.x, tid = threadIdx.x;
  float* row = streams + static_cast<int64_t>(t) * kS * D;
  float v[kS][kMhcCols];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < kMhcCols; ++k) {
    const int c = tid + k * kMhcThreads;
#pragma unroll
    for (int s = 0; s < kS; ++s) {
      v[s][k] = c < D ? row[s * D + c] : 0.0f;
      ss = fmaf(v[s][k], v[s][k], ss);
    }
  }
  ss = lx::block_sum(ss, red);
  if (tid < 32) {
    const int lane = tid;
    const float r = rsqrtf(ss / static_cast<float>(kS * D) + 1e-6f);
    float raw = 0.0f;
    if (lane < 24) {
      const float a = alpha[lane < 16 ? 0 : (lane < 20 ? 1 : 2)];
      raw = base[lane] + a * (r * proj[static_cast<int64_t>(t) * ld_proj + lane]);
    }
    // Sinkhorn in the log domain on lanes 0..15 (lane = 4 * row + col): rows are groups of 4 adjacent lanes (xor 1,
    // 2), columns the lanes 4 apart (xor 4, 8). Lanes 16..31 carry zeros through the same shuffles.
    float lm = lane < 16 ? raw + ((lane >> 2) == (lane & 3) ? 2.0f : 0.0f) : 0.0f;
    for (int it = 0; it < iters; ++it) {
      float mx = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      float e = expf(lm - mx);
      e += __shfl_xor_sync(0xffffffffu, e, 1);
      e += __shfl_xor_sync(0xffffffffu, e, 2);
      lm -= mx + logf(e);
      mx = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      e = expf(lm - mx);
      e += __shfl_xor_sync(0xffffffffu, e, 4);
      e += __shfl_xor_sync(0xffffffffu, e, 8);
      lm -= mx + logf(e);
    }
    // read (lanes 16..19) and write (20..23) softmaxes: groups of 4 adjacent lanes again
    const float g = (lane >= 16 && lane < 24) ? raw : 0.0f;
    float gm = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 1));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    float ge = expf(g - gm);
    float gs = ge + __shfl_xor_sync(0xffffffffu, ge, 1);
    gs += __shfl_xor_sync(0xffffffffu, gs, 2);
    if (lane < 16) coef[lane] = expf(lm);
    else if (lane < 24) coef[lane] = ge / gs;
    if (lane >= 20 && lane < 24) write_out[static_cast<int64_t>(t) * kS + (lane - 20)] = scale * (ge / gs);
  }
  __syncthreads();
  float src[kMhcCols];
  float ss2 = 0.0f;
#pragma unroll
  for (int k = 0; k < kMhcCols; ++k) {
    const int c = tid + k * kMhcThreads;
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < kS; ++i) a = fmaf(coef[16 + i], v[i][k], a);
    src[k] = a;
    ss2 = fmaf(a, a, ss2);
    if (c < D) {
#pragma unroll
      for (int o = 0; o < kS; ++o) {
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < kS; ++i) m = fmaf(coef[o * kS + i], v[i][k], m);
        row[o * D + c] = m;
      }
    }
  }
  ss2 = lx::block_sum(ss2, red);
  const float rinv = rsqrtf(ss2 / static_cast<float>(D) + eps);
#pragma unroll
  for (int k = 0; k < kMhcCols; ++k) {
    const int c = tid + k * kMhcThreads;
    if (c < D) st<HT>(h, static_cast<int64_t>(t) * D + c, src[k] * rinv * __bfloat162float(norm_w[c]));
  }
}

__global__ void mhc_write_kernel(float* __restrict__ streams, const float* __restrict__ write,
                                 const float* __restrict__ update, float* __restrict__ save,
                                 const float* __restrict__ gate, const float* __restrict__ src, int D) {
  lx::pdl_trigger();
  lx::pdl_wait();
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  const float u = update[static_cast<int64_t>(t) * D + c];
  const float g = gate ? gate[c] : 0.0f;
#pragma unroll
  for (int s = 0; s < kS; ++s) {
    const int64_t i = (static_cast<int64_t>(t) * kS + s) * D + c;
    float x = fmaf(write[static_cast<int64_t>(t) * kS + s], u, streams[i]);
    if (save) save[i] = x;
    if (gate) x = fmaf(g, src[i], x);
    streams[i] = x;
  }
}

// The coefficients of one read from its controller row proj [24] and the sum of squares of the token's streams: the
// Sinkhorn mix M [16], then the read [4] and write [4] softmaxes, into coef [24]. connect_kernel forms the mix on one
// thread and both softmaxes beside it. The raw logits: the controller row scaled by the streams' RMS.
__device__ __forceinline__ float connect_scale(float ss, int D) {
  return rsqrtf(ss / static_cast<float>(kS * D) + 1e-6f);
}
__device__ __forceinline__ float connect_raw(int j, float proj, float r, const float* base, const float* alpha) {
  return base[j] + alpha[j < 16 ? 0 : (j < 20 ? 1 : 2)] * (r * proj);
}

// The mix from its raw logits [16], on one thread, so the balancing runs in the linear domain: M = diag(r) K diag(c)
// with K = exp(the logits less each row's max), r and c rescaling the rows and columns in turn. That is the log-domain
// sweeps of mhc_read_kernel (and the reference) to rounding, with a reciprocal where they take a logarithm and four
// exponentials. The reciprocals take the fast path (rcp_fast), the sweeps again with the division if any of them falls
// outside it. A scale that is not finite (a column wholly underflowed in K) falls back to the log domain.
__device__ __forceinline__ void connect_mix(const float* raw, int iters, float* coef) {
  float lm[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) lm[i] = raw[i] + ((i >> 2) == (i & 3) ? 2.0f : 0.0f);
  float K[16], rs[4] = {1.0f, 1.0f, 1.0f, 1.0f}, cs[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    const float mx = fmaxf(fmaxf(lm[4 * o], lm[4 * o + 1]), fmaxf(lm[4 * o + 2], lm[4 * o + 3]));
#pragma unroll
    for (int i = 0; i < 4; ++i) K[4 * o + i] = expf(lm[4 * o + i] - mx);
  }
  RcpRange range;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      const float den = (K[4 * o] * cs[0] + K[4 * o + 1] * cs[1]) + (K[4 * o + 2] * cs[2] + K[4 * o + 3] * cs[3]);
      range.add(den);
      rs[o] = rcp_fast(den);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float den = (K[j] * rs[0] + K[4 + j] * rs[1]) + (K[8 + j] * rs[2] + K[12 + j] * rs[3]);
      range.add(den);
      cs[j] = rcp_fast(den);
    }
  }
  if (!range.exact()) {
#pragma unroll
    for (int i = 0; i < 4; ++i) rs[i] = cs[i] = 1.0f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int o = 0; o < 4; ++o)
        rs[o] = 1.0f / ((K[4 * o] * cs[0] + K[4 * o + 1] * cs[1]) + (K[4 * o + 2] * cs[2] + K[4 * o + 3] * cs[3]));
#pragma unroll
      for (int j = 0; j < 4; ++j)
        cs[j] = 1.0f / ((K[j] * rs[0] + K[4 + j] * rs[1]) + (K[8 + j] * rs[2] + K[12 + j] * rs[3]));
    }
  }
  bool finite = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) finite = finite && isfinite(rs[i]) && isfinite(cs[i]);
  if (finite) {
#pragma unroll
    for (int i = 0; i < 16; ++i) coef[i] = rs[i >> 2] * K[i] * cs[i & 3];
  } else {
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int o = 0; o < 4; ++o) {
        float* row = lm + 4 * o;
        const float mx = fmaxf(fmaxf(row[0], row[1]), fmaxf(row[2], row[3]));
        const float e0 = expf(row[0] - mx), e1 = expf(row[1] - mx), e2 = expf(row[2] - mx), e3 = expf(row[3] - mx);
        const float sub = mx + logf((e0 + e1) + (e2 + e3));
#pragma unroll
        for (int i = 0; i < 4; ++i) row[i] -= sub;
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float mx = fmaxf(fmaxf(lm[c], lm[c + 4]), fmaxf(lm[c + 8], lm[c + 12]));
        const float e0 = expf(lm[c] - mx), e1 = expf(lm[c + 4] - mx), e2 = expf(lm[c + 8] - mx),
                    e3 = expf(lm[c + 12] - mx);
        const float sub = mx + logf((e0 + e1) + (e2 + e3));
#pragma unroll
        for (int i = 0; i < 4; ++i) lm[c + 4 * i] -= sub;
      }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) coef[i] = expf(lm[i]);
  }
}

// The read's or the write's softmax over its four raw logits, the four quotients at once where the fast path gives
// their bits.
__device__ __forceinline__ void connect_softmax4(const float* raw, float* out) {
  const float gm = fmaxf(fmaxf(raw[0], raw[1]), fmaxf(raw[2], raw[3]));
  const float e0 = expf(raw[0] - gm), e1 = expf(raw[1] - gm), e2 = expf(raw[2] - gm), e3 = expf(raw[3] - gm);
  const float gs = (e0 + e1) + (e2 + e3);
  if (div_exact(e0, gs) && div_exact(e1, gs) && div_exact(e2, gs) && div_exact(e3, gs)) {
    out[0] = div_fast(e0, gs);
    out[1] = div_fast(e1, gs);
    out[2] = div_fast(e2, gs);
    out[3] = div_fast(e3, gs);
  } else {
    out[0] = e0 / gs;
    out[1] = e1 / gs;
    out[2] = e2 / gs;
    out[3] = e3 / gs;
  }
}

// One warp's sums of v[0..31] over its lanes, lane j left holding value j's: a butterfly that halves the values at each
// step, 31 shuffles for the 32 sums where a warp_sum each takes 160. Each sum is warp_sum's tree (pairs across lane bit
// 4 first, then 3 down to 0) and floating addition is commutative, so every sum has warp_sum's bits.
template <int N>
__device__ __forceinline__ float warp_sums32(float (&v)[N], int lane) {
  static_assert(N >= 32, "32 values");
#pragma unroll
  for (int n = 16; n > 0; n >>= 1) {
    const bool up = (lane & n) != 0;
#pragma unroll
    for (int i = 0; i < n; ++i) {
      const float send = up ? v[i] : v[i + n];
      const float keep = up ? v[i + n] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, n);
    }
  }
  return v[0];
}

// lx_m17_connect: one token per cluster of kConnCluster blocks, block `rank` owning columns [rank W, rank W + W) of
// every stream, one column per thread. The controller's rows for the block's columns load before the predecessor
// finishes (they are weights); the token's sums cross the cluster once through distributed shared memory: the
// controller row, the sum of squares and the streams' Gram matrix. Every block forms the coefficients itself from the
// same partials in the same order, and the read's sum of squares as the quadratic form of its weights on the Gram
// matrix, sum_ij c_i c_j G_ij = sum_d (sum_i c_i x_id)^2, so the read needs no second crossing of the cluster.
constexpr int kConnCluster = 8;
constexpr int kConnMaxThreads = 256;  // one column per thread: D <= 2048
constexpr int kConnGram = 10;         // G_ij for i <= j of the 4 streams
constexpr int kConnSums = 25 + kConnGram;  // the 24 controller dots, the sum of squares and the Gram matrix

__global__ void __launch_bounds__(kConnMaxThreads) LX_CLUSTER_DIMS(kConnCluster)
connect_kernel(float* __restrict__ streams, lx_m17_connect_args a, int D, int W) {
  lx::pdl_trigger();
  __shared__ float red[kConnMaxThreads / 32][kConnSums];
  __shared__ float part[kConnCluster][kConnSums];
  __shared__ float coef[24];
  __shared__ float read_rinv;
  const int rank = static_cast<int>(lx::cluster_block_rank());
  const int t = blockIdx.x / kConnCluster;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int d = rank * W + tid;
  const bool own = tid < W && d < D;
  const int dc = min(d, D - 1);  // padding threads read a valid column and store nothing
  const int64_t D4 = static_cast<int64_t>(kS) * D;

  // weights: the controller's 24 rows at this column of each stream, as bf16 pairs (j, j + 1)
  uint32_t wp[kS][12];
  {
    const uint16_t* cw = static_cast<const uint16_t*>(a.controller);
#pragma unroll
    for (int s = 0; s < kS; ++s)
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        const uint32_t lo = cw[(2 * j) * D4 + s * D + dc], hi = cw[(2 * j + 1) * D4 + s * D + dc];
        wp[s][j] = lo | (hi << 16);
      }
  }
  const float nw = __bfloat162float(static_cast<const bf16*>(a.norm_w)[dc]);
  const float g = a.gate ? a.gate[dc] : 0.0f;
  __shared__ float sh_base[24], sh_alpha[3];
  if (tid < 24) sh_base[tid] = a.base[tid];
  if (tid < 3) sh_alpha[tid] = a.alpha[tid];
  lx::pdl_wait();

  float* row = streams + static_cast<int64_t>(t) * D4;
  float x[kS];
#pragma unroll
  for (int s = 0; s < kS; ++s) x[s] = row[s * D + dc];
  if (a.write) {
    float u = a.update[static_cast<int64_t>(t) * D + dc];
    if (a.update2) u = u + a.update2[static_cast<int64_t>(t) * D + dc];
#pragma unroll
    for (int s = 0; s < kS; ++s) x[s] = fmaf(a.write[static_cast<int64_t>(t) * kS + s], u, x[s]);
    if (own && a.save) {
#pragma unroll
      for (int s = 0; s < kS; ++s) a.save[static_cast<int64_t>(t) * D4 + s * D + d] = x[s];
    }
    if (own && a.mean) {
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < kS; ++s) acc += x[s];
      a.mean[static_cast<int64_t>(t) * D + d] = acc / kS;
    }
    if (a.gate) {
      const float* sr = a.src + static_cast<int64_t>(t) * D4;
#pragma unroll
      for (int s = 0; s < kS; ++s) x[s] = fmaf(g, sr[s * D + dc], x[s]);
    }
  }

  // the controller row and the sum of squares, this thread's column, then the block's, then the cluster's
  float acc[kConnSums];
#pragma unroll
  for (int j = 0; j < 12; ++j) {
    float lo = 0.0f, hi = 0.0f;
#pragma unroll
    for (int s = 0; s < kS; ++s) {
      lo = fmaf(__uint_as_float(wp[s][j] << 16), x[s], lo);
      hi = fmaf(__uint_as_float(wp[s][j] & 0xffff0000u), x[s], hi);
    }
    acc[2 * j] = own ? lo : 0.0f;
    acc[2 * j + 1] = own ? hi : 0.0f;
  }
  {
    float ss = 0.0f;
#pragma unroll
    for (int s = 0; s < kS; ++s) ss = fmaf(x[s], x[s], ss);
    acc[24] = own ? ss : 0.0f;
    int g = 25;
#pragma unroll
    for (int i = 0; i < kS; ++i)
#pragma unroll
      for (int j = i; j < kS; ++j) acc[g++] = own ? x[i] * x[j] : 0.0f;
  }
  // the first 32 sums lane by lane, the last three by warp_sum, each with warp_sum's bits
  static_assert(kConnSums > 32 && kConnSums <= 35, "32 sums by the butterfly, the rest by warp_sum");
  const float e32 = lx::warp_sum(acc[32]), e33 = lx::warp_sum(acc[33]), e34 = lx::warp_sum(acc[34]);
  red[warp][lane] = warp_sums32(acc, lane);
  if (lane < kConnSums - 32) red[warp][32 + lane] = lane == 0 ? e32 : (lane == 1 ? e33 : e34);
  __syncthreads();
  if (tid < kConnSums) {
    const int warps = (blockDim.x + 31) >> 5;
    float v = 0.0f;
    for (int w = 0; w < warps; ++w) v += red[w][tid];
#pragma unroll
    for (int r = 0; r < kConnCluster; ++r) lx::cluster_peer(&part[rank][0], r)[tid] = v;
  }
  lx::cluster_sync();
  // Thread 0 forms the mix and the write's softmax; a thread of the next warp, beside it, the read's softmax and its
  // sum of squares (c^T G c over the cluster's Gram sums, each off-diagonal entry twice). Each sums the cluster's
  // partials it needs in the same order.
  const int read_tid = blockDim.x > 32 ? 32 : 0;
  if (tid == 0) {
    float ss = 0.0f;
#pragma unroll
    for (int r = 0; r < kConnCluster; ++r) ss += part[r][24];
    const float sc = connect_scale(ss, D);
    float raw[16], wr[4];
#pragma unroll
    for (int j = 0; j < 24; ++j) {
      if (j >= 16 && j < 20) continue;
      float v = 0.0f;
#pragma unroll
      for (int r = 0; r < kConnCluster; ++r) v += part[r][j];
      const float x = connect_raw(j, v, sc, sh_base, sh_alpha);
      if (j < 16) raw[j] = x;
      else wr[j - 20] = x;
    }
    connect_mix(raw, a.iters, coef);
    float wc[4];
    connect_softmax4(wr, wc);
#pragma unroll
    for (int s = 0; s < kS; ++s) coef[20 + s] = wc[s];
    if (rank == 0) {
#pragma unroll
      for (int s = 0; s < kS; ++s) a.write_out[static_cast<int64_t>(t) * kS + s] = a.scale * wc[s];
    }
  }
  if (tid == read_tid) {
    float ss = 0.0f;
#pragma unroll
    for (int r = 0; r < kConnCluster; ++r) ss += part[r][24];
    const float sc = connect_scale(ss, D);
    float rr[4], rc[4];
#pragma unroll
    for (int j = 16; j < 20; ++j) {
      float v = 0.0f;
#pragma unroll
      for (int r = 0; r < kConnCluster; ++r) v += part[r][j];
      rr[j - 16] = connect_raw(j, v, sc, sh_base, sh_alpha);
    }
    connect_softmax4(rr, rc);
#pragma unroll
    for (int s = 0; s < kS; ++s) coef[16 + s] = rc[s];
    float total = 0.0f;
    int g = 25;
#pragma unroll
    for (int i = 0; i < kS; ++i)
#pragma unroll
      for (int j = i; j < kS; ++j, ++g) {
        float v = 0.0f;
#pragma unroll
        for (int r = 0; r < kConnCluster; ++r) v += part[r][g];
        total = fmaf((i == j ? 1.0f : 2.0f) * rc[i] * rc[j], v, total);
      }
    read_rinv = rsqrtf(fmaxf(total, 0.0f) / static_cast<float>(D) + a.eps);
  }
  __syncthreads();

  // the read: the source and the mix, as mhc_read_kernel forms them
  float src = 0.0f;
#pragma unroll
  for (int i = 0; i < kS; ++i) src = fmaf(coef[16 + i], x[i], src);
  if (own) {
#pragma unroll
    for (int o = 0; o < kS; ++o) {
      float m = 0.0f;
#pragma unroll
      for (int i = 0; i < kS; ++i) m = fmaf(coef[o * kS + i], x[i], m);
      row[o * D + d] = m;
    }
  }
  if (own) static_cast<bf16*>(a.h)[static_cast<int64_t>(t) * D + d] = __float2bfloat16_rn(src * read_rinv * nw);
}

__global__ void final_kernel(const float* __restrict__ streams, const float* __restrict__ gate,
                             const float* __restrict__ exit, float* __restrict__ out, int D) {
  lx::pdl_trigger();
  lx::pdl_wait();
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  const float* row = streams + static_cast<int64_t>(t) * kS * D + c;
  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < kS; ++s) acc += row[s * D];
  acc = acc / kS;
  if (gate) acc = fmaf(gate[c], exit[static_cast<int64_t>(t) * D + c], acc);
  out[static_cast<int64_t>(t) * D + c] = acc;
}

// ---- Mamba-3 -------------------------------------------------------------------------------------------------------

constexpr int kMambaThreads = 256;  // thread (p, q): state row p = tid / 4, columns [32 q, 32 q + 32)

// The scan stages a sequence's tokens through shared memory kScanQ at a time, in three stages that overlap. While the
// 256 state threads walk chunk c, prep warp 0 turns chunk c + 1's angles and rotates its B and C, and prep warps 1 to 3
// finish chunk c - 1 (the head's norm and gate) and load chunk c + 2 (B and C normed, dt and the decays, x). The walk
// reads nothing but shared memory and its own registers, and one block barrier per chunk orders the stages. Every
// value is the decode kernel's expression, evaluated in its order, so the scan is the decode step token after token,
// to the bit, however a sequence's tokens are split into steps.
constexpr int kScanQ = 8;
constexpr int kScanThreads = kMambaThreads + 128;
constexpr int kScanMin = 8;  // the scan takes the sequences of at least this many tokens, mamba3_serial_kernel the rest

struct ScanChunk {
  float k[kScanQ][kN];  // B and C, normed and rotated, in the state threads' column order (scan_col)
  float q[kScanQ][kN];
  float v[kScanQ][kP];
  float u[kScanQ][kR];  // tanh(angles) pi
  float4 sc[kScanQ];    // dt, decay, beta, gamma
};
struct ScanSmem {
  ScanChunk c[3];
  float y[2][kScanQ][kP];  // the walk's outputs, before the norm
};

// Where column n of B or C sits in a chunk's row: the four threads of a state row hold columns [32 q, 32 q + 32),
// and their float4s interleave, so the four a warp reads at each step fall in different banks.
__device__ __forceinline__ int scan_col(int n) { return ((n & 31) >> 2) * 16 + (n >> 5) * 4 + (n & 3); }

// One block per (head, sequence).
template <typename OT>
__global__ void __launch_bounds__(kScanThreads, 1) mamba3_kernel(const float* __restrict__ zx, int ld_zx,
                                                                 const float* __restrict__ ctrl, int ld_ctrl,
                                                                 lx_m17_mamba prm, float* __restrict__ angle_st,
                                                                 float* __restrict__ ssm_st, float* __restrict__ k_st,
                                                                 float* __restrict__ v_st, lx_m17_step step,
                                                                 void* out, int H, float eps) {
  __shared__ ScanSmem sm;
  lx::pdl_trigger();
  const int h = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  const bool walker = tid < kMambaThreads;
  const int pw = (tid - kMambaThreads) >> 5;  // the prep warp, for tid >= kMambaThreads
  const int HP = H * kP;
  // the parameters: the prep lanes' norms and biases (B for j < 4, C after) and gate weights
  const float Dh = prm.D[h], dt_bias = prm.dt_bias[h];
  float nb[8], bb[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int n = 32 * (j & 3) + lane;
    nb[j] = j < 4 ? ld_bf16(prm.B_norm, n) : ld_bf16(prm.C_norm, n);
    bb[j] = j < 4 ? prm.B_bias[h * kN + n] : prm.C_bias[h * kN + n];
  }
  const float gw0 = ld_bf16(prm.gate_w, h * kP + lane), gw1 = ld_bf16(prm.gate_w, h * kP + lane + 32);

  lx::pdl_wait();
  const int t0 = step.cu[seq], t1 = step.cu[seq + 1];
  // a short sequence is mamba3_serial_kernel's (every block waits before it exits, so the launch after this one can
  // rely on what this one waited for)
  if (t1 - t0 < kScanMin) return;
  const int64_t slot = step.slots[seq];
  const bool fresh = step.has_state[seq] == 0;
  const int n_tok = t1 - t0, n_chunks = (n_tok + kScanQ - 1) / kScanQ;
  const int pp = tid >> 2, q = tid & 3;
  float* ang_g = angle_st + (slot * H + h) * kR;
  float* k_g = k_st + (slot * H + h) * kN;
  float* v_g = v_st + (slot * H + h) * kP;

  // a state thread's row of the state, and its columns of the previous token's k and its row's v; prep warp 0's angle
  float s[32], kp[32], vprev = 0.0f, th = 0.0f;
  if (walker) {
    const float* ssm = ssm_st + (slot * H + h) * kP * kN + pp * kN + q * 32;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const float4 w = fresh ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4*>(ssm + i);
      const float4 kv = fresh ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4*>(k_g + q * 32 + i);
      s[i] = w.x, s[i + 1] = w.y, s[i + 2] = w.z, s[i + 3] = w.w;
      kp[i] = kv.x, kp[i + 1] = kv.y, kp[i + 2] = kv.z, kp[i + 3] = kv.w;
    }
    vprev = fresh ? 0.0f : v_g[pp];
  } else if (pw == 0) {
    th = fresh ? 0.0f : ang_g[lane];
  }

  for (int c = -2; c <= n_chunks; ++c) {
    if (walker) {
      if (c >= 0 && c < n_chunks) {
        const ScanChunk& ch = sm.c[c % 3];
        float* yb = sm.y[c & 1][0];
        const int n = min(kScanQ, n_tok - c * kScanQ);
#pragma unroll 2
        for (int i = 0; i < n; ++i) {
          const float4 sc = ch.sc[i];
          const float decay = sc.y, beta = sc.z, gamma = sc.w;
          const float vt = ch.v[i][pp];
          const float vp = vprev * beta, vc = vt * gamma;
          const float4* kr = reinterpret_cast<const float4*>(ch.k[i]) + q;
          const float4* qr = reinterpret_cast<const float4*>(ch.q[i]) + q;
          float acc = 0.0f;
#pragma unroll
          for (int f = 0; f < 8; ++f) {
            const float4 k4 = kr[4 * f], q4 = qr[4 * f];
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              const int e = 4 * f + w;
              s[e] = fmaf(decay, s[e], fmaf(vp, kp[e], vc * kk[w]));
              acc = fmaf(s[e], qq[w], acc);
              kp[e] = kk[w];
            }
          }
          acc += __shfl_xor_sync(0xffffffffu, acc, 1);
          acc += __shfl_xor_sync(0xffffffffu, acc, 2);
          if (q == 0) yb[i * kP + pp] = fmaf(Dh, vt, acc);
          vprev = vt;
        }
      }
    } else if (pw == 0) {
      // chunk c + 1: lane j turns angle j token by token and rotates pair j of the token's B and C
      const int cc = c + 1;
      if (cc >= 0 && cc < n_chunks) {
        ScanChunk& ch = sm.c[cc % 3];
        const int n = min(kScanQ, n_tok - cc * kScanQ);
        const int col = scan_col(2 * lane);
        for (int i = 0; i < n; ++i) {
          th = th + ch.u[i][lane] * ch.sc[i].x;
          th = th - 2.0f * kPi * floorf(th / (2.0f * kPi));
          float sn, cs;
          sincosf(th, &sn, &cs);
          float2* xk = reinterpret_cast<float2*>(&ch.k[i][col]);
          float2* xq = reinterpret_cast<float2*>(&ch.q[i][col]);
          const float2 a = *xk, b = *xq;
          *xk = make_float2(a.x * cs - a.y * sn, a.x * sn + a.y * cs);
          *xq = make_float2(b.x * cs - b.y * sn, b.x * sn + b.y * cs);
        }
      }
    } else {
      // chunk c - 1: the head's norm over P and the gate
      const int cf = c - 1;
      if (cf >= 0) {
        const float* yb = sm.y[cf & 1][0];
        const int n = min(kScanQ, n_tok - cf * kScanQ);
        for (int i = pw - 1; i < n; i += 3) {
          const int64_t t = t0 + cf * kScanQ + i;
          const float z0 = zx[t * ld_zx + h * kP + lane], z1 = zx[t * ld_zx + h * kP + lane + 32];
          const float y0 = yb[i * kP + lane], y1 = yb[i * kP + lane + 32];
          const float s2 = lx::warp_sum(y0 * y0 + y1 * y1);
          const float r = rsqrtf(s2 / kP + eps);
          st<OT>(out, t * HP + h * kP + lane, y0 * r * gw0 * silu_(z0));
          st<OT>(out, t * HP + h * kP + lane + 32, y1 * r * gw1 * silu_(z1));
        }
      }
      // chunk c + 2: B and C normed, tanh(angles) pi, x, and the token's dt and decays
      const int cl = c + 2;
      if (cl < n_chunks) {
        ScanChunk& ch = sm.c[cl % 3];
        const int n = min(kScanQ, n_tok - cl * kScanQ);
        for (int i = pw - 1; i < n; i += 3) {
          const int64_t t = t0 + cl * kScanQ + i;
          const float* cr = ctrl + t * ld_ctrl;
          float b[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) b[j] = cr[32 * j + lane];
          const float ain = cr[2 * kN + 3 * H + lane];
          const float x0 = zx[t * ld_zx + HP + h * kP + lane], x1 = zx[t * ld_zx + HP + h * kP + lane + 32];
          float sq[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) sq[j] = lx::warp_sum(b[j] * b[j]);
          const float rb = rsqrtf((sq[0] + sq[1] + sq[2] + sq[3]) / kN + eps);
          const float rc = rsqrtf((sq[4] + sq[5] + sq[6] + sq[7]) / kN + eps);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            ch.k[i][scan_col(32 * j + lane)] = b[j] * rb * nb[j] + bb[j];
            ch.q[i][scan_col(32 * j + lane)] = b[j + 4] * rc * nb[j + 4] + bb[j + 4];
          }
          ch.u[i][lane] = tanhf(ain) * kPi;
          ch.v[i][lane] = x0;
          ch.v[i][lane + 32] = x1;
          if (lane == 0) {
            const float dd_dt = cr[2 * kN + h], dd_a = cr[2 * kN + H + h], tr = cr[2 * kN + 2 * H + h];
            const float dt = softplus_(dd_dt + dt_bias);
            const float neg = fminf(dd_a, 0.0f), pos = fmaxf(dd_a, 0.0f);
            const float a = -fmaxf(pos + 1.0f / (1.0f - neg), 1e-4f);
            const float decay = expf(a * dt);
            const float sg = sigmoidf_(tr);
            ch.sc[i] = make_float4(dt, decay, decay * (dt * (1.0f - sg)), dt * sg);
          }
        }
      }
    }
    __syncthreads();
  }

  if (walker) {
    float* ssm = ssm_st + (slot * H + h) * kP * kN + pp * kN + q * 32;
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      *reinterpret_cast<float4*>(ssm + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
      if (pp == 0) *reinterpret_cast<float4*>(k_g + q * 32 + i) = make_float4(kp[i], kp[i + 1], kp[i + 2], kp[i + 3]);
    }
    if (q == 0) v_g[pp] = vprev;
  } else if (pw == 0) {
    ang_g[lane] = th;
  }
}

// The serial form of the scan, for the sequences of a step with fewer than kScanMin tokens (a decode token beside a
// prefill chunk): one block per (head, sequence) walking the tokens in order with the head's state in registers. It is
// light enough for several blocks per SM, which a step of many short sequences needs; the pipelined scan above holds an
// SM per block. The two take disjoint sequences and compute the same bits.
template <typename OT>
__global__ void __launch_bounds__(kMambaThreads) mamba3_serial_kernel(const float* __restrict__ zx, int ld_zx,
    const float* __restrict__ ctrl, int ld_ctrl, lx_m17_mamba prm, float* __restrict__ angle_st,
    float* __restrict__ ssm_st, float* __restrict__ k_st, float* __restrict__ v_st, lx_m17_step step, void* out, int H,
    float eps) {
  lx::pdl_trigger();
  lx::pdl_wait();
  const int h = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
  const int t0 = step.cu[seq], t1 = step.cu[seq + 1];
  if (t0 == t1 || t1 - t0 >= kScanMin) return;
  const int64_t slot = step.slots[seq];
  const bool fresh = step.has_state[seq] == 0;
  const int pp = tid >> 2, q = tid & 3;
  const int HP = H * kP;
  float* ssm = ssm_st + (slot * H + h) * kP * kN + pp * kN + q * 32;
  float* ang_g = angle_st + (slot * H + h) * kR;
  float* k_g = k_st + (slot * H + h) * kN;
  float* v_g = v_st + (slot * H + h) * kP;

  __shared__ float sh_k[kN], sh_q[kN], sh_kprev[kN], sh_v[kP], sh_vprev[kP], sh_y[kP];
  __shared__ float sh_ang[kR], sh_cos[kR], sh_sin[kR];
  __shared__ float sh_red[9], sh_sc[4];

  float s[32];
  if (fresh) {
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = 0.0f;
  } else {
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const float4 w = *reinterpret_cast<const float4*>(ssm + i);
      s[i] = w.x, s[i + 1] = w.y, s[i + 2] = w.z, s[i + 3] = w.w;
    }
  }
  if (tid < kR) sh_ang[tid] = fresh ? 0.0f : ang_g[tid];
  if (tid < kN) sh_kprev[tid] = fresh ? 0.0f : k_g[tid];
  if (tid < kP) sh_vprev[tid] = fresh ? 0.0f : v_g[tid];
  const float dt_bias = prm.dt_bias[h], Dh = prm.D[h];
  __syncthreads();

  for (int t = t0; t < t1; ++t) {
    const float* c = ctrl + static_cast<int64_t>(t) * ld_ctrl;
    // B (threads 0..127) and C (128..255), their sums of squares per warp
    const float bc = c[tid];
    const float sq = lx::warp_sum(bc * bc);
    if ((tid & 31) == 0) sh_red[tid >> 5] = sq;
    if (tid == 0) {
      const float dd_dt = c[2 * kN + h], dd_a = c[2 * kN + H + h], tr = c[2 * kN + 2 * H + h];
      const float dt = softplus_(dd_dt + dt_bias);
      const float neg = fminf(dd_a, 0.0f), pos = fmaxf(dd_a, 0.0f);
      const float a = -fmaxf(pos + 1.0f / (1.0f - neg), 1e-4f);
      const float decay = expf(a * dt);
      const float sg = sigmoidf_(tr);
      sh_sc[0] = dt;
      sh_sc[1] = decay;
      sh_sc[2] = decay * (dt * (1.0f - sg));
      sh_sc[3] = dt * sg;
    }
    if (tid < kP) sh_v[tid] = zx[static_cast<int64_t>(t) * ld_zx + HP + h * kP + tid];
    __syncthreads();
    if (tid < kR) {
      float th = sh_ang[tid] + tanhf(c[2 * kN + 3 * H + tid]) * kPi * sh_sc[0];
      th = th - 2.0f * kPi * floorf(th / (2.0f * kPi));
      sh_ang[tid] = th;
      float sn, cs;
      sincosf(th, &sn, &cs);
      sh_cos[tid] = cs;
      sh_sin[tid] = sn;
    }
    if (tid < kN) {
      const float r = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) / kN + eps);
      sh_k[tid] = bc * r * ld_bf16(prm.B_norm, tid) + prm.B_bias[h * kN + tid];
    } else {
      const int n = tid - kN;
      const float r = rsqrtf((sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7]) / kN + eps);
      sh_q[n] = bc * r * ld_bf16(prm.C_norm, n) + prm.C_bias[h * kN + n];
    }
    __syncthreads();
    if (tid < 2 * kR) {
      float* x = tid < kR ? sh_k : sh_q;
      const int j = tid & (kR - 1);
      const float x0 = x[2 * j], x1 = x[2 * j + 1];
      x[2 * j] = x0 * sh_cos[j] - x1 * sh_sin[j];
      x[2 * j + 1] = x0 * sh_sin[j] + x1 * sh_cos[j];
    }
    __syncthreads();
    {
      const float decay = sh_sc[1], beta = sh_sc[2], gamma = sh_sc[3];
      const float vp = sh_vprev[pp] * beta, vc = sh_v[pp] * gamma;
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int n = q * 32 + i;
        s[i] = fmaf(decay, s[i], fmaf(vp, sh_kprev[n], vc * sh_k[n]));
        acc = fmaf(s[i], sh_q[n], acc);
      }
      acc += __shfl_xor_sync(0xffffffffu, acc, 1);
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
      if (q == 0) sh_y[pp] = fmaf(Dh, sh_v[pp], acc);
    }
    __syncthreads();
    if (tid < 32) {
      const float y0 = sh_y[tid], y1 = sh_y[tid + 32];
      const float s2 = lx::warp_sum(y0 * y0 + y1 * y1);
      if (tid == 0) sh_red[8] = rsqrtf(s2 / kP + eps);
    }
    if (tid < kN) sh_kprev[tid] = sh_k[tid];
    if (tid < kP) sh_vprev[tid] = sh_v[tid];
    __syncthreads();
    if (tid < kP) {
      const int col = h * kP + tid;
      const float z = zx[static_cast<int64_t>(t) * ld_zx + col];
      const float o = sh_y[tid] * sh_red[8] * ld_bf16(prm.gate_w, col) * silu_(z);
      st<OT>(out, static_cast<int64_t>(t) * HP + col, o);
    }
  }
#pragma unroll
  for (int i = 0; i < 32; i += 4) *reinterpret_cast<float4*>(ssm + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
  if (tid < kR) ang_g[tid] = sh_ang[tid];
  if (tid < kN) k_g[tid] = sh_kprev[tid];
  if (tid < kP) v_g[tid] = sh_vprev[tid];
}

// A decode step's Mamba-3: one token per sequence, the arithmetic of one token of mamba3_kernel (the same
// expressions in the same order, so the same bits). Everything that does not come from the products just before it
// (the step's metadata, the slot's state, the parameters) is loaded before the programmatic wait, and the token's
// controller row and zx values in one batch after it, so the kernel waits on memory twice instead of once per phase.
// zx and ctrl are not __restrict__: their addresses are known before the wait (the metadata is), and ptxas moves a
// read-only pointer's non-coherent loads above griddepcontrol.wait, which read the two products before they were
// written whenever the dt product ran in this stream.
template <typename OT>
__global__ void __launch_bounds__(kMambaThreads) mamba3_decode_kernel(const float* zx, int ld_zx,
                                                                      const float* ctrl, int ld_ctrl,
                                                                      lx_m17_mamba prm, float* __restrict__ angle_st,
                                                                      float* __restrict__ ssm_st,
                                                                      float* __restrict__ k_st, float* __restrict__ v_st,
                                                                      lx_m17_step step, void* out, int H, float eps) {
  lx::pdl_trigger();
  const int h = blockIdx.x, seq = blockIdx.y, tid = threadIdx.x;
  // The metadata was copied before the step's first kernel and the state written by an earlier step: neither comes
  // from the kernel this one may overlap.
  const int t = step.cu[seq];
  const int64_t slot = step.slots[seq];
  const bool fresh = step.has_state[seq] == 0;
  const int pp = tid >> 2, q = tid & 3;
  const int HP = H * kP;
  float* ssm = ssm_st + (slot * H + h) * kP * kN + pp * kN + q * 32;
  float* ang_g = angle_st + (slot * H + h) * kR;
  float* k_g = k_st + (slot * H + h) * kN;
  float* v_g = v_st + (slot * H + h) * kP;

  __shared__ float sh_k[kN], sh_q[kN], sh_kprev[kN], sh_v[kP], sh_vprev[kP], sh_y[kP];
  __shared__ float sh_ang[kR], sh_cos[kR], sh_sin[kR];
  __shared__ float sh_red[9], sh_sc[4];

  float s[32];
  if (fresh) {
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = 0.0f;
  } else {
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const float4 w = *reinterpret_cast<const float4*>(ssm + i);
      s[i] = w.x, s[i + 1] = w.y, s[i + 2] = w.z, s[i + 3] = w.w;
    }
  }
  if (tid < kR) sh_ang[tid] = fresh ? 0.0f : ang_g[tid];
  if (tid < kN) sh_kprev[tid] = fresh ? 0.0f : k_g[tid];
  if (tid < kP) sh_vprev[tid] = fresh ? 0.0f : v_g[tid];
  const float dt_bias = prm.dt_bias[h], Dh = prm.D[h];
  // the norms and biases of this thread's B (tid < N) or C entry, and the gate weight of its output column
  const float nb = tid < kN ? ld_bf16(prm.B_norm, tid) : ld_bf16(prm.C_norm, tid - kN);
  const float bb = tid < kN ? prm.B_bias[h * kN + tid] : prm.C_bias[h * kN + tid - kN];
  const float gw = tid < kP ? ld_bf16(prm.gate_w, h * kP + tid) : 0.0f;

  lx::pdl_wait();
  const float* c = ctrl + static_cast<int64_t>(t) * ld_ctrl;
  const float bc = c[tid];
  const float dd_dt = c[2 * kN + h], dd_a = c[2 * kN + H + h], tr = c[2 * kN + 2 * H + h];
  const float ain = tid < kR ? c[2 * kN + 3 * H + tid] : 0.0f;
  const float xv = tid < kP ? zx[static_cast<int64_t>(t) * ld_zx + HP + h * kP + tid] : 0.0f;
  const float z = tid < kP ? zx[static_cast<int64_t>(t) * ld_zx + h * kP + tid] : 0.0f;

  // B (threads 0..127) and C (128..255), their sums of squares per warp
  const float sq = lx::warp_sum(bc * bc);
  if ((tid & 31) == 0) sh_red[tid >> 5] = sq;
  if (tid == 0) {
    const float dt = softplus_(dd_dt + dt_bias);
    const float neg = fminf(dd_a, 0.0f), pos = fmaxf(dd_a, 0.0f);
    const float a = -fmaxf(pos + 1.0f / (1.0f - neg), 1e-4f);
    const float decay = expf(a * dt);
    const float sg = sigmoidf_(tr);
    sh_sc[0] = dt;
    sh_sc[1] = decay;
    sh_sc[2] = decay * (dt * (1.0f - sg));
    sh_sc[3] = dt * sg;
  }
  if (tid < kP) sh_v[tid] = xv;
  __syncthreads();
  if (tid < kR) {
    float th = sh_ang[tid] + tanhf(ain) * kPi * sh_sc[0];
    th = th - 2.0f * kPi * floorf(th / (2.0f * kPi));
    sh_ang[tid] = th;
    float sn, cs;
    sincosf(th, &sn, &cs);
    sh_cos[tid] = cs;
    sh_sin[tid] = sn;
  }
  if (tid < kN) {
    const float r = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) / kN + eps);
    sh_k[tid] = bc * r * nb + bb;
  } else {
    const int n = tid - kN;
    const float r = rsqrtf((sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7]) / kN + eps);
    sh_q[n] = bc * r * nb + bb;
  }
  __syncthreads();
  if (tid < 2 * kR) {
    float* x = tid < kR ? sh_k : sh_q;
    const int j = tid & (kR - 1);
    const float x0 = x[2 * j], x1 = x[2 * j + 1];
    x[2 * j] = x0 * sh_cos[j] - x1 * sh_sin[j];
    x[2 * j + 1] = x0 * sh_sin[j] + x1 * sh_cos[j];
  }
  __syncthreads();
  {
    const float decay = sh_sc[1], beta = sh_sc[2], gamma = sh_sc[3];
    const float vp = sh_vprev[pp] * beta, vc = sh_v[pp] * gamma;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int n = q * 32 + i;
      s[i] = fmaf(decay, s[i], fmaf(vp, sh_kprev[n], vc * sh_k[n]));
      acc = fmaf(s[i], sh_q[n], acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (q == 0) sh_y[pp] = fmaf(Dh, sh_v[pp], acc);
  }
  __syncthreads();
  if (tid < 32) {
    const float y0 = sh_y[tid], y1 = sh_y[tid + 32];
    const float s2 = lx::warp_sum(y0 * y0 + y1 * y1);
    if (tid == 0) sh_red[8] = rsqrtf(s2 / kP + eps);
  }
  __syncthreads();
  if (tid < kP) {
    const int col = h * kP + tid;
    const float o = sh_y[tid] * sh_red[8] * gw * silu_(z);
    st<OT>(out, static_cast<int64_t>(t) * HP + col, o);
  }
#pragma unroll
  for (int i = 0; i < 32; i += 4) *reinterpret_cast<float4*>(ssm + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
  if (tid < kR) ang_g[tid] = sh_ang[tid];
  if (tid < kN) k_g[tid] = sh_k[tid];
  if (tid < kP) v_g[tid] = sh_v[tid];
}

// ---- attention -----------------------------------------------------------------------------------------------------

// q_lat and the window key of one token: two RMSNorms over slices of its projection row.
__global__ void attn_prep_kernel(const float* __restrict__ proj, int ld, const bf16* __restrict__ q_norm,
                                 const bf16* __restrict__ kv_norm, float eps, bf16* __restrict__ q_lat,
                                 bf16* __restrict__ key) {
  lx::pdl_trigger();
  lx::pdl_wait();
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x;  // 256 threads
  const float* row = proj + static_cast<int64_t>(t) * ld;
  const float a = row[tid], b = row[tid + 256], k = row[512 + tid];
  const float sq = lx::block_sum(a * a + b * b, red);
  const float rq = rsqrtf(sq / 512.0f + eps);
  q_lat[static_cast<int64_t>(t) * 512 + tid] = __float2bfloat16_rn(a * rq * __bfloat162float(q_norm[tid]));
  q_lat[static_cast<int64_t>(t) * 512 + tid + 256] = __float2bfloat16_rn(b * rq * __bfloat162float(q_norm[tid + 256]));
  const float sk = lx::block_sum(k * k, red);
  const float rk = rsqrtf(sk / 256.0f + eps);
  key[static_cast<int64_t>(t) * kDh + tid] = __float2bfloat16_rn(k * rk * __bfloat162float(kv_norm[tid]));
}

// A compress row of position `pos` of sequence `seq`: from the step (positions from its start) or the raw ring.
__device__ __forceinline__ const float* raw_row(const float* proj, int ld, const lx_m17_cache& c, int64_t slot, int t0,
                                                int start, int pos) {
  if (pos >= start) return proj + static_cast<int64_t>(t0 + pos - start) * ld + 768;
  return c.raw + (slot * c.ring + pos % c.ring) * c.raw_width;
}

// One block per (sequence, block it may complete); thread d pools dimension d.
__global__ void attn_pool_kernel(const float* __restrict__ proj, int ld, lx_m17_cache c, lx_m17_step step, float eps) {
  lx::pdl_trigger();
  lx::pdl_wait();
  __shared__ float red[32];
  const int seq = blockIdx.x, tid = threadIdx.x;  // 256 threads
  const int t0 = step.cu[seq], n = step.cu[seq + 1] - t0;
  const int start = step.start[seq];
  const int b = start / c.ratio + static_cast<int>(blockIdx.y);
  if (n == 0 || (b + 1) * c.ratio > start + n || b >= c.cap) return;
  const int64_t slot = step.slots[seq];
  float pooled;
  if (c.ratio == 128) {
    // HCA: one series over the block's 128 rows, score [0, 256) + pos_bias[r], value [256, 512)
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int r = 0; r < 128; ++r) {
      const float* row = raw_row(proj, ld, c, slot, t0, start, b * 128 + r);
      const float sc = row[tid] + ld_bf16(c.pos_bias, r * kDh + tid);
      const float kv = row[256 + tid];
      const float mn = fmaxf(m, sc);
      const float f = expf(m - mn), e = expf(sc - mn);
      l = l * f + e;
      acc = acc * f + e * kv;
      m = mn;
    }
    pooled = acc / l;
  } else {
    // CSA: series 0 over positions 4b .. 4b + 3 (score [0, 256), value [256, 512)); series 1 over 4b - 2 .. 4b + 1
    // (score [512, 768), value [768, 1024)), where a position before 0 is a zero row that still takes its weight.
    float series[2];
    for (int s = 0; s < 2; ++s) {
      const int first = 4 * b - 2 * s;
      float sc[4], kv[4], mx = -INFINITY;
      for (int r = 0; r < 4; ++r) {
        const int pos = first + r;
        float a = 0.0f, v = 0.0f;
        if (pos >= 0) {
          const float* row = raw_row(proj, ld, c, slot, t0, start, pos);
          a = row[512 * s + tid];
          v = row[512 * s + 256 + tid];
        }
        sc[r] = a + ld_bf16(c.pos_bias, (s * 4 + r) * kDh + tid);
        kv[r] = v;
        mx = fmaxf(mx, sc[r]);
      }
      float l = 0.0f, acc = 0.0f;
      for (int r = 0; r < 4; ++r) {
        const float e = expf(sc[r] - mx);
        l += e;
        acc += e * kv[r];
      }
      series[s] = acc / l;
    }
    pooled = 0.5f * (series[0] + series[1]);
  }
  const float sq = lx::block_sum(pooled * pooled, red);
  const float r = rsqrtf(sq / kDh + eps);
  static_cast<bf16*>(c.blocks)[(slot * c.cap + b) * kDh + tid] =
      __float2bfloat16_rn(pooled * r * ld_bf16(c.kv_norm, tid));
  if (c.index) {
    // The indexer's key: the same two series over its 256 columns (from 768 + 1024 of the row), 64 dims each, on
    // threads 0..63; the others add zeros to the norm's sum.
    float p = 0.0f;
    if (tid < 64) {
      float series[2];
      for (int s = 0; s < 2; ++s) {
        const int first = 4 * b - 2 * s;
        float sc[4], kv[4], mx = -INFINITY;
        for (int rr = 0; rr < 4; ++rr) {
          const int pos = first + rr;
          float a = 0.0f, v = 0.0f;
          if (pos >= 0) {
            const float* row = raw_row(proj, ld, c, slot, t0, start, pos) + 1024;
            a = row[128 * s + tid];
            v = row[128 * s + 64 + tid];
          }
          sc[rr] = a + ld_bf16(c.idx_bias, (s * 4 + rr) * 64 + tid);
          kv[rr] = v;
          mx = fmaxf(mx, sc[rr]);
        }
        float l = 0.0f, acc = 0.0f;
        for (int rr = 0; rr < 4; ++rr) {
          const float e = expf(sc[rr] - mx);
          l += e;
          acc += e * kv[rr];
        }
        series[s] = acc / l;
      }
      p = 0.5f * (series[0] + series[1]);
    }
    const float s2 = lx::block_sum(p * p, red);
    if (tid < 64) {
      const float ri = rsqrtf(s2 / 64.0f + eps);
      static_cast<bf16*>(c.index)[(slot * c.cap + b) * 64 + tid] = __float2bfloat16_rn(p * ri * ld_bf16(c.idx_norm, tid));
    }
  }
}

// YaRN frequencies and the magnitude scale of a rotary series of `len` positions (len <= 4096: plain RoPE).
__device__ __forceinline__ void yarn(const float* rope, int len, int i, float& freq, float& mscale) {
  const float inv = rope[i];
  if (len <= kBase) {
    freq = inv;
    mscale = 1.0f;
    return;
  }
  const float scale = static_cast<float>(len) / static_cast<float>(kBase);
  const float ramp = rope[32 + i];
  freq = (1.0f - ramp) * (inv / scale) + ramp * inv;
  mscale = 0.1f * logf(scale) + 1.0f;
}

constexpr int kAttnThreads = 512;  // a warp per head
constexpr int kTile = 32;          // keys per shared-memory tile

constexpr int kAttnSplit = 8;      // blocks per token in the split kernel: a cluster sharing the token's keys

// One token's attention on a block, or on block `rank` of S that share the token: the 16 heads share every key, so the
// block loads each tile of keys once, ropes it, and every warp scores its head against it with an online softmax. With
// S > 1 the block takes tiles rank, rank + S, ... of the token's keys, and the cluster merges the S partial softmaxes in
// rank order through distributed shared memory, block r finishing heads r, r + S, ...
template <int S>
__device__ __forceinline__ void attention_body(int t, int rank, const float* __restrict__ qfull,
                                               const bf16* __restrict__ q_head_norm, float eps,
                                               const bf16* __restrict__ key_new, const lx_m17_cache& c,
                                               const float* __restrict__ sink, const float* __restrict__ rope,
                                               int horizon, const int32_t* __restrict__ selected, int top_k,
                                               const lx_m17_step& step, float* __restrict__ out) {
  __shared__ __align__(16) float tile[kTile][kDh];
  __shared__ int tile_pos[kTile];
  __shared__ float fw[32], fb[32], msw, msb;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int seq = step.tok_seq[t], p = step.tok_pos[t];
  const int t0 = step.cu[seq], start = step.start[seq];
  const int end = start + (step.cu[seq + 1] - t0);  // the sequence's length after this step
  const int64_t slot = step.slots[seq];
  const int blk_len = (end + c.ratio - 1) / c.ratio;
  if (tid < 32) {
    float f, ms;
    yarn(rope, end, tid, f, ms);
    fw[tid] = f;
    if (tid == 0) msw = ms;
    yarn(rope, blk_len, tid, f, ms);
    fb[tid] = f;
    if (tid == 0) msb = ms;
  }
  __syncthreads();

  // the query of head `warp`: lane holds dims [8 lane, 8 lane + 8)
  float qv[8];
  {
    const float* qr = qfull + (static_cast<int64_t>(t) * kHeads + warp) * kDh + lane * 8;
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qv[i] = qr[i];
      ss = fmaf(qv[i], qv[i], ss);
    }
    ss = lx::warp_sum(ss);
    const float r = rsqrtf(ss / kDh + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qv[i] * r * __bfloat162float(q_head_norm[lane * 8 + i]);
    // rotate halves over [192, 256): lanes 24..27 hold the first half, 28..31 the second, lane l pairs with l ^ 4
    float other[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) other[i] = __shfl_xor_sync(0xffffffffu, qv[i], 4);
    if (lane >= 24) {
      const bool first = lane < 28;
      const int f0 = (lane & 3) * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float sn, cs;
        sincosf(static_cast<float>(p) * fw[f0 + i], &sn, &cs);
        cs *= msw;
        sn *= msw;
        qv[i] = first ? qv[i] * cs - other[i] * sn : qv[i] * cs + other[i] * sn;
      }
    }
  }

  // the keys: the window, then the blocks
  const int w_lo = max(0, p - kWindow + 1);
  const int n_win = p - w_lo + 1;
  int b_lo = 0, b_hi = p / c.ratio;
  const bool use_sel = selected != nullptr && c.ratio == 4 && end > kBase;
  if (c.ratio == 4 && end <= kBase) b_lo = max(0, (p / kWindow + 1) * (kWindow / 4) - horizon);
  b_hi = min(b_hi, c.cap);
  const int n_blk = use_sel ? top_k : max(0, b_hi - b_lo);
  const int total = n_win + n_blk;

  float m = -INFINITY, l = 0.0f, acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
  const float scale = rsqrtf(static_cast<float>(kDh));

  for (int k0 = rank * kTile; k0 < total; k0 += S * kTile) {
    const int nk = min(kTile, total - k0);
    __syncthreads();  // the previous tile is consumed
    // load: thread -> key tid / 16, dims [16 (tid % 16), + 16)
    {
      const int kk = tid >> 4, d0 = (tid & 15) * 16;
      int pos = -1;  // the rotary position, -1 for an absent key
      const bf16* src = nullptr;
      if (kk < nk) {
        const int j = k0 + kk;
        if (j < n_win) {
          const int wp = w_lo + j;
          src = wp >= start ? key_new + static_cast<int64_t>(t0 + wp - start) * kDh
                            : static_cast<const bf16*>(c.window) + (slot * kWindow + wp % kWindow) * kDh;
          pos = wp;
        } else {
          const int bi = use_sel ? selected[static_cast<int64_t>(t) * top_k + (j - n_win)] : b_lo + (j - n_win);
          if (bi >= 0 && bi < b_hi) {
            src = static_cast<const bf16*>(c.blocks) + (slot * c.cap + bi) * kDh;
            pos = bi;
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) tile[kk][d0 + i] = src ? __bfloat162float(src[d0 + i]) : 0.0f;
      if ((tid & 15) == 0) tile_pos[kk] = pos;
    }
    __syncthreads();
    // rope the tile's tails: 32 keys x 32 pairs over 512 threads
    for (int idx = tid; idx < kTile * 32; idx += kAttnThreads) {
      const int kk = idx >> 5, i = idx & 31;
      const int pos = tile_pos[kk];
      if (kk < nk && pos >= 0) {
        const bool win = (k0 + kk) < n_win;
        float sn, cs;
        sincosf(static_cast<float>(pos) * (win ? fw[i] : fb[i]), &sn, &cs);
        const float ms = win ? msw : msb;
        cs *= ms;
        sn *= ms;
        const float x1 = tile[kk][192 + i], x2 = tile[kk][224 + i];
        tile[kk][192 + i] = x1 * cs - x2 * sn;
        tile[kk][224 + i] = x2 * cs + x1 * sn;
      }
    }
    __syncthreads();
    for (int kk = 0; kk < nk; ++kk) {
      if (tile_pos[kk] < 0) continue;  // a selected slot with no block
      const float4 a = *reinterpret_cast<const float4*>(&tile[kk][lane * 8]);
      const float4 b = *reinterpret_cast<const float4*>(&tile[kk][lane * 8 + 4]);
      const float kv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d = fmaf(qv[i], kv[i], d);
      d = lx::warp_sum(d) * scale;
      const float mn = fmaxf(m, d);
      const float f = expf(m - mn), e = expf(d - mn);
      l = l * f + e;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(e, kv[i], acc[i] * f);
      m = mn;
    }
  }
  if constexpr (S == 1) {
    // the sink joins the softmax with no value
    const float sk = sink[warp];
    const float mn = fmaxf(m, sk);
    const float f = expf(m - mn);
    l = l * f + expf(sk - mn);
    float* o = out + (static_cast<int64_t>(t) * kHeads + warp) * kDh + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = acc[i] * f / l;
  } else {
    // The block's partial softmax per head into shared memory (the tile buffer, now free), then the merge.
    __shared__ float part_m[kHeads], part_l[kHeads];
    __syncthreads();
    float* part = &tile[0][0];  // [kHeads][kDh]
#pragma unroll
    for (int i = 0; i < 8; ++i) part[warp * kDh + lane * 8 + i] = acc[i];
    if (lane == 0) part_m[warp] = m, part_l[warp] = l;
    lx::cluster_sync();
    if (warp < kHeads / S) {
      const int h = rank + warp * S;
      float mm = -INFINITY, ll = 0.0f, a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = 0.0f;
      for (int r = 0; r < S; ++r) {
        const float ms = *lx::cluster_peer(&part_m[h], r);
        if (ms == -INFINITY) continue;  // a block with no keys of this token
        const float ls = *lx::cluster_peer(&part_l[h], r);
        const float4* pa = reinterpret_cast<const float4*>(lx::cluster_peer(part + h * kDh + lane * 8, r));
        const float4 p0 = pa[0], p1 = pa[1];
        const float pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        const float mn = fmaxf(mm, ms), f = expf(mm - mn), g = expf(ms - mn);
        ll = ll * f + ls * g;
#pragma unroll
        for (int i = 0; i < 8; ++i) a[i] = fmaf(pv[i], g, a[i] * f);
        mm = mn;
      }
      const float sk = sink[h];
      const float mn = fmaxf(mm, sk);
      const float f = expf(mm - mn);
      ll = ll * f + expf(sk - mn);
      float* o = out + (static_cast<int64_t>(t) * kHeads + h) * kDh + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] = a[i] * f / ll;
    }
    lx::cluster_sync();  // the peers' partials stay until every block has read them
  }
}

__global__ void __launch_bounds__(kAttnThreads) attention_kernel(const float* __restrict__ qfull,
                                                                 const bf16* __restrict__ q_head_norm, float eps,
                                                                 const bf16* __restrict__ key_new, lx_m17_cache c,
                                                                 const float* __restrict__ sink,
                                                                 const float* __restrict__ rope, int horizon,
                                                                 const int32_t* __restrict__ selected, int top_k,
                                                                 lx_m17_step step, float* __restrict__ out) {
  lx::pdl_trigger();
  lx::pdl_wait();
  attention_body<1>(blockIdx.x, 0, qfull, q_head_norm, eps, key_new, c, sink, rope, horizon, selected, top_k, step,
                    out);
}

// A token on a cluster of kAttnSplit blocks: a decode step's few tokens fill the GPU, where a block per token waited
// on its keys one tile at a time on a handful of SMs.
__global__ void __launch_bounds__(kAttnThreads) LX_CLUSTER_DIMS(kAttnSplit)
attention_split_kernel(const float* __restrict__ qfull, const bf16* __restrict__ q_head_norm, float eps,
                       const bf16* __restrict__ key_new, lx_m17_cache c, const float* __restrict__ sink,
                       const float* __restrict__ rope, int horizon, const int32_t* __restrict__ selected, int top_k,
                       lx_m17_step step, float* __restrict__ out) {
  lx::pdl_trigger();
  lx::pdl_wait();
  attention_body<kAttnSplit>(blockIdx.x / kAttnSplit, static_cast<int>(lx::cluster_block_rank()), qfull, q_head_norm,
                             eps, key_new, c, sink, rope, horizon, selected, top_k, step, out);
}

// The rings after the step: a token among its sequence's last 128 writes its key to the window ring, and one among the
// last `ring` writes its compress row to the raw ring. The first token of the sequence's last selection group writes
// its indexer query row to the entry.
__global__ void attn_store_kernel(const float* __restrict__ proj, int ld, const bf16* __restrict__ key, lx_m17_cache c,
                                  lx_m17_step step) {
  lx::pdl_trigger();
  lx::pdl_wait();
  const int t = blockIdx.x, tid = threadIdx.x;
  const int seq = step.tok_seq[t], p = step.tok_pos[t];
  const int end = step.start[seq] + (step.cu[seq + 1] - step.cu[seq]);
  const int64_t slot = step.slots[seq];
  if (p >= end - kWindow && tid < kDh)
    static_cast<bf16*>(c.window)[(slot * kWindow + p % kWindow) * kDh + tid] = key[static_cast<int64_t>(t) * kDh + tid];
  if (p >= end - c.ring) {
    float* dst = c.raw + (slot * c.ring + p % c.ring) * c.raw_width;
    const float* src = proj + static_cast<int64_t>(t) * ld + 768;
    for (int i = tid; i < c.raw_width; i += blockDim.x) dst[i] = src[i];
  }
  if (c.entry && p == (end - 1) / 16 * 16) {
    float* dst = c.entry + slot * 1040;
    const float* src = proj + static_cast<int64_t>(t) * ld + 2048;
    for (int i = tid; i < 1040; i += blockDim.x) dst[i] = src[i];
  }
}

// ---- CSA's indexer ---------------------------------------------------------------------------------------------------

constexpr int kStride = 16;      // tokens of a selection group
constexpr int kIdxQ = 2048;      // the indexer query's columns in a projection row: 16 heads of 64, then 16 logits
constexpr int kEntry = 1040;
constexpr int kScoreThreads = 256;
constexpr int kPickThreads = 1024;
constexpr int kMaxTopK = 2048;

// Selection group `row` of the step: its sequence and its first position, or seq = -1 past the last group. A sequence
// of n tokens from `start` has the groups start / 16 .. (start + n - 1) / 16, in order, after those of the sequences
// before it.
__device__ __forceinline__ void index_group(const lx_m17_step& step, int n_seq, int row, int& seq, int& entry) {
  seq = -1;
  entry = 0;
  int base = 0;
  for (int s = 0; s < n_seq; ++s) {
    const int n = step.cu[s + 1] - step.cu[s];
    if (n <= 0) continue;
    const int st = step.start[s];
    const int g = (st + n - 1) / kStride - st / kStride + 1;
    if (row < base + g) {
      seq = s;
      entry = (st / kStride + row - base) * kStride;
      return;
    }
    base += g;
  }
}

// Scores of every block a group may select from, one thread per block: the group's roped query in shared memory, each
// thread ropes its block's key as the reference does (bf16 arithmetic) and sums the 16 heads' ReLUs in order.
__global__ void __launch_bounds__(kScoreThreads) index_score_kernel(const float* __restrict__ proj, int ld,
                                                                    lx_m17_cache c, const float* __restrict__ rope,
                                                                    int top_k, lx_m17_step step, int n_seq,
                                                                    float* __restrict__ scores) {
  lx::pdl_trigger();
  lx::pdl_wait();
  int seq, entry;
  index_group(step, n_seq, blockIdx.x, seq, entry);
  if (seq < 0) return;
  const int st = step.start[seq], t0 = step.cu[seq], end = st + (step.cu[seq + 1] - t0);
  const int nb = min(entry / 4, c.cap);
  if (end <= kBase || nb <= top_k) return;
  __shared__ __align__(16) float q[16 * 64];
  __shared__ float w[16], fk[32], msk;
  const int64_t slot = step.slots[seq];
  const float* src = entry >= st ? proj + static_cast<int64_t>(t0 + entry - st) * ld + kIdxQ : c.entry + slot * kEntry;
  for (int idx = threadIdx.x; idx < 16 * 32; idx += blockDim.x) {
    const int h = idx >> 5, i = idx & 31;
    float f, ms, sn, cs;
    yarn(rope, end, i, f, ms);
    sincosf(static_cast<float>(entry) * f, &sn, &cs);
    cs = round_bf16(cs * ms);
    sn = round_bf16(sn * ms);
    const float x1 = round_bf16(src[h * 64 + i]), x2 = round_bf16(src[h * 64 + 32 + i]);
    q[h * 64 + i] = round_bf16(x1 * cs - x2 * sn);
    q[h * 64 + 32 + i] = round_bf16(x2 * cs + x1 * sn);
  }
  if (threadIdx.x < 16) w[threadIdx.x] = softplus_(round_bf16(src[1024 + threadIdx.x])) * 0.125f;
  if (threadIdx.x < 32) {
    float f, ms;
    yarn(rope, (end + 3) / 4, threadIdx.x, f, ms);
    fk[threadIdx.x] = f;
    if (threadIdx.x == 0) msk = ms;
  }
  __syncthreads();
  float* out = scores + static_cast<int64_t>(blockIdx.x) * c.cap;
  const bf16* keys = static_cast<const bf16*>(c.index) + slot * c.cap * 64;
  for (int b = blockIdx.y * blockDim.x + threadIdx.x; b < nb; b += gridDim.y * blockDim.x) {
    float k[64];
    const uint4* kp = reinterpret_cast<const uint4*>(keys + static_cast<int64_t>(b) * 64);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const uint4 u = kp[v];
      const uint32_t words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        k[8 * v + 2 * j] = __uint_as_float(words[j] << 16);
        k[8 * v + 2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
      }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      float sn, cs;
      sincosf(static_cast<float>(b) * fk[i], &sn, &cs);
      cs = round_bf16(cs * msk);
      sn = round_bf16(sn * msk);
      const float x1 = k[i], x2 = k[32 + i];
      k[i] = round_bf16(round_bf16(x1 * cs) - round_bf16(x2 * sn));
      k[32 + i] = round_bf16(round_bf16(x2 * cs) + round_bf16(x1 * sn));
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 64; i += 4) {
        const float4 qv = *reinterpret_cast<const float4*>(&q[h * 64 + i]);
        d = fmaf(qv.x, k[i], d);
        d = fmaf(qv.y, k[i + 1], d);
        d = fmaf(qv.z, k[i + 2], d);
        d = fmaf(qv.w, k[i + 3], d);
      }
      const float v = d * w[h];
      s += v > 0.0f ? v : 0.0f;
    }
    out[b] = s;
  }
}

// Inclusive prefix sum of v over the block (whole warps), and the block's total.
__device__ __forceinline__ int block_scan(int v, int* warp_tot, int& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) warp_tot[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int y0 = lane < nwarps ? warp_tot[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, y0, o);
      if (lane >= o) y0 += y;
    }
    warp_tot[lane] = y0;
  }
  __syncthreads();
  const int before = warp > 0 ? warp_tot[warp - 1] : 0;
  total = warp_tot[nwarps - 1];
  __syncthreads();
  return before + x;
}

// A group's selection, one block per group: the top_k by a radix select on the scores' bits (non-negative floats order
// as their bits do), the threshold's ties taken from the latest blocks, then the blocks in ascending order, written to
// every token of the group in the step.
__global__ void __launch_bounds__(kPickThreads) index_pick_kernel(lx_m17_cache c, int top_k, lx_m17_step step, int n_seq,
                                                                  const float* __restrict__ scores,
                                                                  int32_t* __restrict__ selected) {
  lx::pdl_trigger();
  lx::pdl_wait();
  __shared__ int list[kMaxTopK];
  __shared__ unsigned hist[256];
  __shared__ int warp_tot[32];
  __shared__ unsigned s_digit, s_above, s_count;
  int seq, entry;
  index_group(step, n_seq, blockIdx.x, seq, entry);
  if (seq < 0) return;
  const int st = step.start[seq], t0 = step.cu[seq], end = st + (step.cu[seq + 1] - t0);
  if (end <= kBase) return;
  const int nb = min(entry / 4, c.cap);
  const int tid = threadIdx.x;
  if (nb <= top_k) {
    for (int i = tid; i < top_k; i += blockDim.x) list[i] = i < nb ? i : -1;
  } else {
    const unsigned* bits = reinterpret_cast<const unsigned*>(scores + static_cast<int64_t>(blockIdx.x) * c.cap);
    unsigned prefix = 0, mask = 0, ties = 0;
    int need = top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
      __syncthreads();
      for (int b = tid; b < nb; b += blockDim.x) {
        const unsigned u = bits[b];
        if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        unsigned cum = 0;
        for (int d = 255; d >= 0; --d) {
          const unsigned n = hist[d];
          if (cum + n >= static_cast<unsigned>(need)) {
            s_digit = static_cast<unsigned>(d);
            s_above = cum;
            s_count = n;
            break;
          }
          cum += n;
        }
      }
      __syncthreads();
      need -= static_cast<int>(s_above);
      prefix |= s_digit << shift;
      mask |= 255u << shift;
      ties = s_count;
      __syncthreads();
    }
    // `prefix` is the top_k-th score; `need` of its `ties` blocks are taken, the latest ones.
    const int skip = static_cast<int>(ties) - need;
    int taken = 0, ties_seen = 0;
    for (int base = 0; base < nb; base += blockDim.x) {
      const int b = base + tid;
      const unsigned u = b < nb ? bits[b] : 0u;
      const bool tie = b < nb && u == prefix;
      int tie_total, sel_total;
      const int tie_incl = block_scan(tie ? 1 : 0, warp_tot, tie_total);
      const bool sel = (b < nb && u > prefix) || (tie && ties_seen + tie_incl > skip);
      const int sel_incl = block_scan(sel ? 1 : 0, warp_tot, sel_total);
      if (sel) list[taken + sel_incl - 1] = b;
      taken += sel_total;
      ties_seen += tie_total;
    }
  }
  __syncthreads();
  const int p_hi = min(entry + kStride, end);
  for (int p = max(entry, st); p < p_hi; ++p) {
    int32_t* row = selected + static_cast<int64_t>(t0 + p - st) * top_k;
    for (int i = tid; i < top_k; i += blockDim.x) row[i] = list[i];
  }
}

// ---- routing -------------------------------------------------------------------------------------------------------

constexpr int kRouteWarps = 8;
constexpr int kMaxSlots = 16;
constexpr int kPerLane = 16;  // E <= 512

// A float's bits in an order where unsigned comparison is the float comparison (scores are never NaN), and back.
__device__ __forceinline__ unsigned route_key(float x) {
  const unsigned u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float route_unkey(unsigned k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// The routing of token t, by one warp. Each pick is the highest score, the lowest index among equals: every lane
// offers its best (a tree over its entries, the lower index kept on a tie), one warp reduction finds the highest key
// and a second the lowest index that holds it, and the lane that holds it hands over the expert's sigmoid. The picks
// sit in registers (the loops run to kMaxSlots), so nothing goes through local memory.
__device__ __forceinline__ void route_token(const float* __restrict__ logits, int ld, const float* __restrict__ bias,
                                            int32_t* __restrict__ ids, float* __restrict__ weights, int t, int E,
                                            int slots, int top_k, int width, float null_bias, int lane) {
  const float* row = logits + static_cast<int64_t>(t) * ld;
  unsigned key[kPerLane];
  float sig[kPerLane];
  // the sigmoids' reciprocals on their fast path, all of them again with the division if one falls outside it
  RcpRange range;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int e = lane + 32 * i;
    if (e < E) {
      const float den = 1.0f + expf(-round_bf16(row[e]));
      range.add(den);
      sig[i] = rcp_fast(den);
    } else {
      sig[i] = 0.0f;
    }
  }
  if (!range.exact()) {
#pragma unroll
    for (int i = 0; i < kPerLane; ++i)
      if (lane + 32 * i < E) sig[i] = sigmoidf_(round_bf16(row[lane + 32 * i]));
  }
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int e = lane + 32 * i;
    key[i] = e < E ? route_key(sig[i] + bias[e]) : route_key(-INFINITY);
  }
  const bool has_null = slots > top_k;
  const float null_sig = has_null ? sigmoidf_(round_bf16(row[E])) : 0.0f;
  int pick[kMaxSlots];
  float pick_score[kMaxSlots], pick_sig[kMaxSlots];
#pragma unroll
  for (int k = 0; k < kMaxSlots; ++k) {
    if (k >= slots) break;
    unsigned bk[kPerLane / 2];
    int bi[kPerLane / 2];
#pragma unroll
    for (int j = 0; j < kPerLane / 2; ++j) {
      const bool hi = key[2 * j + 1] > key[2 * j];
      bk[j] = hi ? key[2 * j + 1] : key[2 * j];
      bi[j] = hi ? 2 * j + 1 : 2 * j;
    }
#pragma unroll
    for (int w = kPerLane / 4; w > 0; w >>= 1)
#pragma unroll
      for (int j = 0; j < w; ++j) {
        const bool hi = bk[2 * j + 1] > bk[2 * j];
        bk[j] = hi ? bk[2 * j + 1] : bk[2 * j];
        bi[j] = hi ? bi[2 * j + 1] : bi[2 * j];
      }
    const unsigned top = __reduce_max_sync(0xffffffffu, bk[0]);
    // the lowest index among the lanes holding the top key, as the highest complement
    const int e = static_cast<int>(~__reduce_max_sync(0xffffffffu, bk[0] == top ? ~static_cast<unsigned>(lane + 32 * bi[0]) : 0u));
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const bool mine = lane + 32 * i == e;
      s = mine ? sig[i] : s;
      key[i] = mine ? 0u : key[i];  // below every key, -INFINITY's included
    }
    pick[k] = e;
    pick_score[k] = route_unkey(top);
    pick_sig[k] = __shfl_sync(0xffffffffu, s, e & 31);
  }
  if (lane == 0) {
    float sum = 0.0f;
    int n_real = 0;
    bool real[kMaxSlots];
#pragma unroll
    for (int k = 0; k < kMaxSlots; ++k) {
      if (k >= slots) break;
      real[k] = !has_null || (pick_score[k] - null_sig) > null_bias;
      if (real[k]) {
        sum += pick_sig[k];
        ++n_real;
      }
    }
    if (has_null) sum += static_cast<float>(slots - n_real) * null_sig;
    sum = fmaxf(sum, 1e-9f);
    // the weights' quotients at once on their fast path where it gives their bits
    bool fast = true;
#pragma unroll
    for (int k = 0; k < kMaxSlots; ++k) {
      if (k >= slots) break;
      fast = fast && (!real[k] || div_exact(pick_sig[k], sum));
    }
    float w[kMaxSlots];
    if (fast) {
#pragma unroll
      for (int k = 0; k < kMaxSlots; ++k) w[k] = k < slots && real[k] ? div_fast(pick_sig[k], sum) : 0.0f;
    } else {
#pragma unroll
      for (int k = 0; k < kMaxSlots; ++k) w[k] = k < slots && real[k] ? pick_sig[k] / sum : 0.0f;
    }
#pragma unroll
    for (int k = 0; k < kMaxSlots; ++k) {
      if (k >= slots) break;
      ids[static_cast<int64_t>(t) * width + k] = real[k] ? pick[k] : -1;
      weights[static_cast<int64_t>(t) * width + k] = w[k];
    }
    for (int k = slots; k < width; ++k) {
      ids[static_cast<int64_t>(t) * width + k] = -1;
      weights[static_cast<int64_t>(t) * width + k] = 0.0f;
    }
  }
}

// One warp per token.
__global__ void route_kernel(const float* __restrict__ logits, int ld, const float* __restrict__ bias,
                             int32_t* __restrict__ ids, float* __restrict__ weights, int T, int E, int slots,
                             int top_k, int width, float null_bias) {
  lx::pdl_trigger();
  lx::pdl_wait();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = blockIdx.x * kRouteWarps + warp;
  if (t >= T) return;
  route_token(logits, ld, bias, ids, weights, t, E, slots, top_k, width, null_bias, lane);
}

// lx_m17_route_norm: the routing's blocks (a warp per token, the first kRouteWarps warps of each) and then one block per
// token for the latent's RMSNorm, every thread one value as lx_rmsnorm's kernel takes a row of L <= kNormThreads, so
// both outputs keep the bits of the two calls.
constexpr int kNormThreads = 512;

__global__ void __launch_bounds__(kNormThreads) route_norm_kernel(
    const float* __restrict__ logits, int ld, const float* __restrict__ bias, int32_t* __restrict__ ids,
    float* __restrict__ weights, int T, int E, int slots, int top_k, int width, float null_bias,
    const float* __restrict__ lat, const bf16* __restrict__ norm_w, float eps, bf16* __restrict__ latent, int L,
    int route_blocks) {
  lx::pdl_trigger();
  const int tid = threadIdx.x;
  if (static_cast<int>(blockIdx.x) < route_blocks) {
    lx::pdl_wait();
    const int warp = tid >> 5;
    const int t = blockIdx.x * kRouteWarps + warp;
    if (warp >= kRouteWarps || t >= T) return;
    route_token(logits, ld, bias, ids, weights, t, E, slots, top_k, width, null_bias, tid & 31);
    return;
  }
  const int t = blockIdx.x - route_blocks;
  const float w0 = tid < L ? __bfloat162float(norm_w[tid]) : 0.0f;
  lx::pdl_wait();
  __shared__ float scratch[32];
  const float v = tid < L ? lat[static_cast<int64_t>(t) * L + tid] : 0.0f;
  const float scale = rsqrtf(lx::block_sum(tid < L ? v * v : 0.0f, scratch) / L + eps);
  if (tid < L) latent[static_cast<int64_t>(t) * L + tid] = __float2bfloat16_rn(v * scale * w0);
}

// ---- the n-gram gate -----------------------------------------------------------------------------------------------

template <typename HT>
__global__ void engram_kernel(void* h, const float* __restrict__ kv, int ld_kv, const bf16* __restrict__ qw,
                              const bf16* __restrict__ kw, float eps, int D) {
  lx::pdl_trigger();
  lx::pdl_wait();
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  HT* hr = static_cast<HT*>(h) + static_cast<int64_t>(t) * D;
  const float* kr = kv + static_cast<int64_t>(t) * ld_kv;
  float sh = 0.0f, sk = 0.0f;
  for (int c = tid; c < D; c += blockDim.x) {
    const float a = lx::to_f32(hr[c]), b = kr[c];
    sh = fmaf(a, a, sh);
    sk = fmaf(b, b, sk);
  }
  sh = lx::block_sum(sh, red);
  sk = lx::block_sum(sk, red);
  const float rh = rsqrtf(sh / D + eps), rk = rsqrtf(sk / D + eps);
  float dot = 0.0f;
  for (int c = tid; c < D; c += blockDim.x)
    dot = fmaf(lx::to_f32(hr[c]) * rh * __bfloat162float(qw[c]), kr[c] * rk * __bfloat162float(kw[c]), dot);
  dot = lx::block_sum(dot, red);
  const float alpha = sigmoidf_(dot * rsqrtf(static_cast<float>(D)));
  for (int c = tid; c < D; c += blockDim.x) hr[c] = lx::from_f32<HT>(fmaf(alpha, kr[D + c], lx::to_f32(hr[c])));
}

int status() { return static_cast<int>(cudaGetLastError()); }

}  // namespace

extern "C" int lx_m17_mhc_read(float* streams, const float* proj, int ld_proj, const float* base, const float* alpha,
                               int iters, const void* norm_w, float eps, void* h, lx_dtype h_dtype, float* write_out,
                               float scale, int T, int D, void* stream) {
  if (T <= 0) return 0;
  if (D > kMhcThreads * kMhcCols || !streams || !proj || !base || !alpha || !norm_w || !h || !write_out)
    return static_cast<int>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  const auto* nw = static_cast<const bf16*>(norm_w);
  if (h_dtype == LX_BF16)
    lx::launch_pdl(mhc_read_kernel<bf16>, dim3(T), dim3(kMhcThreads), 0, s, streams, proj, ld_proj, base, alpha, iters,
                   nw, eps, h, write_out, scale, D);
  else
    lx::launch_pdl(mhc_read_kernel<float>, dim3(T), dim3(kMhcThreads), 0, s, streams, proj, ld_proj, base, alpha, iters,
                   nw, eps, h, write_out, scale, D);
  return status();
}

extern "C" int lx_m17_mhc_write(float* streams, const float* write, const float* update, float* save, const float* gate,
                                const float* src, int T, int D, void* stream) {
  if (T <= 0) return 0;
  if (!streams || !write || !update || (gate && !src)) return static_cast<int>(cudaErrorInvalidValue);
  lx::launch_pdl(mhc_write_kernel, dim3((D + 255) / 256, T), dim3(256), 0, static_cast<cudaStream_t>(stream), streams,
                 write, update, save, gate, src, D);
  return status();
}

extern "C" int lx_m17_connect(float* streams, const lx_m17_connect_args* args, int T, int D, void* stream) {
  if (lx_arch() < lx::kClusterArch || D <= 0 || D > kConnCluster * kConnMaxThreads)
    return static_cast<int>(LX_ERR_NOT_SUPPORTED);
  if (T <= 0) return 0;
  const lx_m17_connect_args& a = *args;
  if (!streams || !a.controller || !a.base || !a.alpha || !a.norm_w || !a.h || !a.write_out ||
      (a.write && !a.update) || (a.gate && !a.src))
    return static_cast<int>(cudaErrorInvalidValue);
  const int W = (D + kConnCluster - 1) / kConnCluster;
  lx::launch_pdl(connect_kernel, dim3(T * kConnCluster), dim3((W + 31) / 32 * 32), 0, static_cast<cudaStream_t>(stream),
                 streams, a, D, W);
  return status();
}

extern "C" int lx_m17_final(const float* streams, const float* gate, const float* exit, float* out, int T, int D,
                            void* stream) {
  if (T <= 0) return 0;
  if (!streams || !out || (gate && !exit)) return static_cast<int>(cudaErrorInvalidValue);
  lx::launch_pdl(final_kernel, dim3((D + 255) / 256, T), dim3(256), 0, static_cast<cudaStream_t>(stream), streams, gate,
                 exit, out, D);
  return status();
}

extern "C" int lx_m17_mamba3(const float* zx, int ld_zx, const float* ctrl, int ld_ctrl, const lx_m17_mamba* params,
                             float* angle, float* ssm, float* k, float* v, const lx_m17_step* step, int n_seq,
                             void* out, lx_dtype out_dtype, int H, float eps, void* stream) {
  if (n_seq <= 0) return 0;
  if (!zx || !ctrl || !params || !angle || !ssm || !k || !v || !step || !out || H <= 0 ||
      ld_ctrl < 2 * kN + 3 * H + kR || ld_zx < 2 * H * kP)
    return static_cast<int>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  // The pipelined scan takes the sequences of kScanMin tokens or more and the serial kernel the others; the second waits
  // for the first (every block of both waits before it exits), so the launch after them sees both.
  const auto scan = out_dtype == LX_BF16 ? mamba3_kernel<bf16> : mamba3_kernel<float>;
  const auto serial = out_dtype == LX_BF16 ? mamba3_serial_kernel<bf16> : mamba3_serial_kernel<float>;
  lx::launch_pdl(scan, dim3(H, n_seq), dim3(kScanThreads), 0, s, zx, ld_zx, ctrl, ld_ctrl, *params, angle, ssm, k, v,
                 *step, out, H, eps);
  lx::launch_pdl(serial, dim3(H, n_seq), dim3(kMambaThreads), 0, s, zx, ld_zx, ctrl, ld_ctrl, *params, angle, ssm, k, v,
                 *step, out, H, eps);
  return status();
}

extern "C" int lx_m17_mamba3_decode(const float* zx, int ld_zx, const float* ctrl, int ld_ctrl,
                                    const lx_m17_mamba* params, float* angle, float* ssm, float* k, float* v,
                                    const lx_m17_step* step, int n_seq, void* out, lx_dtype out_dtype, int H, float eps,
                                    void* stream) {
  if (n_seq <= 0) return 0;
  if (!zx || !ctrl || !params || !angle || !ssm || !k || !v || !step || !out || H <= 0 ||
      ld_ctrl < 2 * kN + 3 * H + kR || ld_zx < 2 * H * kP)
    return static_cast<int>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  if (out_dtype == LX_BF16)
    lx::launch_pdl(mamba3_decode_kernel<bf16>, dim3(H, n_seq), dim3(kMambaThreads), 0, s, zx, ld_zx, ctrl, ld_ctrl,
                   *params, angle, ssm, k, v, *step, out, H, eps);
  else
    lx::launch_pdl(mamba3_decode_kernel<float>, dim3(H, n_seq), dim3(kMambaThreads), 0, s, zx, ld_zx, ctrl, ld_ctrl,
                   *params, angle, ssm, k, v, *step, out, H, eps);
  return status();
}

extern "C" int lx_m17_attn_prep(const float* proj, int ld, const void* q_norm, const void* kv_norm, float eps,
                                void* q_lat, void* key, int T, void* stream) {
  if (T <= 0) return 0;
  if (!proj || ld < 768 || !q_norm || !kv_norm || !q_lat || !key) return static_cast<int>(cudaErrorInvalidValue);
  lx::launch_pdl(attn_prep_kernel, dim3(T), dim3(256), 0, static_cast<cudaStream_t>(stream), proj, ld,
                 static_cast<const bf16*>(q_norm), static_cast<const bf16*>(kv_norm), eps, static_cast<bf16*>(q_lat),
                 static_cast<bf16*>(key));
  return status();
}

extern "C" int lx_m17_attn_pool(const float* proj, int ld, const lx_m17_cache* cache, const lx_m17_step* step, int n_seq,
                                int max_blocks, float eps, void* stream) {
  if (n_seq <= 0 || max_blocks <= 0) return 0;
  if (!proj || !cache || !step || (cache->ratio != 128 && cache->ratio != 4)) return static_cast<int>(cudaErrorInvalidValue);
  lx::launch_pdl(attn_pool_kernel, dim3(n_seq, max_blocks), dim3(256), 0, static_cast<cudaStream_t>(stream), proj, ld,
                 *cache, *step, eps);
  return status();
}

extern "C" int lx_m17_attention(const float* qfull, const void* q_head_norm, float eps, const void* key,
                                const lx_m17_cache* cache, const float* sink, const float* rope, int horizon,
                                const int32_t* selected, int top_k, const lx_m17_step* step, float* out, int T,
                                void* stream) {
  if (T <= 0) return 0;
  if (!qfull || !q_head_norm || !key || !cache || !sink || !rope || !step || !out)
    return static_cast<int>(cudaErrorInvalidValue);
  // A cluster per token where the GPU has clusters and the step has fewer tokens than the GPU holds blocks of the
  // kernel at once (decode): there a block per token leaves SMs idle. A prefill step fills the GPU a block per token,
  // which is about 9% faster at 512 tokens than the cluster's merge. Batch-invariant runs (lx::batch_invariant) take
  // the cluster at every step, so a token's bits do not depend on its step; LX_M17_ATTN_SPLIT=0 keeps a block per token.
  static const int resident = [] {
    int dev = 0, sms = 0, threads = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    return std::max(1, sms) * std::max(1, threads / kAttnThreads);
  }();
  const bool split = lx_arch() >= lx::kClusterArch && !lx::pdl_env_off("LX_M17_ATTN_SPLIT") &&
                     (T < resident || lx::batch_invariant());
  if (split)
    lx::launch_pdl(attention_split_kernel, dim3(T * kAttnSplit), dim3(kAttnThreads), 0, static_cast<cudaStream_t>(stream),
                   qfull, static_cast<const bf16*>(q_head_norm), eps, static_cast<const bf16*>(key), *cache, sink, rope,
                   horizon, selected, top_k, *step, out);
  else
    lx::launch_pdl(attention_kernel, dim3(T), dim3(kAttnThreads), 0, static_cast<cudaStream_t>(stream), qfull,
                   static_cast<const bf16*>(q_head_norm), eps, static_cast<const bf16*>(key), *cache, sink, rope,
                   horizon, selected, top_k, *step, out);
  return status();
}

extern "C" int lx_m17_attn_store(const float* proj, int ld, const void* key, const lx_m17_cache* cache,
                                 const lx_m17_step* step, int T, void* stream) {
  if (T <= 0) return 0;
  if (!proj || !key || !cache || !step) return static_cast<int>(cudaErrorInvalidValue);
  lx::launch_pdl(attn_store_kernel, dim3(T), dim3(256), 0, static_cast<cudaStream_t>(stream), proj, ld,
                 static_cast<const bf16*>(key), *cache, *step);
  return status();
}

extern "C" int lx_m17_index_select(const float* proj, int ld, const lx_m17_cache* cache, const float* rope, int top_k,
                                   const lx_m17_step* step, int n_seq, int32_t* selected, float* scores, int T,
                                   void* stream) {
  if (T <= 0 || n_seq <= 0) return 0;
  if (!proj || ld < kIdxQ + kEntry || !cache || cache->ratio != 4 || !cache->index || !cache->entry || !rope || !step ||
      !selected || !scores || top_k < 1 || top_k > kMaxTopK)
    return static_cast<int>(cudaErrorInvalidValue);
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 64;
  }
  auto s = static_cast<cudaStream_t>(stream);
  // Groups of a step: T / 16 + 2 per sequence bounds them. The blocks of a group are scored by `ys` blocks, enough
  // together to fill the GPU when the step has few groups (decode).
  const int rows = T / kStride + 2 * n_seq;
  const int chunks = (cache->cap + kScoreThreads - 1) / kScoreThreads;
  const int ys = std::max(1, std::min(chunks, (4 * sms + rows - 1) / rows));
  lx::launch_pdl(index_score_kernel, dim3(rows, ys), dim3(kScoreThreads), 0, s, proj, ld, *cache, rope, top_k, *step,
                 n_seq, scores);
  lx::launch_pdl(index_pick_kernel, dim3(rows), dim3(kPickThreads), 0, s, *cache, top_k, *step, n_seq,
                 static_cast<const float*>(scores), selected);
  return status();
}

extern "C" int lx_m17_route(const float* logits, int ld, const float* bias, int32_t* ids, float* weights, int T, int E,
                            int slots, int top_k, int width, float null_bias, void* stream) {
  if (T <= 0) return 0;
  if (!logits || !bias || !ids || !weights || E <= 0 || E > 32 * kPerLane || slots < top_k || width < slots ||
      width > kMaxSlots || top_k < 1 || ld < E + (slots > top_k ? 1 : 0))
    return static_cast<int>(cudaErrorInvalidValue);
  lx::launch_pdl(route_kernel, dim3((T + kRouteWarps - 1) / kRouteWarps), dim3(kRouteWarps * 32), 0,
                 static_cast<cudaStream_t>(stream), logits, ld, bias, ids, weights, T, E, slots, top_k, width, null_bias);
  return status();
}

extern "C" int lx_m17_route_norm(const float* logits, int ld, const float* bias, int32_t* ids, float* weights, int T,
                                 int E, int slots, int top_k, int width, float null_bias, const float* lat,
                                 const void* norm_w, float eps, void* latent, int L, void* stream) {
  // the thread count lx_rmsnorm gives a row of L, which its sum order depends on
  if ((L + 31) / 32 * 32 != kNormThreads) return static_cast<int>(LX_ERR_NOT_SUPPORTED);
  if (T <= 0) return 0;
  if (!logits || !bias || !ids || !weights || E <= 0 || E > 32 * kPerLane || slots < top_k || width < slots ||
      width > kMaxSlots || top_k < 1 || ld < E + (slots > top_k ? 1 : 0) || !lat || !norm_w || !latent || L <= 0 ||
      L > kNormThreads)
    return static_cast<int>(cudaErrorInvalidValue);
  const int route_blocks = (T + kRouteWarps - 1) / kRouteWarps;
  lx::launch_pdl(route_norm_kernel, dim3(route_blocks + T), dim3(kNormThreads), 0, static_cast<cudaStream_t>(stream),
                 logits, ld, bias, ids, weights, T, E, slots, top_k, width, null_bias, lat,
                 static_cast<const bf16*>(norm_w), eps, static_cast<bf16*>(latent), L, route_blocks);
  return status();
}

extern "C" int lx_m17_engram(void* h, lx_dtype h_dtype, const float* kv, int ld_kv, const void* qw, const void* kw,
                             float eps, int T, int D, void* stream) {
  if (T <= 0) return 0;
  if (!h || !kv || !qw || !kw || ld_kv < 2 * D) return static_cast<int>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  if (h_dtype == LX_BF16)
    lx::launch_pdl(engram_kernel<bf16>, dim3(T), dim3(256), 0, s, h, kv, ld_kv, static_cast<const bf16*>(qw),
                   static_cast<const bf16*>(kw), eps, D);
  else
    lx::launch_pdl(engram_kernel<float>, dim3(T), dim3(256), 0, s, h, kv, ld_kv, static_cast<const bf16*>(qw),
                   static_cast<const bf16*>(kw), eps, D);
  return status();
}
