// The vision tower's own kernels (kernels.h, "The vision tower"): LayerNorm, GELU, and the attention within each image
// tile. The tower's products are lx_gemm_w's.
//
// The attention is FlashAttention-2 on mma.sync, attention_tc.cu's kernel without the cache and the causal mask: a CTA
// takes 128 query rows of one tile and one head, 16 per warp, and walks the tile's keys 64 at a time. The head is
// 72 wide, which is not a whole number of k16 steps, so it is padded to 80 in shared memory and in the q fragments,
// the pad zero. A key or value row is 9 chunks of 16 bytes (10 with the pad), laid out 11 chunks apart: an odd
// stride puts the eight rows an ldmatrix reads in eight bank groups without a swizzle.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include "cuda/common.cuh"
#include "cuda/kernels.h"
#include "cuda/mma.cuh"

namespace {

using bf16 = __nv_bfloat16;
namespace mma = lx::mma;

// ---- LayerNorm ---------------------------------------------------------------------------------

// One block per row; the row's values stay in registers between the two reductions (dim <= 4 * blockDim).
template <typename TIn, typename TOut>
__global__ void layernorm_kernel(const TIn* x, const bf16* __restrict__ w, const bf16* __restrict__ b, TOut* y, int dim,
                                 float eps) {
  lx::pdl_trigger();
  lx::pdl_wait();
  __shared__ float scratch[32];
  const TIn* row = x + static_cast<int64_t>(blockIdx.x) * dim;
  TOut* out = y + static_cast<int64_t>(blockIdx.x) * dim;
  float v[4];
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = threadIdx.x + k * blockDim.x;
    v[k] = i < dim ? lx::to_f32(row[i]) : 0.0f;
    sum += v[k];
  }
  const float mean = lx::block_sum(sum, scratch) / dim;
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = threadIdx.x + k * blockDim.x;
    const float d = i < dim ? v[k] - mean : 0.0f;
    sq += d * d;
  }
  const float rstd = rsqrtf(lx::block_sum(sq, scratch) / dim + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = threadIdx.x + k * blockDim.x;
    if (i < dim) out[i] = lx::from_f32<TOut>((v[k] - mean) * rstd * __bfloat162float(w[i]) + __bfloat162float(b[i]));
  }
}

// ---- GELU --------------------------------------------------------------------------------------

__device__ __forceinline__ float gelu(float x, int approximate) {
  if (approximate) {
    constexpr float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
    return 0.5f * x * (1.0f + tanhf(kBeta * (x + 0.044715f * x * x * x)));
  }
  return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

template <typename TIn, typename TOut>
__global__ void gelu_kernel(const TIn* x, int ld_x, TOut* y, int ld_y, int rows, int cols, int approximate) {
  lx::pdl_trigger();
  lx::pdl_wait();
  const int64_t n = static_cast<int64_t>(rows) * cols;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t r = i / cols, c = i % cols;
    y[r * ld_y + c] = lx::from_f32<TOut>(gelu(lx::to_f32(x[r * ld_x + c]), approximate));
  }
}

// ---- attention within each tile ----------------------------------------------------------------

constexpr int kThreads = 256;  // 8 warps
constexpr int kRows = 128;     // query rows per CTA, 16 per warp
constexpr int kBK = 64;        // keys per tile of the loop
constexpr int kDh = 72;        // the head
constexpr int kDp = 80;        // the head padded to whole k16 steps
constexpr int kChunks = kDh / 8;   // 16-byte chunks a row carries
constexpr int kStride = 11;        // chunks between rows in shared memory (odd: no bank conflicts)
constexpr int kTileBytes = kBK * kStride * 16;
constexpr int kStageBytes = 2 * kTileBytes;  // K then V
constexpr int kSmem = 2 * kStageBytes;       // two stages: 45,056 bytes

__device__ __forceinline__ uint32_t toff(int r, int c) { return static_cast<uint32_t>((r * kStride + c) * 16); }

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__global__ void __launch_bounds__(kThreads, 2)
    vision_attention_kernel(const bf16* qkv, int ld_qkv, const int32_t* __restrict__ cu, int n_tiles, bf16* out, int H,
                            float scale_log2) {
  lx::pdl_trigger();
  constexpr int kKS = kDp / 16;  // k16 steps over the padded head
  constexpr int kND = kDp / 8;   // n8 tiles of the output
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t s0 = mma::smem_addr(smem);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int fr = lane >> 2, fq = lane & 3;
  const int b_r = (lane & 7) + (lane >> 4) * 8, b_c = (lane >> 3) & 1;  // K: ldmatrix lanes
  const int v_r = (lane & 7) + ((lane >> 3) & 1) * 8, v_c = lane >> 4;  // V: ldmatrix.trans lanes
  // The pad chunks (head dims 72 .. 79, and the stride's spare chunk) are zero in both stages, once: the copies never
  // write them.
  for (int i = tid; i < 2 * 2 * kBK; i += kThreads) {
    uint4* row = reinterpret_cast<uint4*>(smem + (i / kBK) * kTileBytes + (i % kBK) * kStride * 16);
    row[kChunks] = make_uint4(0, 0, 0, 0);
    row[kChunks + 1] = make_uint4(0, 0, 0, 0);
  }
  lx::pdl_wait();

  int total = 0;
  for (int t = 0; t < n_tiles; ++t) total += (cu[t + 1] - cu[t] + kRows - 1) / kRows * H;
  const int64_t ld = ld_qkv, HD = static_cast<int64_t>(H) * kDh;

  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    int t = 0, rest = item;
    for (; t < n_tiles; ++t) {
      const int k = (cu[t + 1] - cu[t] + kRows - 1) / kRows * H;
      if (rest < k) break;
      rest -= k;
    }
    const int n = cu[t + 1] - cu[t];
    const int h = rest % H, j0 = rest / H * kRows;
    const int r0 = cu[t];  // the tile's first row
    const int nq = min(kRows, n - j0);
    const int n_kt = (n + kBK - 1) / kBK;
    const bf16* kbase = qkv + static_cast<int64_t>(r0) * ld + HD + h * kDh;
    const bf16* vbase = kbase + HD;

    // ---- this thread's two query rows (fr and fr + 8 of the warp's 16) as A fragments ----
    int qi[2];
    bool live[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      qi[i] = warp * 16 + fr + 8 * i;
      live[i] = qi[i] < nq;
    }
    uint32_t qa[kKS][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const bf16* q = qkv + static_cast<int64_t>(r0 + j0 + min(qi[i], nq - 1)) * ld + h * kDh;
#pragma unroll
      for (int kk = 0; kk < kKS; ++kk)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int d = 16 * kk + 8 * j + 2 * fq;
          qa[kk][i + 2 * j] = d < kDh && live[i] ? *reinterpret_cast<const uint32_t*>(q + d) : 0u;
        }
    }

    float o[kND][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int d = 0; d < kND; ++d)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[d][e] = 0.f;

    // Keys at or past n are zero-filled: masked out, and zero values keep 0 * garbage out of P V.
    auto stage = [&](int kt, int st) {
      const uint32_t sk = s0 + st * kStageBytes, sv = sk + kTileBytes;
      for (int c = tid; c < kBK * kChunks; c += kThreads) {
        const int r = c / kChunks, ch = c % kChunks;
        const int p = kt * kBK + r;
        const bool ok = p < n;
        const int64_t at = static_cast<int64_t>(ok ? p : 0) * ld + ch * 8;
        mma::cp_async16(sk + toff(r, ch), kbase + at, ok);
        mma::cp_async16(sv + toff(r, ch), vbase + at, ok);
      }
    };

    stage(0, 0);
    mma::cp_async_commit();
    for (int kt = 0; kt < n_kt; ++kt) {
      if (kt + 1 < n_kt) stage(kt + 1, (kt + 1) & 1);
      mma::cp_async_commit();
      mma::cp_async_wait<1>();
      __syncthreads();
      const uint32_t sk = s0 + (kt & 1) * kStageBytes, sv = sk + kTileBytes;

      // ---- S = q k^T over the tile's 64 keys (8 n8 tiles) ----
      float sc[8][4];
#pragma unroll
      for (int nn = 0; nn < 8; ++nn)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nn][e] = 0.f;
#pragma unroll
      for (int kk = 0; kk < kKS; ++kk)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t kb[4];
          mma::ldmatrix_x4(kb, sk + toff(j * 16 + b_r, 2 * kk + b_c));
          mma::mma_bf16(sc[2 * j], qa[kk], kb[0], kb[1]);
          mma::mma_bf16(sc[2 * j + 1], qa[kk], kb[2], kb[3]);
        }
      const int kb0 = kt * kBK;
      const bool tail = kb0 + kBK > n;
#pragma unroll
      for (int nn = 0; nn < 8; ++nn)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          sc[nn][e] *= scale_log2;
          if (tail && kb0 + nn * 8 + 2 * fq + (e & 1) >= n) sc[nn][e] = -INFINITY;
        }

      // ---- online softmax; P rounded to bf16 as the A operand of P V ----
      uint32_t pa[4][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float mx = -INFINITY;
#pragma unroll
        for (int nn = 0; nn < 8; ++nn) mx = fmaxf(mx, fmaxf(sc[nn][2 * i], sc[nn][2 * i + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m[i], mx);  // finite: key 0 is in every tile's first block
        const float corr = ex2(m[i] - mn);
        m[i] = mn;
        l[i] *= corr;
#pragma unroll
        for (int d = 0; d < kND; ++d) {
          o[d][2 * i] *= corr;
          o[d][2 * i + 1] *= corr;
        }
#pragma unroll
        for (int nn = 0; nn < 8; ++nn) {
          const uint32_t p = mma::pack_bf16(ex2(sc[nn][2 * i] - mn), ex2(sc[nn][2 * i + 1] - mn));
          l[i] += bf16_lo(p) + bf16_hi(p);
          pa[nn >> 1][i + 2 * (nn & 1)] = p;  // C layout of n8 tiles 2c, 2c + 1 is the A layout of k16 step c
        }
      }

      // ---- O += P V ----
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int jd = 0; jd < kND / 2; ++jd) {
          uint32_t vb[4];
          mma::ldmatrix_x4_trans(vb, sv + toff(c * 16 + v_r, 2 * jd + v_c));
          mma::mma_bf16(o[2 * jd], pa[c], vb[0], vb[1]);
          mma::mma_bf16(o[2 * jd + 1], pa[c], vb[2], vb[3]);
        }
      __syncthreads();  // every warp is done with this stage before the next issue overwrites it
    }
    mma::cp_async_wait<0>();

    // ---- out = O / l, the head's 72 dims ----
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float li = l[i];
      li += __shfl_xor_sync(0xffffffffu, li, 1);
      li += __shfl_xor_sync(0xffffffffu, li, 2);
      if (!live[i]) continue;
      const float inv = 1.0f / li;
      bf16* dst = out + static_cast<int64_t>(r0 + j0 + qi[i]) * HD + h * kDh + 2 * fq;
#pragma unroll
      for (int d = 0; d < kDh / 8; ++d)
        *reinterpret_cast<uint32_t*>(dst + 8 * d) = mma::pack_bf16(o[d][2 * i] * inv, o[d][2 * i + 1] * inv);
    }
  }
}

}  // namespace

extern "C" {

int lx_layernorm(const void* x, lx_dtype x_dtype, const void* w, const void* b, void* y, lx_dtype y_dtype, int rows,
                 int dim, float eps, void* stream) {
  if (rows <= 0) return 0;
  if (dim <= 0 || dim > 4096 || !w || !b) return static_cast<int>(cudaErrorInvalidValue);
  // Enough threads that a row is at most 4 values each.
  const int threads = std::min(1024, std::max(32, ((dim + 3) / 4 + 31) / 32 * 32));
  auto s = static_cast<cudaStream_t>(stream);
  LX_DISPATCH_DTYPE(x_dtype, TIn, LX_DISPATCH_DTYPE(y_dtype, TOut,
    lx::launch_pdl(layernorm_kernel<TIn, TOut>, rows, threads, 0, s, static_cast<const TIn*>(x), static_cast<const bf16*>(w), static_cast<const bf16*>(b), static_cast<TOut*>(y), dim, eps)))
  return lx::launch_status();
}

int lx_gelu(const void* x, lx_dtype x_dtype, int ld_x, void* y, lx_dtype y_dtype, int ld_y, int rows, int cols,
            int approximate, void* stream) {
  if (rows <= 0 || cols <= 0) return 0;
  if (ld_x < cols || ld_y < cols) return static_cast<int>(cudaErrorInvalidValue);
  const int64_t n = static_cast<int64_t>(rows) * cols;
  const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 8192));
  auto s = static_cast<cudaStream_t>(stream);
  LX_DISPATCH_DTYPE(x_dtype, TIn, LX_DISPATCH_DTYPE(y_dtype, TOut,
    lx::launch_pdl(gelu_kernel<TIn, TOut>, blocks, 256, 0, s, static_cast<const TIn*>(x), ld_x, static_cast<TOut*>(y), ld_y, rows, cols, approximate)))
  return lx::launch_status();
}

int lx_vision_attention(const void* qkv, int ld_qkv, const int32_t* cu_seqlens, int n_tiles, int max_len, void* out,
                        int H, int Dh, float scale, void* stream) {
  if (n_tiles <= 0 || max_len <= 0) return 0;
  if (Dh != kDh) return LX_ERR_NOT_SUPPORTED;
  // Rows 16-byte aligned: every head starts on a chunk.
  if (H <= 0 || ld_qkv < 3 * H * Dh || ld_qkv % 8 != 0 || (reinterpret_cast<uintptr_t>(qkv) & 15) != 0)
    return static_cast<int>(cudaErrorInvalidValue);
  static const int sms = [] {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n;
  }();
  // As many CTAs as there are items, up to two per SM (the items are counted from cu_seqlens on the device; max_len
  // bounds them from the host).
  const int64_t items = static_cast<int64_t>(n_tiles) * ((max_len + kRows - 1) / kRows) * H;
  const int grid = static_cast<int>(std::min<int64_t>(items, 2 * sms));
  lx::launch_pdl(vision_attention_kernel, grid, kThreads, kSmem, static_cast<cudaStream_t>(stream),
                 static_cast<const bf16*>(qkv), ld_qkv, cu_seqlens, n_tiles, static_cast<bf16*>(out), H,
                 scale * 1.4426950408889634f);
  return lx::launch_status();
}

}  // extern "C"
