// Lossless compressed BF16 (kernels.h, "Lossless BF16"; layout in bf16x.cuh): the encoder, a decoder,
// the decode GEMV and the decode experts.
//
// Decode is bound by weight bytes, and this format moves 12.1 to 12.3 bits a weight instead of 16 while
// reproducing every bf16 bit, so a product is faster by the byte ratio with nothing changed in its
// result. The kernels are built to be bit-identical to the bf16 kernels they replace, not merely close:
//   lx_gemv_bf16x          lx_gemv's order on bf16 weights (gemv.cu): the same lane-to-k mapping
//                          (8 values a lane, 256 a warp step), the same split-K S (taken from
//                          gemv.cu, gemv_class.cuh), the same partial combine and warp reduction, so y
//                          matches it bit for bit. Rows per warp, ring depth and loop form are this
//                          file's own picks: they move no sum.
//   lx_moe_experts_bf16x   the per-lane chunking and expression of lx_moe_experts (moe.cu), so out
//                          matches it bit for bit.
// A model that swaps every bf16 decode product for these produces the same logits to the last bit.
//
// A warp step covers two 128-value blocks: lanes 0 to 15 read the first, 16 to 31 the second, each
// lane its 8 sign-mantissa bytes and the one code word holding its 8 codes: 12 bytes a lane-row per
// step where gemv.cu loads 16, for the same 8 values. The base exponent of each block is a byte load issued with the
// step's data, and a row's patches are read once, from its header, before the first step, so no load
// depends on another inside the loop; the weight stream stays the limit.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cub/block/block_scan.cuh>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "cuda/bf16x.cuh"
#include "cuda/common.cuh"
#include "cuda/gemv_class.cuh"
#include "cuda/kernels.h"
#include "cuda/tunable.h"

namespace {

using bf16 = __nv_bfloat16;
namespace fx = lx::bf16x;

constexpr int kThreads = 256;  // 8 warps per block
constexpr int kWarps = kThreads / 32;
constexpr int kMaxM = 8;
constexpr int kSmallK = 256;  // gemv.cu: rows this short take the scalar kernel

// ---- shared pieces ---------------------------------------------------------------------------

// The bf16 bits of value k of a row, one value at a time (the scalar paths). `pc` is the row's
// patch cursor, positioned at or before k; scalar readers walk k upwards.
__device__ __forceinline__ uint32_t value_bits(const uint8_t* row, int K, int k, fx::Patches& pc) {
  const uint8_t* blk = row + fx::header_bytes(K) + (k >> 7) * fx::kBlockBytes;
  const int off = k & 127;
  const uint32_t sm = blk[off];
  const uint32_t cb = blk[fx::kCodes + 4 * (off >> 3) + (off & 3)];
  const uint32_t code = (off & 4) ? cb >> 4 : cb & 15u;
  uint32_t e = (row[fx::base_offset(K) + (k >> 7)] - code) & 0xffu;
  while (pc.pos() < static_cast<uint32_t>(k)) pc.advance();
  if (pc.pos() == static_cast<uint32_t>(k)) e = pc.next & 0xffu;
  return ((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7fu);
}

__device__ __forceinline__ float bits_f32(uint32_t b) { return __uint_as_float(b << 16); }

// gemv.cu's input loads and output store, so x and y are handled identically.
__device__ __forceinline__ void decode4(uint2 v, float* f) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xffff0000u);
}

template <typename TX>
__device__ __forceinline__ void load_x4(const TX* p, float* f) {
  if constexpr (std::is_same_v<TX, float>) {
    const float4 t = __ldg(reinterpret_cast<const float4*>(p));
    f[0] = t.x;
    f[1] = t.y;
    f[2] = t.z;
    f[3] = t.w;
  } else {
    decode4(__ldg(reinterpret_cast<const uint2*>(p)), f);
  }
}

__device__ __forceinline__ float bias_at(const void* bias, bool bias_bf16, int64_t n) {
  if (bias == nullptr) return 0.0f;
  return bias_bf16 ? lx::to_f32(static_cast<const bf16*>(bias)[n]) : static_cast<const float*>(bias)[n];
}

__device__ __forceinline__ void store_y(void* y, bool y_bf16, int64_t idx, float t, float alpha, float beta) {
  float v = alpha * t;
  if (beta != 0.0f) {
    const float old = y_bf16 ? lx::to_f32(static_cast<const bf16*>(y)[idx]) : static_cast<const float*>(y)[idx];
    v = fmaf(beta, old, v);
  }
  if (y_bf16) static_cast<bf16*>(y)[idx] = lx::from_f32<bf16>(v);
  else static_cast<float*>(y)[idx] = v;
}

cudaLaunchConfig_t pdl_config(unsigned blocks, int threads, cudaStream_t stream, cudaLaunchAttribute& attr) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = lx::pdl_old_on() ? 1 : 0;  // programmatic launch exists on sm_90 and up
  return cfg;
}

// ---- encoder ---------------------------------------------------------------------------------
// Three passes, one warp per row: (1) each block's base and the row's patch count, (2) where each
// overflowing row's record goes, (3) everything else. Lane l of a block holds values 4l .. 4l + 3.

__device__ __forceinline__ uint32_t exponent_of(uint32_t u) { return (u >> 7) & 0xffu; }

__global__ void __launch_bounds__(kThreads) encode_bases(const uint16_t* __restrict__ w, int64_t rows, int K,
                                                         uint8_t* __restrict__ out, uint32_t* __restrict__ counts) {
  lx::pdl_wait();
  lx::pdl_trigger();
  const int64_t r = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  const uint16_t* src = w + r * K;
  uint8_t* base = out ? out + r * fx::row_bytes(K) + fx::base_offset(K) : nullptr;
  uint32_t total = 0;
  for (int j = 0; j < fx::blocks(K); ++j) {
    uint32_t e[4], mx = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k = fx::kBlock * j + 4 * lane + t;
      e[t] = k < K ? exponent_of(src[k]) : 0u;
      mx = max(mx, e[t]);
    }
    const uint32_t e0 = __reduce_max_sync(0xffffffffu, mx);
    uint32_t n = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) n += (fx::kBlock * j + 4 * lane + t < K && e0 - e[t] > 15u) ? 1u : 0u;
    total += __reduce_add_sync(0xffffffffu, n);
    if (base && lane == 0) base[j] = static_cast<uint8_t>(e0);
  }
  if (lane == 0) counts[r] = total;
}

// Bytes of a row's overflow record: count, the patches, the terminator; 8-byte aligned.
__host__ __device__ inline int64_t overflow_bytes(uint32_t count, int slots) {
  return count > static_cast<uint32_t>(slots) ? (4 * (static_cast<int64_t>(count) + 2) + 7) / 8 * 8 : 0;
}

// Exclusive prefix of the overflow record sizes over rows, in one block; total[0] is the sum.
__global__ void __launch_bounds__(1024) encode_offsets(const uint32_t* __restrict__ counts, int64_t rows, int slots,
                                                       int64_t* __restrict__ offsets, int64_t* __restrict__ total) {
  lx::pdl_wait();
  lx::pdl_trigger();
  using Scan = cub::BlockScan<int64_t, 1024>;
  __shared__ typename Scan::TempStorage tmp;
  const int64_t per = (rows + 1023) / 1024;
  const int64_t r0 = threadIdx.x * per, r1 = min(rows, r0 + per);
  int64_t mine = 0;
  for (int64_t r = r0; r < r1; ++r) mine += overflow_bytes(counts[r], slots);
  int64_t before, all;
  Scan(tmp).ExclusiveSum(mine, before, all);
  for (int64_t r = r0; r < r1; ++r) {
    offsets[r] = before;
    before += overflow_bytes(counts[r], slots);
  }
  if (threadIdx.x == 0) total[0] = all;
}

__global__ void __launch_bounds__(kThreads) encode_rows(const uint16_t* __restrict__ w, int64_t rows, int K,
                                                        uint8_t* __restrict__ out, const uint32_t* __restrict__ counts,
                                                        const int64_t* __restrict__ offsets) {
  lx::pdl_wait();
  lx::pdl_trigger();
  const int64_t r = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  const int P = fx::patch_slots(K), B = fx::blocks(K), H = fx::header_bytes(K), bo = fx::base_offset(K);
  const int64_t rb = fx::row_bytes(K);
  const uint16_t* src = w + r * K;
  uint8_t* row = out + r * rb;
  uint32_t* slots = reinterpret_cast<uint32_t*>(row);
  const uint32_t count = counts[r];

  // Where this row's patches go: its header slots, or its overflow record after the rows.
  uint32_t* dst = slots;
  for (int s = lane; s < P; s += 32) slots[s] = fx::kNoPatch;
  for (int b = bo + B + lane; b < H; b += 32) row[b] = 0;  // header padding, so the encoding is deterministic
  if (count > static_cast<uint32_t>(P)) {
    const int64_t region = (rows * rb + 7) / 8 * 8;
    uint32_t* rec = reinterpret_cast<uint32_t*>(out + region + offsets[r]);
    const int64_t units = (region + offsets[r] - r * rb) / fx::kOverflowAlign;
    __syncwarp();
    if (lane == 0) {
      slots[0] = 0x80000000u | static_cast<uint32_t>(units);
      rec[0] = count;
      rec[1 + count] = fx::kNoPatch;
      if ((count & 1) != 0) rec[2 + count] = 0;  // the record's padding to 8 bytes
    }
    dst = rec + 1;
  }
  __syncwarp();

  uint32_t written = 0;
  for (int j = 0; j < B; ++j) {
    const uint32_t e0 = row[bo + j];
    uint32_t sm = 0, cn = 0, n = 0;
    uint32_t pk[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k = fx::kBlock * j + 4 * lane + t;
      pk[t] = fx::kNoPatch;
      if (k < K) {
        const uint32_t u = src[k];
        const uint32_t e = exponent_of(u);
        sm |= (((u >> 8) & 0x80u) | (u & 0x7fu)) << (8 * t);
        if (e0 - e > 15u) {
          pk[t] = (static_cast<uint32_t>(k) << 8) | e;
          ++n;
        } else {
          cn |= (e0 - e) << (8 * t);
        }
      }
    }
    uint8_t* blk = row + H + static_cast<int64_t>(j) * fx::kBlockBytes;
    reinterpret_cast<uint32_t*>(blk)[lane] = sm;
    // Lane 2g holds values 8g .. 8g + 3 (low nibbles), lane 2g + 1 values 8g + 4 .. 8g + 7 (high).
    const uint32_t other = __shfl_xor_sync(0xffffffffu, cn, 1);
    if ((lane & 1) == 0) reinterpret_cast<uint32_t*>(blk + fx::kCodes)[lane >> 1] = cn | (other << 4);
    // Patches in k order: lanes in order, values in order within a lane.
    uint32_t before = n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t v = __shfl_up_sync(0xffffffffu, before, o);
      if (lane >= o) before += v;
    }
    const uint32_t block_total = __shfl_sync(0xffffffffu, before, 31);
    uint32_t idx = written + before - n;
#pragma unroll
    for (int t = 0; t < 4; ++t)
      if (pk[t] != fx::kNoPatch) dst[idx++] = pk[t];
    written += block_total;
  }
}

// ---- decoder ---------------------------------------------------------------------------------

// One warp per row, lane l decoding values 4l .. 4l + 3 of each block, with the same device functions
// the products use.
__global__ void __launch_bounds__(kThreads) decode_rows(const uint8_t* __restrict__ data, int64_t rows, int K,
                                                        uint16_t* __restrict__ w) {
  lx::pdl_wait();
  lx::pdl_trigger();
  const int64_t r = static_cast<int64_t>(blockIdx.x) * kWarps + (threadIdx.x >> 5);
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  const uint8_t* row = data + r * fx::row_bytes(K);
  const int H = fx::header_bytes(K), bo = fx::base_offset(K);
  fx::Patches pc;
  pc.start(row, fx::patch_slots(K));
  for (int j = 0; j < fx::blocks(K); ++j) {
    const uint8_t* blk = row + H + static_cast<int64_t>(j) * fx::kBlockBytes;
    const uint32_t k0 = fx::kBlock * j + 4 * lane;
    const uint32_t sm = reinterpret_cast<const uint32_t*>(blk)[lane];
    const uint32_t cd = reinterpret_cast<const uint32_t*>(blk + fx::kCodes)[lane >> 1];
    uint32_t e = fx::exponents(row[bo + j], cd >> (4 * (lane & 1)));
    while (pc.pos() < k0 + 4) {
      e = fx::patch(e, pc.next, k0);
      pc.advance();
    }
    const uint2 b = fx::assemble(sm, e);
    const uint16_t v[4] = {static_cast<uint16_t>(b.x), static_cast<uint16_t>(b.x >> 16), static_cast<uint16_t>(b.y),
                           static_cast<uint16_t>(b.y >> 16)};
#pragma unroll
    for (int t = 0; t < 4; ++t)
      if (static_cast<int>(k0) + t < K) w[r * K + k0 + t] = v[t];
  }
}

// ---- decode GEMV: vec kernel -----------------------------------------------------------------
// gemv.cu's vec kernel for bf16 weights, with each lane's 16 bytes of bf16 replaced by this format's
// encoding of the same 8 values. Everything that sets the result is gemv.cu's: lane l takes k 8l ..
// 8l + 7 of each 256-k step, the S warps of a row group split the steps the same way (S is gemv.cu's
// order class for bf16 at this N and K, gemv_class.cuh), each product is the same fused multiply-add in the
// same k order, and the warp reduction and the split-K combine add in the same order. So y is
// lx_gemv's to the bit. Rows per warp, steps in flight and the loop form do not change any sum, and
// are this format's own (its loads are smaller than bf16's, so it wants different ones; see picks).
//
// A step is two blocks: lanes 0 .. 15 read the first, 16 .. 31 the second. A lane's 8 values are 8
// sign|mantissa bytes, one codes word (word l % 16 of its block holds exactly its 8 codes) and its
// block's base byte (one address per half warp): three loads in place of one 16-byte load, 12.1
// bytes in place of 16. Its 8 exponents come out of the codes word with two byte-parallel subtracts,
// and a row's patch list is checked once per step (rows rarely have any).

constexpr int kLaneK = 8;            // k per lane per step
constexpr int kStepK = 32 * kLaneK;  // k per warp step: two blocks
constexpr int kMaxRG = 4;
constexpr int kStepBytes = 2 * fx::kBlockBytes;

struct Slice {
  uint2 sm;       // sign|mantissa of the lane's 8 values
  uint32_t cd;    // their codes: low nibbles values 0 .. 3, high nibbles 4 .. 7
  uint32_t base;  // the block's largest exponent
};

// Byte offsets the loop adds to its pointers, computed on the host so they sit in the parameter bank
// (as in gemv.cu): x row m (rows past M repeat row M - 1, whose sums are never stored), weight row r.
struct Offsets {
  int64_t x[kMaxM];
  int64_t w[kMaxRG];
};

// The lane's pointers at the current step of the group's first row; step d further on is an immediate.
struct LaneSrc {
  const uint8_t* sm;    // its sign|mantissa bytes
  const uint8_t* cd;    // its codes word
  const uint8_t* base;  // its block's base byte
  int rows;             // rows of the group that exist (RG, fewer in the last group, <= 0 past N)
};

__device__ __forceinline__ LaneSrc lane_src(const uint8_t* w, int64_t first, int N, int K, int lane, int unit) {
  LaneSrc p;
  p.rows = static_cast<int>(min(static_cast<int64_t>(N) - first, static_cast<int64_t>(kMaxRG)));
  const uint8_t* row = w + first * fx::row_bytes(K);
  const int blk = 2 * unit + (lane >> 4), q = lane & 15;
  p.sm = row + fx::header_bytes(K) + static_cast<int64_t>(blk) * fx::kBlockBytes + 8 * q;
  p.cd = p.sm + fx::kCodes - 4 * q;
  p.base = row + fx::base_offset(K) + blk;
  return p;
}

// Streamed once per token, so evict-first: L1 is left to x, the bases and the patch lists.
template <int kAhead>
__device__ __forceinline__ void load_slice(const LaneSrc& p, const Offsets& off, int r, Slice& v) {
  v.sm = __ldcs(reinterpret_cast<const uint2*>(p.sm + off.w[r] + kAhead * kStepBytes));
  v.cd = __ldcs(reinterpret_cast<const unsigned int*>(p.cd + off.w[r] + kAhead * kStepBytes));
  v.base = __ldg(p.base + off.w[r] + 2 * kAhead);
}

// The lane's 8 values as 4 bf16 pairs (low half = lower k), exactly the checkpoint's bits. k0 is the
// lane's first k in this step and end the step's end: patches below end are this step's (this lane's
// or another's), and the cursor passes them all.
__device__ __forceinline__ void slice_bf16x2(const Slice& v, fx::Patches& pc, uint32_t k0, uint32_t end,
                                             uint32_t (&p)[4]) {
  uint32_t e0 = fx::exponents(v.base, v.cd), e1 = fx::exponents(v.base, v.cd >> 4);
  while (pc.pos() < end) {
    e0 = fx::patch(e0, pc.next, k0);
    e1 = fx::patch(e1, pc.next, k0 + 4);
    pc.advance();
  }
  const uint2 a = fx::assemble(v.sm.x, e0), b = fx::assemble(v.sm.y, e1);
  p[0] = a.x;
  p[1] = a.y;
  p[2] = b.x;
  p[3] = b.y;
}

// gemv.cu's product: c + a.lo * b.lo + a.hi * b.hi for bf16 pairs, two f32 fused multiply-adds in k
// order (on bf16 operands from sm_100 on, widened to f32 before that, with the same result).
__device__ __forceinline__ float fma_bf16x2(uint32_t a, uint32_t b, float c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("fma.rn.f32.bf16 %0, %1, %2, %0;"
      : "+f"(c)
      : "h"(static_cast<unsigned short>(a)), "h"(static_cast<unsigned short>(b)));
  asm("fma.rn.f32.bf16 %0, %1, %2, %0;"
      : "+f"(c)
      : "h"(static_cast<unsigned short>(a >> 16)), "h"(static_cast<unsigned short>(b >> 16)));
#else
  c = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), c);
  c = fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), c);
#endif
  return c;
}

template <int N, int I = 0, typename Fn>
__device__ __forceinline__ void static_for(Fn&& f) {
  if constexpr (I < N) {
    f(std::integral_constant<int, I>{});
    static_for<N, I + 1>(f);
  }
}

template <int RG, int kAhead>
__device__ __forceinline__ void load_step(const LaneSrc& src, const Offsets& off, bool live, Slice (&s)[RG]) {
  if (live) {
#pragma unroll
    for (int r = 0; r < RG; ++r)
      if (r < src.rows) load_slice<kAhead>(src, off, r, s[r]);
  }
}

// One step, kAhead steps past xl and kb (the k at which the warp's step at xl starts): gemv.cu's
// consume, with the slices decoded first.
template <typename TX, int MT, int RG, int kAhead>
__device__ __forceinline__ void consume(const Slice (&s)[RG], fx::Patches (&pc)[RG], uint32_t kb, int lane,
                                        const TX* xl, const Offsets& off, float (&acc)[RG][MT]) {
  const char* xb = reinterpret_cast<const char*>(xl) + kAhead * kStepK * static_cast<int>(sizeof(TX));
  const uint32_t k0 = kb + kAhead * kStepK + kLaneK * lane, end = kb + (kAhead + 1) * kStepK;
  if constexpr (std::is_same_v<TX, bf16>) {
    uint4 xv[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) xv[m] = __ldg(reinterpret_cast<const uint4*>(xb + off.x[m]));
    uint32_t wv[RG][4];
#pragma unroll
    for (int r = 0; r < RG; ++r) slice_bf16x2(s[r], pc[r], k0, end, wv[r]);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
      for (int r = 0; r < RG; ++r) {
        float a = acc[r][m];
        a = fma_bf16x2(xv[m].x, wv[r][0], a);
        a = fma_bf16x2(xv[m].y, wv[r][1], a);
        a = fma_bf16x2(xv[m].z, wv[r][2], a);
        a = fma_bf16x2(xv[m].w, wv[r][3], a);
        acc[r][m] = a;
      }
    }
  } else {
    float4 xv[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const float4* q = reinterpret_cast<const float4*>(xb + off.x[m]);
      xv[m][0] = __ldg(q);
      xv[m][1] = __ldg(q + 1);
    }
    float wf[RG][8];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
      uint32_t p[4];
      slice_bf16x2(s[r], pc[r], k0, end, p);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        wf[r][2 * q] = __uint_as_float(p[q] << 16);
        wf[r][2 * q + 1] = __uint_as_float(p[q] & 0xffff0000u);
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const float xf[8] = {xv[m][0].x, xv[m][0].y, xv[m][0].z, xv[m][0].w,
                           xv[m][1].x, xv[m][1].y, xv[m][1].z, xv[m][1].w};
#pragma unroll
      for (int r = 0; r < RG; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[r][m] = fmaf(wf[r][t], xf[t], acc[r][m]);
    }
  }
}

// gemv.cu's warp reduction: lane l ends with v[i] the warp's sum of value out_index<N>(l, i), each
// sum added over the same xor tree as there.
template <int N, int OFF>
__device__ __forceinline__ void reduce_scatter(float* v, int lane) {
  if constexpr (OFF >= 1) {
    if constexpr (N > 1) {
      const bool upper = (lane & OFF) != 0;
#pragma unroll
      for (int i = 0; i < N / 2; ++i) {
        const float send = upper ? v[i] : v[i + N / 2];
        const float keep = upper ? v[i + N / 2] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, OFF);
      }
      reduce_scatter<N / 2, OFF / 2>(v, lane);
    } else {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], OFF);
      reduce_scatter<1, OFF / 2>(v, lane);
    }
  }
}

template <int N>
__device__ __forceinline__ int out_index(int lane, int i) {
  int idx = i, n = N;
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    if (n > 1) {
      n >>= 1;
      if (lane & off) idx += n;
    }
  }
  return idx;
}

// Block b owns kWarps / S row groups of RG rows each; warp w is part w % S of group w / S. MT is the M
// bucket; G the loop form (gemv.cu's: 0 whole rounds of D steps, 1 a bound check per step).
template <typename TX, int MT, int RG, int S, int D, int G>
__global__ void __launch_bounds__(kThreads)
gemv_vec_kernel(const TX* __restrict__ x, const __grid_constant__ Offsets off, const uint8_t* __restrict__ w, int K,
                const void* __restrict__ bias, bool bias_bf16, void* __restrict__ y, bool y_bf16, int ld_y, int M, int N,
                float alpha, float beta) {
  constexpr int kGroups = kWarps / S;
  constexpr int kOut = RG * MT;
  constexpr int kHeld = kOut > 32 ? kOut / 32 : 1;
  constexpr int kSpread = kOut >= 32 ? 1 : 32 / kOut;
  __shared__ float partial[S > 1 ? kWarps : 1][kOut];

  lx::pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int group = warp / S, part = warp % S;
  const int64_t first = (static_cast<int64_t>(blockIdx.x) * kGroups + group) * RG;
  const int steps = (K + kStepK - 1) / kStepK;
  const int u0 = (part * steps) / S;
  const int u1 = ((part + 1) * steps) / S;
  const int lane_k = kLaneK * lane;
  int lim = K > lane_k ? min(u1, (K - lane_k + kStepK - 1) / kStepK) : u0;
  if (first >= N) lim = u0;

  LaneSrc src = lane_src(w, first, N, K, lane, u0);

  // Weights do not depend on the previous kernel: the first D steps and the patch lists go out
  // before the dependency wait.
  Slice ring[D][RG];
  memset(&ring, 0, sizeof(ring));
  static_for<D>([&](auto d) { load_step<RG, d>(src, off, u0 + d < lim, ring[d]); });
  fx::Patches pc[RG];
#pragma unroll
  for (int r = 0; r < RG; ++r) {
    pc[r].next = fx::kNoPatch;
    pc[r].left = 0;
    pc[r].p = nullptr;
    if (r < src.rows && u0 < lim) pc[r].prefetch(w + (first + r) * fx::row_bytes(K));
  }

  const TX* xl = x + lane_k + u0 * kStepK;
  lx::pdl_wait();

#pragma unroll
  for (int r = 0; r < RG; ++r) {
    if (r < src.rows && u0 < lim) {
      pc[r].resolve(fx::patch_slots(K));
      pc[r].skip_to(static_cast<uint32_t>(u0 * kStepK));  // a later part of the row starts past some
    }
  }

  float acc[RG][MT];
#pragma unroll
  for (int r = 0; r < RG; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

  uint32_t kb = static_cast<uint32_t>(u0 * kStepK);
  if constexpr (G == 0) {
    int j = u0;
    for (; j + D <= lim; j += D) {
      static_for<D>([&](auto d) {
        consume<TX, MT, RG, d>(ring[d], pc, kb, lane, xl, off, acc);
        load_step<RG, d + D>(src, off, j + d + D < lim, ring[d]);
      });
      xl += D * kStepK;
      kb += D * kStepK;
      src.sm += D * kStepBytes;
      src.cd += D * kStepBytes;
      src.base += 2 * D;
    }
    static_for<D - 1>([&](auto d) {
      if (d < lim - j) consume<TX, MT, RG, d>(ring[d], pc, kb, lane, xl, off, acc);
    });
  } else {
    for (int j = u0; j < lim; j += D) {
      static_for<D>([&](auto d) {
        if (j + d < lim) {
          consume<TX, MT, RG, d>(ring[d], pc, kb, lane, xl, off, acc);
          load_step<RG, d + D>(src, off, j + d + D < lim, ring[d]);
        }
      });
      xl += D * kStepK;
      kb += D * kStepK;
      src.sm += D * kStepBytes;
      src.cd += D * kStepBytes;
      src.base += 2 * D;
    }
  }

  float v[kOut];
#pragma unroll
  for (int r = 0; r < RG; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m) v[r * MT + m] = acc[r][m];
  reduce_scatter<kOut, 16>(v, lane);
  const bool holder = lane % kSpread == 0;
  constexpr float rf = 1.0f;  // gemv.cu's row factor for bf16

  if constexpr (S == 1) {
    if (holder) {
#pragma unroll
      for (int i = 0; i < kHeld; ++i) {
        const int idx = out_index<kOut>(lane, i);
        const int r = idx / MT, m = idx % MT;
        const int64_t n = first + r;
        if (m < M && n < N)
          store_y(y, y_bf16, static_cast<int64_t>(m) * ld_y + n, rf * v[i] + bias_at(bias, bias_bf16, n), alpha, beta);
      }
    }
  } else {
    if (holder) {
#pragma unroll
      for (int i = 0; i < kHeld; ++i) partial[warp][out_index<kOut>(lane, i)] = v[i];
    }
    __syncthreads();
    for (int o = threadIdx.x; o < kGroups * RG * M; o += kThreads) {
      const int g = o / (RG * M), rem = o % (RG * M), r = rem / M, m = rem % M;
      const int64_t n = (static_cast<int64_t>(blockIdx.x) * kGroups + g) * RG + r;
      if (n >= N) continue;
      float sum = 0.0f;
      for (int p = 0; p < S; ++p) sum += partial[g * S + p][r * MT + m];
      store_y(y, y_bf16, static_cast<int64_t>(m) * ld_y + n, rf * sum + bias_at(bias, bias_bf16, n), alpha, beta);
    }
  }
}

// ---- decode GEMV: small kernel ---------------------------------------------------------------
// gemv.cu's small kernel (K <= 256, K % 8 != 0, or misaligned x): lpr lanes per row, lane c reading the
// e consecutive inputs from c * e, multiplied one at a time in k order, then the row's lanes summed by
// xor shuffles. The arithmetic is per lane, so the block shape is free: kSmallWarps warps a block
// (gemv.cu runs one) keep enough rows in flight to cover DRAM latency. When each lane takes exactly 8
// inputs (K = 64, 128, 256) and x is 16-byte aligned, a lane's weights are two quads of this format
// fetched before the dependency wait, and its x rows are vector loads.

constexpr int kSmallWarps = 4;

__device__ __forceinline__ void small_octet(const uint8_t* __restrict__ w, int64_t n, int K, int c, float (&wv)[8]) {
  const int q = 8 * c;
  const uint8_t* row = w + n * fx::row_bytes(K);
  const uint8_t* blk = row + fx::header_bytes(K) + (q >> 7) * fx::kBlockBytes;
  const int off = q & 127;
  fx::Patches pc;
  pc.prefetch(row);
  const uint2 sm = *reinterpret_cast<const uint2*>(blk + off);
  const uint32_t cd = *reinterpret_cast<const uint32_t*>(blk + fx::kCodes + (off >> 1));  // word off / 8
  const uint32_t base = row[fx::base_offset(K) + (q >> 7)];
  pc.resolve(fx::patch_slots(K));
  uint32_t e0 = fx::exponents(base, cd), e1 = fx::exponents(base, cd >> 4);
  while (pc.pos() < static_cast<uint32_t>(q + 8)) {  // patches below q are other lanes' and change nothing
    e0 = fx::patch(e0, pc.next, static_cast<uint32_t>(q));
    e1 = fx::patch(e1, pc.next, static_cast<uint32_t>(q + 4));
    pc.advance();
  }
  fx::to_f32(fx::assemble(sm.x, e0), wv);
  fx::to_f32(fx::assemble(sm.y, e1), wv + 4);
}

template <typename TX>
__global__ void __launch_bounds__(32 * kSmallWarps)
gemv_small_kernel(const TX* __restrict__ x, int ld_x, const uint8_t* __restrict__ w, const void* __restrict__ bias,
                  bool bias_bf16, void* __restrict__ y, bool y_bf16, int ld_y, int M, int N, int K, int lpr, int e,
                  bool octet, float alpha, float beta) {
  lx::pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int slot = lane / lpr, c = lane % lpr;
  const int64_t n = (static_cast<int64_t>(blockIdx.x) * kSmallWarps + warp) * (32 / lpr) + slot;

  float acc[kMaxM];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;
  if (octet) {
    // Weights do not depend on the previous kernel: fetch them before the wait.
    float wv[8];
    const bool live = n < N && 8 * c < K;
    if (live) small_octet(w, n, K, c, wv);
    lx::pdl_wait();
    if (live) {
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (m < M) {
          float xf[8];
          const TX* xr = x + static_cast<int64_t>(m) * ld_x + 8 * c;
          load_x4<TX>(xr, xf);
          load_x4<TX>(xr + 4, xf + 4);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[m] = fmaf(wv[i], xf[i], acc[m]);
        }
      }
    }
  } else if (n < N) {
    // The weight row is static: the first quad's bytes are read before the wait, the activations come after it.
    const uint8_t* row = w + n * fx::row_bytes(K);
    const bool quads = e % 4 == 0 && K % 4 == 0;
    const int H = fx::header_bytes(K), bo = fx::base_offset(K);
    const int q0 = c * e;
    uint32_t sm0 = 0, cd0 = 0, bb0 = 0;
    if (quads && q0 < K) {
      const uint8_t* blk0 = row + H + (q0 >> 7) * fx::kBlockBytes;
      const int off0 = q0 & 127;
      sm0 = *reinterpret_cast<const uint32_t*>(blk0 + off0);
      cd0 = *reinterpret_cast<const uint32_t*>(blk0 + fx::kCodes + 4 * (off0 >> 3));
      bb0 = row[bo + (q0 >> 7)];
    }
    lx::pdl_wait();
    fx::Patches pc;
    pc.start(row, fx::patch_slots(K));
    if (quads) {
      // Whole quads (e and every run start are multiples of 4): decode four values per load, then
      // multiply them in order, exactly as the one-at-a-time loop below would.
      for (int q = q0; q < q0 + e && q < K; q += 4) {
        const int off = q & 127;
        uint32_t sm = sm0, cd = cd0, bb = bb0;
        if (q != q0) {
          const uint8_t* blk = row + H + (q >> 7) * fx::kBlockBytes;
          sm = *reinterpret_cast<const uint32_t*>(blk + off);
          cd = *reinterpret_cast<const uint32_t*>(blk + fx::kCodes + 4 * (off >> 3));
          bb = row[bo + (q >> 7)];
        }
        uint32_t ex = fx::exponents(bb, cd >> (off & 4));
        while (pc.pos() < static_cast<uint32_t>(q + 4)) {
          ex = fx::patch(ex, pc.next, static_cast<uint32_t>(q));
          pc.advance();
        }
        float wv[4];
        fx::to_f32(fx::assemble(sm, ex), wv);
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
          for (int m = 0; m < kMaxM; ++m)
            if (m < M) acc[m] = fmaf(wv[t], lx::to_f32(x[static_cast<int64_t>(m) * ld_x + q + t]), acc[m]);
      }
    } else {
      for (int i = 0; i < e; ++i) {
        const int k = c * e + i;
        if (k >= K) break;
        const float wv = bits_f32(value_bits(row, K, k, pc));
#pragma unroll
        for (int m = 0; m < kMaxM; ++m)
          if (m < M) acc[m] = fmaf(wv, lx::to_f32(x[static_cast<int64_t>(m) * ld_x + k]), acc[m]);
      }
    }
  } else {
    lx::pdl_wait();
  }
  for (int off = lpr / 2; off > 0; off >>= 1)
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], off);

  if (c == 0 && n < N) {
    const float b = bias_at(bias, bias_bf16, n);
#pragma unroll
    for (int m = 0; m < kMaxM; ++m)
      if (m < M) store_y(y, y_bf16, static_cast<int64_t>(m) * ld_y + n, acc[m] + b, alpha, beta);
  }
}

// ---- decode GEMV: host side ------------------------------------------------------------------

struct Args {
  const void* x;
  int ld_x;
  const uint8_t* w;
  const void* bias;
  bool bias_bf16;
  void* y;
  bool y_bf16;
  int ld_y;
  int M, N, K;
  float alpha, beta;
  cudaStream_t stream;
};

template <typename TX>
cudaError_t launch_small(const Args& a) {
  int lpr = 1;
  while (lpr < 32 && lpr * 8 < a.K) lpr *= 2;
  const int e = (a.K + lpr - 1) / lpr;
  const int rows_per_block = kSmallWarps * (32 / lpr);
  const unsigned blocks = static_cast<unsigned>((a.N + rows_per_block - 1) / rows_per_block);
  // Whole octets per lane and x rows 16-byte aligned.
  const bool octet = e == 8 && a.K % 8 == 0 &&
                     ((reinterpret_cast<uintptr_t>(a.x) | (static_cast<uint64_t>(a.ld_x) * sizeof(TX))) % 16 == 0);
  cudaLaunchAttribute attr{};
  const cudaLaunchConfig_t cfg = pdl_config(blocks, 32 * kSmallWarps, a.stream, attr);
  cudaLaunchKernelEx(&cfg, gemv_small_kernel<TX>, static_cast<const TX*>(a.x), a.ld_x, a.w, a.bias, a.bias_bf16, a.y,
                     a.y_bf16, a.ld_y, a.M, a.N, a.K, lpr, e, octet, a.alpha, a.beta);
  return cudaGetLastError();
}

template <typename TX, int MT, int RG, int S, int D, int G>
cudaError_t run_vec(const Args& a) {
  constexpr int kGroups = kWarps / S;
  const int64_t rows_per_block = static_cast<int64_t>(kGroups) * RG;
  const unsigned blocks = static_cast<unsigned>((a.N + rows_per_block - 1) / rows_per_block);
  Offsets off{};
  for (int m = 0; m < kMaxM; ++m)
    off.x[m] = static_cast<int64_t>(m < a.M ? m : a.M - 1) * a.ld_x * static_cast<int64_t>(sizeof(TX));
  for (int r = 0; r < kMaxRG; ++r) off.w[r] = r * fx::row_bytes(a.K);
  cudaLaunchAttribute attr{};
  const cudaLaunchConfig_t cfg = pdl_config(blocks, kThreads, a.stream, attr);
  cudaLaunchKernelEx(&cfg, gemv_vec_kernel<TX, MT, RG, S, D, G>, static_cast<const TX*>(a.x), off, a.w, a.K, a.bias,
                     a.bias_bf16, a.y, a.y_bf16, a.ld_y, a.M, a.N, a.alpha, a.beta);
  return cudaGetLastError();
}

// This format's own rows per warp, steps in flight and loop form, as X(RG, D, G), in the order of the
// "gemv_bf16x" tunable's variants. Every one is built for every split S (G = 1 only at M = 8, as in
// gemv.cu; below that it runs the round loop).
#define LX_BF16X_VARIANTS(X) \
  X(1, 2, 0) X(1, 4, 0) X(1, 8, 0) X(2, 2, 0) X(2, 3, 0) X(2, 4, 0) X(4, 2, 0) X(4, 3, 0) X(2, 2, 1) X(2, 3, 1) X(4, 2, 1) X(4, 3, 1)

struct Variant {
  int RG, D, G;
};
#define LX_ENTRY(RG_, D_, G_) Variant{RG_, D_, G_},
constexpr Variant kVariants[] = {LX_BF16X_VARIANTS(LX_ENTRY)};
#undef LX_ENTRY
constexpr int kNumVariants = sizeof(kVariants) / sizeof(kVariants[0]);
#define LX_G_SUFFIX_0 ""
#define LX_G_SUFFIX_1 "g"
#define LX_NAME(RG_, D_, G_) "r" #RG_ "d" #D_ LX_G_SUFFIX_##G_,
// The order-class rule (tunable.h, TuneAdmit): a variant carries no split (that is the shape's bf16 class,
// taken from gemv.cu at launch), so every variant is in the class at every key and M never matters.
bool admits_any(int, int, int, int) { return true; }
const lx::TunableRegistration kTune("gemv_bf16x", {LX_BF16X_VARIANTS(LX_NAME)}, &admits_any);
#undef LX_NAME
#undef LX_G_SUFFIX_0
#undef LX_G_SUFFIX_1

constexpr int variant_index(int RG, int D, int G) {
  for (int i = 0; i < kNumVariants; ++i)
    if (kVariants[i].RG == RG && kVariants[i].D == D && kVariants[i].G == G) return i;
  return -1;
}

// The default rows per warp, steps in flight and loop form per x type, M bucket and shape: the fastest
// in a sweep of every variant over the Praxis decode shapes (bench/bench_bf16x.py --sweep) at the
// shape's bf16 order class, which each entry records. An entry is only used at its own split (see
// choose_variant), so a class that changes in gemv.cu falls back rather than taking a stale pick.
struct Pick {
  bool x_bf16;
  int MT, S, N, K;  // S: the split the entry was measured at
  int v;            // index into kVariants
};

#define LX_PICK(XB, MT, S, N, K, RG, D, G) Pick{XB, MT, S, N, K, variant_index(RG, D, G)},
// clang-format off
constexpr Pick kPicks[] = {
    LX_PICK(true, 1, 1, 10304, 2048, 4, 3, 0) LX_PICK(true, 1, 2, 2048, 4096, 4, 3, 0) LX_PICK(true, 1, 1, 3072, 2048, 2, 3, 0)
    LX_PICK(true, 1, 1, 2048, 2048, 1, 2, 0) LX_PICK(true, 1, 2, 1024, 2048, 1, 2, 0) LX_PICK(true, 1, 1, 2048, 1024, 1, 2, 0)
    LX_PICK(true, 1, 2, 1024, 1024, 1, 2, 0) LX_PICK(true, 1, 1, 1024, 512, 4, 2, 0) LX_PICK(true, 1, 2, 65536, 2048, 4, 2, 0)
    LX_PICK(true, 1, 8, 256, 2048, 4, 2, 0) LX_PICK(true, 1, 8, 256, 6400, 2, 4, 0) LX_PICK(true, 1, 4, 8, 2048, 1, 4, 0)
    LX_PICK(true, 2, 1, 10304, 2048, 1, 2, 0) LX_PICK(true, 2, 2, 2048, 4096, 4, 2, 0) LX_PICK(true, 2, 1, 3072, 2048, 2, 2, 0)
    LX_PICK(true, 2, 1, 2048, 2048, 1, 2, 0) LX_PICK(true, 2, 2, 1024, 2048, 1, 2, 0) LX_PICK(true, 2, 1, 2048, 1024, 2, 3, 0)
    LX_PICK(true, 2, 2, 1024, 1024, 2, 4, 0) LX_PICK(true, 2, 1, 1024, 512, 1, 4, 0) LX_PICK(true, 2, 2, 65536, 2048, 4, 3, 0)
    LX_PICK(true, 2, 8, 256, 2048, 2, 3, 0) LX_PICK(true, 2, 8, 256, 6400, 1, 2, 0) LX_PICK(true, 2, 4, 8, 2048, 1, 4, 0)
    LX_PICK(true, 4, 1, 10304, 2048, 4, 3, 0) LX_PICK(true, 4, 2, 2048, 4096, 1, 2, 0) LX_PICK(true, 4, 1, 3072, 2048, 2, 3, 0)
    LX_PICK(true, 4, 1, 2048, 2048, 1, 2, 0) LX_PICK(true, 4, 2, 1024, 2048, 4, 2, 0) LX_PICK(true, 4, 1, 2048, 1024, 1, 2, 0)
    LX_PICK(true, 4, 2, 1024, 1024, 2, 3, 0) LX_PICK(true, 4, 1, 1024, 512, 1, 4, 0) LX_PICK(true, 4, 2, 65536, 2048, 4, 2, 0)
    LX_PICK(true, 4, 8, 256, 2048, 2, 2, 0) LX_PICK(true, 4, 8, 256, 6400, 1, 2, 0) LX_PICK(true, 4, 4, 8, 2048, 1, 4, 0)
    LX_PICK(true, 8, 1, 10304, 2048, 2, 3, 1) LX_PICK(true, 8, 2, 2048, 4096, 4, 2, 1) LX_PICK(true, 8, 1, 3072, 2048, 4, 2, 1)
    LX_PICK(true, 8, 1, 2048, 2048, 1, 2, 0) LX_PICK(true, 8, 2, 1024, 2048, 2, 3, 1) LX_PICK(true, 8, 1, 2048, 1024, 1, 2, 0)
    LX_PICK(true, 8, 2, 1024, 1024, 2, 3, 1) LX_PICK(true, 8, 1, 1024, 512, 1, 4, 0) LX_PICK(true, 8, 2, 65536, 2048, 4, 2, 1)
    LX_PICK(true, 8, 8, 256, 2048, 2, 2, 0) LX_PICK(true, 8, 8, 256, 6400, 2, 3, 1) LX_PICK(true, 8, 4, 8, 2048, 1, 4, 0)
    LX_PICK(true, 8, 1, 2560, 1024, 4, 2, 1) LX_PICK(true, 8, 2, 2560, 5120, 2, 3, 1)
    // Metis-1.7's BF16 decode products (dt, the Mamba output, latent_down, the router, q_up, out_group, the indexer's
    // keys, the n-gram projections), from gemv_sweep at each shape's class
    LX_PICK(true, 1, 8, 432, 1536, 4, 2, 0) LX_PICK(true, 2, 8, 432, 1536, 4, 3, 0) LX_PICK(true, 4, 8, 432, 1536, 4, 2, 0)
    LX_PICK(true, 8, 8, 432, 1536, 4, 2, 1) LX_PICK(true, 1, 2, 1536, 3072, 2, 3, 0) LX_PICK(true, 2, 2, 1536, 3072, 2, 2, 0)
    LX_PICK(true, 4, 2, 1536, 3072, 2, 3, 0) LX_PICK(true, 8, 2, 1536, 3072, 4, 2, 1) LX_PICK(true, 1, 2, 512, 1536, 1, 4, 0)
    LX_PICK(true, 2, 2, 512, 1536, 1, 8, 0) LX_PICK(true, 4, 2, 512, 1536, 1, 4, 0) LX_PICK(true, 8, 2, 512, 1536, 1, 4, 0)
    LX_PICK(true, 1, 8, 321, 1536, 4, 2, 0) LX_PICK(true, 2, 8, 321, 1536, 2, 3, 0) LX_PICK(true, 4, 8, 321, 1536, 2, 3, 0)
    LX_PICK(true, 8, 8, 321, 1536, 4, 2, 1) LX_PICK(true, 1, 1, 4096, 512, 4, 2, 0) LX_PICK(true, 2, 1, 4096, 512, 4, 2, 0)
    LX_PICK(true, 4, 1, 4096, 512, 4, 2, 0) LX_PICK(true, 8, 1, 4096, 512, 4, 2, 1) LX_PICK(true, 1, 2, 512, 1024, 1, 4, 0)
    LX_PICK(true, 2, 2, 512, 1024, 1, 4, 0) LX_PICK(true, 4, 2, 512, 1024, 1, 4, 0) LX_PICK(true, 8, 2, 512, 1024, 1, 4, 0)
    LX_PICK(true, 1, 8, 256, 1536, 2, 4, 0) LX_PICK(true, 2, 8, 256, 1536, 2, 3, 0) LX_PICK(true, 4, 8, 256, 1536, 2, 2, 0)
    LX_PICK(true, 8, 8, 256, 1536, 2, 2, 1) LX_PICK(true, 1, 1, 1536, 1024, 1, 4, 0) LX_PICK(true, 2, 1, 1536, 1024, 1, 8, 0)
    LX_PICK(true, 4, 1, 1536, 1024, 1, 8, 0) LX_PICK(true, 8, 1, 1536, 1024, 1, 2, 0)
    LX_PICK(false, 1, 1, 10304, 2048, 1, 2, 0) LX_PICK(false, 1, 2, 2048, 4096, 4, 2, 0) LX_PICK(false, 1, 1, 3072, 2048, 2, 3, 0)
    LX_PICK(false, 1, 1, 2048, 2048, 1, 2, 0) LX_PICK(false, 1, 2, 1024, 2048, 1, 2, 0) LX_PICK(false, 1, 1, 2048, 1024, 1, 2, 0)
    LX_PICK(false, 1, 2, 1024, 1024, 2, 3, 0) LX_PICK(false, 1, 1, 1024, 512, 2, 4, 0) LX_PICK(false, 1, 2, 65536, 2048, 4, 2, 0)
    LX_PICK(false, 1, 8, 256, 2048, 2, 3, 0) LX_PICK(false, 1, 8, 256, 6400, 2, 4, 0) LX_PICK(false, 1, 4, 8, 2048, 1, 2, 0)
    LX_PICK(false, 2, 1, 10304, 2048, 1, 2, 0) LX_PICK(false, 2, 2, 2048, 4096, 4, 3, 0) LX_PICK(false, 2, 1, 3072, 2048, 2, 2, 0)
    LX_PICK(false, 2, 1, 2048, 2048, 1, 2, 0) LX_PICK(false, 2, 2, 1024, 2048, 2, 2, 0) LX_PICK(false, 2, 1, 2048, 1024, 2, 2, 0)
    LX_PICK(false, 2, 2, 1024, 1024, 4, 3, 0) LX_PICK(false, 2, 1, 1024, 512, 4, 3, 0) LX_PICK(false, 2, 2, 65536, 2048, 4, 2, 0)
    LX_PICK(false, 2, 8, 256, 2048, 2, 2, 0) LX_PICK(false, 2, 8, 256, 6400, 4, 3, 0) LX_PICK(false, 2, 4, 8, 2048, 1, 2, 0)
    LX_PICK(false, 4, 1, 10304, 2048, 2, 3, 0) LX_PICK(false, 4, 2, 2048, 4096, 2, 3, 0) LX_PICK(false, 4, 1, 3072, 2048, 2, 3, 0)
    LX_PICK(false, 4, 1, 2048, 2048, 2, 3, 0) LX_PICK(false, 4, 2, 1024, 2048, 4, 2, 0) LX_PICK(false, 4, 1, 2048, 1024, 4, 2, 0)
    LX_PICK(false, 4, 2, 1024, 1024, 4, 2, 0) LX_PICK(false, 4, 1, 1024, 512, 4, 3, 0) LX_PICK(false, 4, 2, 65536, 2048, 2, 2, 0)
    LX_PICK(false, 4, 8, 256, 2048, 4, 2, 0) LX_PICK(false, 4, 8, 256, 6400, 4, 2, 0) LX_PICK(false, 4, 4, 8, 2048, 1, 4, 0)
    LX_PICK(false, 8, 1, 10304, 2048, 4, 2, 0) LX_PICK(false, 8, 2, 2048, 4096, 4, 2, 0) LX_PICK(false, 8, 1, 3072, 2048, 4, 3, 1)
    LX_PICK(false, 8, 1, 2048, 2048, 4, 2, 0) LX_PICK(false, 8, 2, 1024, 2048, 4, 2, 0) LX_PICK(false, 8, 1, 2048, 1024, 4, 2, 0)
    LX_PICK(false, 8, 2, 1024, 1024, 4, 2, 0) LX_PICK(false, 8, 1, 1024, 512, 4, 2, 0) LX_PICK(false, 8, 2, 65536, 2048, 4, 2, 1)
    LX_PICK(false, 8, 8, 256, 2048, 4, 2, 0) LX_PICK(false, 8, 8, 256, 6400, 4, 2, 1) LX_PICK(false, 8, 4, 8, 2048, 1, 4, 0)
};
// clang-format on
#undef LX_PICK

constexpr bool picks_valid() {
  for (const Pick& p : kPicks)
    if (p.v < 0) return false;
  return true;
}
static_assert(picks_valid(), "every default pick must be a built variant");

// The entry nearest the shape in (log2 N, log2 K, log2 M bucket) among those measured with this x type
// at this split. Rows and ring depth trade against the steps each warp gets, which the split sets, so
// an entry measured at another split says nothing; with none at this split, two rows and a ring of two
// (never the slowest of any measured shape).
Variant choose_variant(bool x_bf16, int M, int N, int K, int S) {
  const int mt = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8;
  const double ln = std::log2(static_cast<double>(N)), lk = std::log2(static_cast<double>(K));
  const double lm = std::log2(static_cast<double>(mt));
  const Pick* best = nullptr;
  double best_d = 0.0;
  for (const Pick& p : kPicks) {
    if (p.x_bf16 != x_bf16 || p.S != S) continue;
    const double dn = ln - std::log2(static_cast<double>(p.N)), dk = lk - std::log2(static_cast<double>(p.K));
    const double dm = lm - std::log2(static_cast<double>(p.MT));
    const double d = dn * dn + dk * dk + dm * dm;
    if (!best || d < best_d) best = &p, best_d = d;
  }
  return best ? kVariants[best->v] : Variant{2, 2, 0};
}

template <typename TX, int MT, int S>
cudaError_t dispatch_variant(const Args& a, const Variant& v) {
#define LX_CASE(RG_, D_, G_) \
  if (v.RG == RG_ && v.D == D_ && v.G == G_) return run_vec<TX, MT, RG_, S, D_, MT == 8 ? G_ : 0>(a);
  LX_BF16X_VARIANTS(LX_CASE)
#undef LX_CASE
  return cudaErrorInvalidValue;
}

template <typename TX, int MT>
cudaError_t dispatch_split(const Args& a, int S, const Variant& v) {
  switch (S) {
    case 1: return dispatch_variant<TX, MT, 1>(a, v);
    case 2: return dispatch_variant<TX, MT, 2>(a, v);
    case 4: return dispatch_variant<TX, MT, 4>(a, v);
    case 8: return dispatch_variant<TX, MT, 8>(a, v);
    default: return cudaErrorInvalidValue;
  }
}

template <typename TX>
cudaError_t launch_gemv(const Args& a) {
  // gemv.cu's choice of kernel for the same x and a 16-byte aligned bf16 weight (this format's rows
  // are 8-byte aligned by construction).
  const bool aligned = ((reinterpret_cast<uintptr_t>(a.x) | (static_cast<uint64_t>(a.ld_x) * sizeof(TX))) % 16 == 0);
  if (a.K <= kSmallK || a.K % kLaneK != 0 || !aligned) return launch_small<TX>(a);
  // The split is the bf16 order class of the shape (gemv.cu), the same at every M: it alone sets the
  // summation order, so y is lx_gemv_w's on the bf16 weights and a row's bits do not depend on the batch.
  // The variant (rows, ring depth, loop form) is this format's and sums nothing differently.
  const int S = lx::gemv_order_class(LX_W_BF16, a.N, a.K);
  const bool xb = std::is_same_v<TX, bf16>;
  const int tuned = lx_tune_get("gemv_bf16x", a.M, a.N, a.K);
  const Variant v = tuned >= 0 && tuned < kNumVariants ? kVariants[tuned] : choose_variant(xb, a.M, a.N, a.K, S);
  if (a.M <= 1) return dispatch_split<TX, 1>(a, S, v);
  if (a.M <= 2) return dispatch_split<TX, 2>(a, S, v);
  if (a.M <= 4) return dispatch_split<TX, 4>(a, S, v);
  return dispatch_split<TX, 8>(a, S, v);
}

bool valid_dtype(lx_dtype d) { return d == LX_F32 || d == LX_BF16; }

// ---- decode experts --------------------------------------------------------------------------
// moe.cu's two stages with this format's weights, and the same arithmetic: a warp's dot product
// over a row takes, per lane, the 8 consecutive values at lane * 8 + 256 v and adds them pairwise
// (acc += w0 * x0 + w1 * x1), then sums the warp. Stage 1 writes bf16(silu(gate) * up) per (pair,
// intermediate row); stage 2 sums weight * dot over the token's experts per output row.
//
// Built around the decode stream instead of moe.cu's shared-memory staging: every chunk of a warp's
// rows is loaded before any is used, x comes from L1, and stage 2 fetches its routing and down rows
// before the programmatic-dependent-launch wait, so they stream while stage 1 runs. kX selects this
// format (true) or plain bf16 rows (false): the same kernels on bf16 are the baseline the format is
// measured against, and are themselves bit-identical to lx_moe_experts.

// A lane's 8 values of one chunk, as four words of bf16 pairs (values 0, 1 in the first).
template <bool kX>
struct Chunk;

template <>
struct Chunk<true> {
  uint2 sm;
  uint32_t cd, base;
  __device__ __forceinline__ void load(const uint8_t* row, int K, int c) {
    const uint8_t* blk = row + fx::header_bytes(K) + (c >> 7) * fx::kBlockBytes;
    sm = __ldcs(reinterpret_cast<const uint2*>(blk + (c & 127)));
    cd = __ldcs(reinterpret_cast<const unsigned int*>(blk + fx::kCodes + 4 * ((c & 127) >> 3)));
    base = __ldg(row + fx::base_offset(K) + (c >> 7));
  }
  // Values c .. c + 7, with every patch below `end` (the chunk's end for the whole warp) applied.
  __device__ __forceinline__ uint4 bits(int c, uint32_t end, fx::Patches& pc) const {
    uint32_t lo = fx::exponents(base, cd), hi = fx::exponents(base, cd >> 4);
    while (pc.pos() < end) {
      lo = fx::patch(lo, pc.next, static_cast<uint32_t>(c));
      hi = fx::patch(hi, pc.next, static_cast<uint32_t>(c + 4));
      pc.advance();
    }
    const uint2 a = fx::assemble(sm.x, lo), b = fx::assemble(sm.y, hi);
    return make_uint4(a.x, a.y, b.x, b.y);
  }
};

template <>
struct Chunk<false> {
  uint4 w;
  __device__ __forceinline__ void load(const uint8_t* row, int K, int c) {
    (void)K;
    w = __ldcs(reinterpret_cast<const uint4*>(row + 2 * static_cast<int64_t>(c)));
  }
  __device__ __forceinline__ uint4 bits(int, uint32_t, fx::Patches&) const { return w; }
};

template <bool kX>
__host__ __device__ inline int64_t expert_row_bytes(int K) {
  return kX ? fx::row_bytes(K) : 2 * static_cast<int64_t>(K);
}

// moe.cu's warp_dot step for one chunk: 8 weights (four bf16 pairs) against 8 activations.
__device__ __forceinline__ float dot_chunk(float acc, const uint4& w, const uint4& x) {
  const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
  const uint32_t xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 fa = make_float2(__uint_as_float(wv[j] << 16), __uint_as_float(wv[j] & 0xffff0000u));
    const float2 fb = make_float2(__uint_as_float(xv[j] << 16), __uint_as_float(xv[j] & 0xffff0000u));
    acc += fa.x * fb.x + fa.y * fb.y;
  }
  return acc;
}

constexpr int kChunks = 4;  // chunks of a row a lane holds in registers at once (rows of up to 1024)

// The warp's dot product of one row (n values, n % 8 == 0) with x, as moe.cu's warp_dot computes it.
// Loads are issued kChunks at a time ahead of their use.
// Gate and up rows (or any two rows against the same x): every load of both is issued before any
// is used.
template <bool kX>
__device__ __forceinline__ void row_dot2(const uint8_t* row_a, const uint8_t* row_b, const bf16* x, int n, int lane,
                                         float& dot_a, float& dot_b) {
  fx::Patches pa, pb;
  pa.next = pb.next = fx::kNoPatch;
  if constexpr (kX) {
    pa.prefetch(row_a);
    pb.prefetch(row_b);
  }
  float acc_a = 0.0f, acc_b = 0.0f;
  const int nv = (n + 255) / 256;
  for (int v0 = 0; v0 < nv; v0 += kChunks) {
    Chunk<kX> ca[kChunks], cb[kChunks];
    uint4 xs[kChunks];
#pragma unroll
    for (int v = 0; v < kChunks; ++v) {
      const int c = lane * 8 + 256 * (v0 + v);
      if (v0 + v < nv && c < n) {
        ca[v].load(row_a, n, c);
        cb[v].load(row_b, n, c);
        xs[v] = __ldg(reinterpret_cast<const uint4*>(x + c));
      }
    }
    if constexpr (kX) {
      if (v0 == 0) {
        pa.resolve(fx::patch_slots(n));
        pb.resolve(fx::patch_slots(n));
      }
    }
#pragma unroll
    for (int v = 0; v < kChunks; ++v) {
      const int c = lane * 8 + 256 * (v0 + v);
      if (v0 + v < nv && c < n) {
        const uint32_t end = static_cast<uint32_t>(256 * (v0 + v + 1));
        acc_a = dot_chunk(acc_a, ca[v].bits(c, end, pa), xs[v]);
        acc_b = dot_chunk(acc_b, cb[v].bits(c, end, pb), xs[v]);
      }
    }
  }
  dot_a = lx::warp_sum(acc_a);
  dot_b = lx::warp_sum(acc_b);
}

// The same for rows with n % 8 != 0: moe.cu's scalar warp_dot (lane strided, one value at a time).
template <bool kX>
__device__ __forceinline__ float row_dot_scalar(const uint8_t* row, const bf16* x, int n, int lane) {
  float acc = 0.0f;
  if constexpr (kX) {
    fx::Patches pc;
    pc.start(row, fx::patch_slots(n));
    for (int c = lane; c < n; c += 32) acc += bits_f32(value_bits(row, n, c, pc)) * lx::to_f32(x[c]);
  } else {
    const bf16* r = reinterpret_cast<const bf16*>(row);
    for (int c = lane; c < n; c += 32) acc += lx::to_f32(r[c]) * lx::to_f32(x[c]);
  }
  return lx::warp_sum(acc);
}

// Stage 1: block b covers intermediate rows 8b' .. 8b' + 7 of pair p (b = p * row_blocks + b').
template <bool kX, bool kVec>
__global__ void __launch_bounds__(kThreads) experts_gate_up(const bf16* __restrict__ latent,
                                                            const int32_t* __restrict__ ids,
                                                            const uint8_t* __restrict__ gate_up,
                                                            bf16* __restrict__ inter, int L, int I, int top_k,
                                                            int row_blocks) {
  // The routing comes from the previous kernel. Triggering only after the wait lets stage 2 read
  // the routing in its own prologue: once it starts, every block here has seen the routing complete.
  lx::pdl_wait();
  lx::pdl_trigger();
  const int64_t p = blockIdx.x / row_blocks;
  const int i = (blockIdx.x % row_blocks) * kWarps + (threadIdx.x >> 5);
  if (i >= I) return;
  const int lane = threadIdx.x & 31;
  const int64_t e = ids[p];
  if (e < 0) return;  // a null slot: no expert
  const int64_t rb = expert_row_bytes<kX>(L);
  const bf16* x = latent + (p / top_k) * L;
  const uint8_t* gate_row = gate_up + (e * 2 * I + i) * rb;
  const uint8_t* up_row = gate_up + (e * 2 * I + I + i) * rb;
  float gate, up;
  if constexpr (kVec) {
    row_dot2<kX>(gate_row, up_row, x, L, lane, gate, up);
  } else {
    gate = row_dot_scalar<kX>(gate_row, x, L, lane);
    up = row_dot_scalar<kX>(up_row, x, L, lane);
  }
  if (lane == 0) inter[p * I + i] = lx::from_f32<bf16>(lx::silu(gate) * up);
}

// Stage 2: block b covers output rows 8b' .. 8b' + 7 of token t (b = t * row_blocks + b'). The
// token's routing and down rows (up to KMAX experts, chunks up to NV per row) are loaded before the
// wait; anything beyond is loaded after it.
template <bool kX, int KMAX, int NV>
__global__ void __launch_bounds__(kThreads) experts_down(const bf16* __restrict__ inter,
                                                         const int32_t* __restrict__ ids,
                                                         const float* __restrict__ weights,
                                                         const uint8_t* __restrict__ down, float* __restrict__ out,
                                                         int L, int I, int top_k, int row_blocks) {
  lx::pdl_trigger();  // the next kernel waits for this one before reading `out`
  const int64_t t = blockIdx.x / row_blocks;
  const int l = (blockIdx.x % row_blocks) * kWarps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const bool live = l < L;
  const int64_t rb = expert_row_bytes<kX>(I);
  const int nv = (I + 255) / 256;

  const uint8_t* rows[KMAX];
  float wk[KMAX];
  Chunk<kX> ch[KMAX][NV];
  fx::Patches pc[KMAX];
#pragma unroll
  for (int k = 0; k < KMAX; ++k) {
    rows[k] = nullptr;
    wk[k] = 0.0f;
    pc[k].next = fx::kNoPatch;
    if (k < top_k && live && ids[t * top_k + k] >= 0) {  // a null slot (id < 0) adds nothing
      const int64_t p = t * top_k + k;
      rows[k] = down + (static_cast<int64_t>(ids[p]) * L + l) * rb;
      wk[k] = weights[p];
      if constexpr (kX) pc[k].prefetch(rows[k]);
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        const int c = lane * 8 + 256 * v;
        if (v < nv && c < I) ch[k][v].load(rows[k], I, c);
      }
    }
  }
  if constexpr (kX) {
#pragma unroll
    for (int k = 0; k < KMAX; ++k)
      if (rows[k]) pc[k].resolve(fx::patch_slots(I));
  }
  lx::pdl_wait();  // stage 1 has written the intermediates
  if (!live) return;

  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < KMAX; ++k) {
    if (rows[k]) {
      const bf16* h = inter + (t * top_k + k) * I;
      float part = 0.0f;
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        const int c = lane * 8 + 256 * v;
        if (v < nv && c < I)
          part = dot_chunk(part, ch[k][v].bits(c, static_cast<uint32_t>(256 * (v + 1)), pc[k]),
                           __ldg(reinterpret_cast<const uint4*>(h + c)));
      }
      for (int v = NV; v < nv; ++v) {
        const int c = lane * 8 + 256 * v;
        if (c < I) {
          Chunk<kX> late;
          late.load(rows[k], I, c);
          part = dot_chunk(part, late.bits(c, static_cast<uint32_t>(256 * (v + 1)), pc[k]),
                           __ldg(reinterpret_cast<const uint4*>(h + c)));
        }
      }
      acc += wk[k] * lx::warp_sum(part);
    }
  }
  if (lane == 0) out[t * L + l] = acc;
}

// Stage 2 for rows with I % 8 != 0 (moe.cu's scalar dot), nothing loaded ahead.
template <bool kX>
__global__ void __launch_bounds__(kThreads) experts_down_scalar(const bf16* __restrict__ inter,
                                                                const int32_t* __restrict__ ids,
                                                                const float* __restrict__ weights,
                                                                const uint8_t* __restrict__ down,
                                                                float* __restrict__ out, int L, int I, int top_k,
                                                                int row_blocks) {
  lx::pdl_wait();
  lx::pdl_trigger();
  const int64_t t = blockIdx.x / row_blocks;
  const int l = (blockIdx.x % row_blocks) * kWarps + (threadIdx.x >> 5);
  if (l >= L) return;
  const int lane = threadIdx.x & 31;
  const int64_t rb = expert_row_bytes<kX>(I);
  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int64_t p = t * top_k + k;
    if (ids[p] < 0) continue;  // a null slot
    const uint8_t* row = down + (static_cast<int64_t>(ids[p]) * L + l) * rb;
    acc += weights[p] * row_dot_scalar<kX>(row, inter + p * I, I, lane);
  }
  if (lane == 0) out[t * L + l] = acc;
}

template <typename... Params, typename... Args>
cudaError_t launch_pdl(void (*kernel)(Params...), unsigned grid, cudaStream_t s, Args... args) {
  cudaLaunchAttribute attr{};
  const cudaLaunchConfig_t cfg = pdl_config(grid, kThreads, s, attr);
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <bool kX>
cudaError_t experts(const void* latent, const int32_t* ids, const float* weights, const void* gate_up,
                    const void* down, float* out, void* workspace, int T, int L, int I, int top_k,
                    cudaStream_t s) {
  const int64_t pairs = static_cast<int64_t>(T) * top_k;
  const int rows_a = (I + kWarps - 1) / kWarps, rows_b = (L + kWarps - 1) / kWarps;
  if (pairs * rows_a > INT32_MAX || static_cast<int64_t>(T) * rows_b > INT32_MAX) return cudaErrorInvalidValue;
  auto* inter = static_cast<bf16*>(workspace);
  const auto* lat = static_cast<const bf16*>(latent);
  const auto* gu = static_cast<const uint8_t*>(gate_up);
  const auto* dn = static_cast<const uint8_t*>(down);
  const auto grid_a = static_cast<unsigned>(pairs * rows_a);
  cudaError_t err = L % 8 == 0
                        ? launch_pdl(experts_gate_up<kX, true>, grid_a, s, lat, ids, gu, inter, L, I, top_k, rows_a)
                        : launch_pdl(experts_gate_up<kX, false>, grid_a, s, lat, ids, gu, inter, L, I, top_k, rows_a);
  if (err != cudaSuccess) return err;
  const auto grid_b = static_cast<unsigned>(static_cast<int64_t>(T) * rows_b);
  const bf16* in = inter;
  if (I % 8 != 0) return launch_pdl(experts_down_scalar<kX>, grid_b, s, in, ids, weights, dn, out, L, I, top_k, rows_b);
  const int nv = (I + 255) / 256;
  if (top_k <= 4 && nv <= 2)
    return launch_pdl(experts_down<kX, 4, 2>, grid_b, s, in, ids, weights, dn, out, L, I, top_k, rows_b);
  if (top_k <= 4 && nv <= 4)
    return launch_pdl(experts_down<kX, 4, 4>, grid_b, s, in, ids, weights, dn, out, L, I, top_k, rows_b);
  if (top_k > 8) return launch_pdl(experts_down<kX, 16, 1>, grid_b, s, in, ids, weights, dn, out, L, I, top_k, rows_b);
  if (nv <= 2) return launch_pdl(experts_down<kX, 8, 2>, grid_b, s, in, ids, weights, dn, out, L, I, top_k, rows_b);
  return launch_pdl(experts_down<kX, 8, 1>, grid_b, s, in, ids, weights, dn, out, L, I, top_k, rows_b);
}

}  // namespace

// ---- C ABI -----------------------------------------------------------------------------------

extern "C" int64_t lx_bf16x_row_bytes(int K) { return K > 0 && K < fx::kMaxK ? fx::row_bytes(K) : -1; }

extern "C" int64_t lx_bf16x_bytes(const void* w, int64_t rows, int K, void* stream) {
  if (rows <= 0 || K <= 0 || K >= fx::kMaxK || !w) return -static_cast<int64_t>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  uint32_t* counts = nullptr;
  int64_t* scratch = nullptr;
  cudaError_t err = cudaMallocAsync(reinterpret_cast<void**>(&counts), rows * sizeof(uint32_t), s);
  if (err == cudaSuccess) err = cudaMallocAsync(reinterpret_cast<void**>(&scratch), (rows + 1) * sizeof(int64_t), s);
  if (err != cudaSuccess) return -static_cast<int64_t>(err);
  const auto grid = static_cast<unsigned>((rows + kWarps - 1) / kWarps);
  lx::launch_pdl(encode_bases, grid, kThreads, 0, s, static_cast<const uint16_t*>(w), rows, K, nullptr, counts);
  lx::launch_pdl(encode_offsets, 1, 1024, 0, s, counts, rows, fx::patch_slots(K), scratch, scratch + rows);
  int64_t overflow = 0;
  cudaMemcpyAsync(&overflow, scratch + rows, sizeof(int64_t), cudaMemcpyDeviceToHost, s);
  cudaFreeAsync(counts, s);
  cudaFreeAsync(scratch, s);
  err = cudaStreamSynchronize(s);
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) return -static_cast<int64_t>(err);
  return (rows * fx::row_bytes(K) + 7) / 8 * 8 + overflow;
}

extern "C" int lx_bf16x_encode(const void* w, int64_t rows, int K, void* out, int64_t out_bytes, void* stream) {
  if (rows <= 0) return 0;
  if (K <= 0 || K >= fx::kMaxK || !w || !out || (reinterpret_cast<uintptr_t>(out) & 7) != 0 ||
      out_bytes < rows * fx::row_bytes(K))
    return static_cast<int>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  uint32_t* counts = nullptr;
  int64_t* offsets = nullptr;
  cudaError_t err = cudaMallocAsync(reinterpret_cast<void**>(&counts), rows * sizeof(uint32_t), s);
  if (err == cudaSuccess) err = cudaMallocAsync(reinterpret_cast<void**>(&offsets), (rows + 1) * sizeof(int64_t), s);
  if (err != cudaSuccess) return static_cast<int>(err);
  const auto grid = static_cast<unsigned>((rows + kWarps - 1) / kWarps);
  auto* o = static_cast<uint8_t*>(out);
  const auto* src = static_cast<const uint16_t*>(w);
  lx::launch_pdl(encode_bases, grid, kThreads, 0, s, src, rows, K, o, counts);
  lx::launch_pdl(encode_offsets, 1, 1024, 0, s, counts, rows, fx::patch_slots(K), offsets, offsets + rows);
  int64_t overflow = 0;
  cudaMemcpyAsync(&overflow, offsets + rows, sizeof(int64_t), cudaMemcpyDeviceToHost, s);
  err = cudaStreamSynchronize(s);
  if (err == cudaSuccess && (rows * fx::row_bytes(K) + 7) / 8 * 8 + overflow > out_bytes) err = cudaErrorInvalidValue;
  if (err == cudaSuccess) {
    lx::launch_pdl(encode_rows, grid, kThreads, 0, s, src, rows, K, o, counts, offsets);
    err = cudaGetLastError();
  }
  cudaFreeAsync(counts, s);
  cudaFreeAsync(offsets, s);
  return static_cast<int>(err);
}

extern "C" int lx_bf16x_decode(const void* data, int64_t rows, int K, void* w, void* stream) {
  if (rows <= 0) return 0;
  if (K <= 0 || K >= fx::kMaxK || !data || !w) return static_cast<int>(cudaErrorInvalidValue);
  const auto grid = static_cast<unsigned>((rows + kWarps - 1) / kWarps);
  lx::launch_pdl(decode_rows, grid, kThreads, 0, static_cast<cudaStream_t>(stream), static_cast<const uint8_t*>(data), rows, K,
                                                                         static_cast<uint16_t*>(w));
  return lx::launch_status();
}

extern "C" int lx_gemv_bf16x(const void* x, lx_dtype x_dtype, int ld_x, const void* w, const void* bias,
                             lx_dtype bias_dtype, void* y, lx_dtype y_dtype, int ld_y, int M, int N, int K, float alpha,
                             float beta, void* stream) {
  if (M == 0 || N == 0) return 0;
  if (M < 0 || M > kMaxM || K <= 0 || K >= fx::kMaxK || ld_x < K || ld_y < N)
    return static_cast<int>(cudaErrorInvalidValue);
  if (!valid_dtype(x_dtype) || !valid_dtype(y_dtype) || !valid_dtype(bias_dtype))
    return static_cast<int>(cudaErrorInvalidValue);
  if (!x || !w || !y || (reinterpret_cast<uintptr_t>(w) & 7) != 0) return static_cast<int>(cudaErrorInvalidValue);
  const Args a{
      .x = x,
      .ld_x = ld_x,
      .w = static_cast<const uint8_t*>(w),
      .bias = bias,
      .bias_bf16 = bias_dtype == LX_BF16,
      .y = y,
      .y_bf16 = y_dtype == LX_BF16,
      .ld_y = ld_y,
      .M = M,
      .N = N,
      .K = K,
      .alpha = alpha,
      .beta = beta,
      .stream = static_cast<cudaStream_t>(stream),
  };
  const cudaError_t e = x_dtype == LX_BF16 ? launch_gemv<bf16>(a) : launch_gemv<float>(a);
  return static_cast<int>(e);
}

// The format's GEMV now runs gemv.cu's kernel structure step for step, so the like-for-like bf16
// baseline is gemv.cu's kernel itself.
extern "C" int lx_gemv_decode_bf16(const void* x, lx_dtype x_dtype, int ld_x, const void* w, const void* bias,
                                   lx_dtype bias_dtype, void* y, lx_dtype y_dtype, int ld_y, int M, int N, int K,
                                   float alpha, float beta, void* stream) {
  return lx_gemv(x, x_dtype, ld_x, w, LX_W_BF16, nullptr, bias, bias_dtype, y, y_dtype, ld_y, M, N, K, alpha, beta,
                 stream);
}

namespace {
int check_experts(const void* latent, const int32_t* ids, const float* weights, const void* gate_up, const void* down,
                  float* out, void* workspace, int T, int L, int I, int top_k) {
  if (L <= 0 || I <= 0 || top_k < 1 || top_k > 16 || !latent || !ids || !weights || !gate_up || !down || !out ||
      !workspace || (reinterpret_cast<uintptr_t>(workspace) & 15) != 0 || (reinterpret_cast<uintptr_t>(latent) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(gate_up) & 15) != 0 || (reinterpret_cast<uintptr_t>(down) & 15) != 0 ||
      L >= fx::kMaxK || I >= fx::kMaxK)
    return static_cast<int>(cudaErrorInvalidValue);
  (void)T;
  return 0;
}
}  // namespace

extern "C" int lx_moe_experts_bf16x(const void* latent, const int32_t* ids, const float* weights, const void* gate_up,
                                    const void* down, float* out, void* workspace, int T, int L, int I, int top_k,
                                    void* stream) {
  if (T <= 0) return 0;
  if (const int bad = check_experts(latent, ids, weights, gate_up, down, out, workspace, T, L, I, top_k)) return bad;
  return static_cast<int>(experts<true>(latent, ids, weights, gate_up, down, out, workspace, T, L, I, top_k,
                                        static_cast<cudaStream_t>(stream)));
}

extern "C" int lx_moe_experts_decode_bf16(const void* latent, const int32_t* ids, const float* weights,
                                          const void* gate_up, const void* down, float* out, void* workspace, int T,
                                          int L, int I, int top_k, void* stream) {
  if (T <= 0) return 0;
  if (const int bad = check_experts(latent, ids, weights, gate_up, down, out, workspace, T, L, I, top_k)) return bad;
  return static_cast<int>(experts<false>(latent, ids, weights, gate_up, down, out, workspace, T, L, I, top_k,
                                         static_cast<cudaStream_t>(stream)));
}

extern "C" int64_t lx_moe_bf16x_workspace_bytes(int T, int I, int top_k) {
  if (T <= 0 || I <= 0 || top_k <= 0) return 0;
  return (2 * static_cast<int64_t>(T) * top_k * I + 255) / 256 * 256;
}
