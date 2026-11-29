// The attention within each image tile on the neural accelerators (kernels.h, lx_vision_attention): flash attention
// as nax/attention.metal runs it, without the cache and the causal mask. A threadgroup takes 64 query rows of one tile
// and one head and walks the tile's keys 32 at a time: S = Q K^T on the accelerators (bf16 in, f32 scores) into
// threadgroup memory, an online softmax over each row (two threads per row) writes P as bf16 and the row's rescale
// factor, then O = O * corr + P V, O a cooperative f32 tensor in registers. The next tile's K and V are loaded into
// registers while the current one is multiplied. Head size 72 (the host checks), padded to 80 in threadgroup memory
// with zeros: the accelerators take K in multiples of 16.
//
// Threadgroup memory: Q, a K and a V tile in bf16 and the scores in f32, which P, the rescale factors and the row sums
// reuse: 28 KB.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant constexpr int kVisRows = 64;  // query rows per threadgroup
constant constexpr int kVisKeys = 32;  // keys per tile
constant constexpr int kVisDh = 72;    // head size
constant constexpr int kVisDp = 80;    // padded

kernel void vision_attention_flash(constant VisionAttnArgs& a [[buffer(0)]], threadgroup uchar* smem [[threadgroup(0)]],
                                   uint g [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  constexpr int R = kVisRows, BK = kVisKeys, D = kVisDp, HDIM = kVisDh;
  constexpr int CH = D / 8;              // 16-byte chunks per padded row: 9 carry the head, the 10th is zero
  constexpr int TILE_CHUNKS = BK * CH;   // 320 per K or V tile
  constexpr int PER = (TILE_CHUNKS + 127) / 128;  // chunks of each a thread carries
  threadgroup bfloat* sQ = (threadgroup bfloat*)smem;          // [R][D]
  threadgroup bfloat* sK = sQ + R * D;                         // [BK][D]
  threadgroup bfloat* sV = sK + BK * D;                        // [BK][D]
  threadgroup float* sS = (threadgroup float*)(sV + BK * D);   // [R][BK]
  threadgroup bfloat* sP = (threadgroup bfloat*)sS;            // [R][BK], over the first half of sS
  threadgroup float* sCorr = sS + R * BK / 2;                  // [R], in the second half
  threadgroup float* sL = sCorr + R;                           // [R]

  using TQ = tensor<threadgroup bfloat, extents<int32_t, D, R>, tensor_inline>;
  using TK = tensor<threadgroup bfloat, extents<int32_t, D, BK>, tensor_inline>;
  using TS = tensor<threadgroup float, extents<int32_t, BK, R>, tensor_inline>;
  using TP = tensor<threadgroup bfloat, extents<int32_t, BK, R>, tensor_inline>;
  using TV = tensor<threadgroup bfloat, extents<int32_t, D, BK>, tensor_inline>;
  TQ tq(sQ, extents<int32_t, D, R>());
  TK tk(sK, extents<int32_t, D, BK>());
  TS ts(sS, extents<int32_t, BK, R>());
  TP tp(sP, extents<int32_t, BK, R>());
  TV tv(sV, extents<int32_t, D, BK>());
  constexpr auto sdesc = matmul2d_descriptor(R, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto odesc =
      matmul2d_descriptor(R, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<sdesc, execution_simdgroups<4>> sop;
  matmul2d<odesc, execution_simdgroups<4>> oop;

  const int H = a.H;
  const long ld = a.ld_qkv, HD = long(H) * HDIM;
  int total = 0;
  for (int t = 0; t < a.n_tiles; ++t) total += (a.cu[t + 1] - a.cu[t] + R - 1) / R * H;
  const int r = int(tid) >> 1, side = int(tid) & 1;  // the softmax's row and half of it
  for (int item = int(g); item < total; item += int(groups)) {
    int t = 0, rest = item;
    for (; t < a.n_tiles; ++t) {
      const int k = (a.cu[t + 1] - a.cu[t] + R - 1) / R * H;
      if (rest < k) break;
      rest -= k;
    }
    const int n = a.cu[t + 1] - a.cu[t], r0 = a.cu[t];
    const int h = rest % H, j0 = rest / H * R;
    const int nq = min(R, n - j0);
    const device ushort* kbase = a.qkv + long(r0) * ld + HD + h * HDIM;
    const device ushort* vbase = kbase + HD;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = int(tid); c < R * CH; c += 128) {
      const int row = c / CH, ch = c % CH;
      uint4 v = uint4(0);
      if (row < nq && ch < HDIM / 8) v = *(const device uint4*)(a.qkv + long(r0 + j0 + row) * ld + h * HDIM + ch * 8);
      ((threadgroup uint4*)sQ)[c] = v;
    }

    auto o = oop.template get_destination_cooperative_tensor<TP, TV, float>();
    for (uint16_t i = 0; i < o.get_capacity(); ++i)
      if (o.is_valid_element(i)) o[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    uint4 pk[PER], pv[PER];
    auto fetch = [&](int tile) {
      for (int c = 0; c < PER; ++c) {
        const int idx = int(tid) + c * 128, kr = idx / CH, ch = idx % CH, pos = tile * BK + kr;
        const bool ok = idx < TILE_CHUNKS && pos < n && ch < HDIM / 8;
        const long at = long(pos) * ld + ch * 8;
        pk[c] = ok ? *(const device uint4*)(kbase + at) : uint4(0);
        pv[c] = ok ? *(const device uint4*)(vbase + at) : uint4(0);
      }
    };
    const int n_tiles = (n + BK - 1) / BK;
    fetch(0);
    for (int tile = 0; tile < n_tiles; ++tile) {
      threadgroup_barrier(mem_flags::mem_threadgroup);  // the last tile's reads of K, V and P are done
      for (int c = 0; c < PER; ++c) {
        const int idx = int(tid) + c * 128;
        if (idx < TILE_CHUNKS) {
          ((threadgroup uint4*)sK)[idx] = pk[c];
          ((threadgroup uint4*)sV)[idx] = pv[c];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tile + 1 < n_tiles) fetch(tile + 1);

      auto sc = sop.template get_destination_cooperative_tensor<TQ, TK, float>();
      sop.run(tq, tk, sc);
      sc.store(ts);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Online softmax over row r, this thread's 16 columns.
      float sv[16];
      float mx = -INFINITY;
      for (int j = 0; j < 16; ++j) {
        const int c = side * 16 + j;
        sv[j] = tile * BK + c < n ? sS[r * BK + c] * a.scale : -INFINITY;
        mx = max(mx, sv[j]);
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      threadgroup_barrier(mem_flags::mem_threadgroup);  // every row's scores are read: P may reuse them
      const float mn = max(m, mx);
      const float corr = mn == -INFINITY ? 1.0f : exp(m - mn);
      float sum = 0.0f;
      for (int j = 0; j < 16; ++j) {
        const bfloat pj = bfloat(sv[j] == -INFINITY ? 0.0f : exp(sv[j] - mn));
        sum += float(pj);  // the rounded probabilities, as P V sees them
        sP[r * BK + side * 16 + j] = pj;
      }
      sum += simd_shuffle_xor(sum, 1);
      l = l * corr + sum;
      m = mn;
      if (side == 0) sCorr[r] = corr;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint16_t i = 0; i < o.get_capacity(); ++i)
        if (o.is_valid_element(i)) o[i] *= sCorr[o.get_multidimensional_index(i)[1]];
      oop.run(tp, tv, o);
    }

    if (side == 0) sL[r] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
      if (!o.is_valid_element(i)) continue;
      const auto at = o.get_multidimensional_index(i);
      const int row = at[1], d = at[0];
      if (row < nq && d < HDIM) a.out[long(r0 + j0 + row) * HD + long(h) * HDIM + d] = to_bf(o[i] / sL[row]);
    }
  }
}
