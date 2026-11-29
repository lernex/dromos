// The vision tower's own kernels (kernels.h, "The vision tower"): LayerNorm, GELU, and the attention within each
// image tile for GPUs without neural accelerators (nax/vision.metal has the flash form for those with them).

// One threadgroup per row, float32 throughout; the row's values stay in registers between the two sums
// (dim <= 4 * threads).
template <int XB, int YB>
kernel void layernorm(constant LayerNormArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
  threadgroup float scratch[32];
  const long base = long(row) * a.dim;
  float v[4];
  float sum = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const int i = int(tid) + k * int(threads);
    v[k] = i < a.dim ? load_val(a.x, base + i, XB) : 0.0f;
    sum += v[k];
  }
  const float mean = group_sum(sum, scratch, tid, threads) / a.dim;
  float sq = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const int i = int(tid) + k * int(threads);
    const float d = i < a.dim ? v[k] - mean : 0.0f;
    sq += d * d;
  }
  const float rstd = rsqrt(group_sum(sq, scratch, tid, threads) / a.dim + a.eps);
  for (int k = 0; k < 4; ++k) {
    const int i = int(tid) + k * int(threads);
    if (i < a.dim) store_val(a.y, base + i, (v[k] - mean) * rstd * bf(a.w[i]) + bf(a.b[i]), YB);
  }
}
template [[host_name("layernorm_00")]] kernel void layernorm<0, 0>(constant LayerNormArgs&, uint, uint, uint);
template [[host_name("layernorm_01")]] kernel void layernorm<0, 1>(constant LayerNormArgs&, uint, uint, uint);
template [[host_name("layernorm_10")]] kernel void layernorm<1, 0>(constant LayerNormArgs&, uint, uint, uint);
template [[host_name("layernorm_11")]] kernel void layernorm<1, 1>(constant LayerNormArgs&, uint, uint, uint);

// One simdgroup per row, eight rows a threadgroup, for rows of at most 32 * 40 values (the tower's 1152): each lane
// keeps its values in registers, and the sums are simdgroup sums, with no threadgroup barrier.
template <int XB, int YB>
kernel void layernorm_rows(constant LayerNormArgs& a [[buffer(0)]], uint g [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NV = 40;
  const long row = long(g) * 8 + sg;
  if (row >= a.rows) return;
  const long base = row * a.dim;
  float v[NV];
  float sum = 0.0f;
  for (int k = 0; k < NV; ++k) {
    const int i = int(lane) + 32 * k;
    v[k] = i < a.dim ? load_val(a.x, base + i, XB) : 0.0f;
    sum += v[k];
  }
  const float mean = simd_sum(sum) / a.dim;
  float sq = 0.0f;
  for (int k = 0; k < NV; ++k) {
    const int i = int(lane) + 32 * k;
    const float d = i < a.dim ? v[k] - mean : 0.0f;
    sq += d * d;
  }
  const float rstd = rsqrt(simd_sum(sq) / a.dim + a.eps);
  for (int k = 0; k < NV; ++k) {
    const int i = int(lane) + 32 * k;
    if (i < a.dim) store_val(a.y, base + i, (v[k] - mean) * rstd * bf(a.w[i]) + bf(a.b[i]), YB);
  }
}
template [[host_name("layernorm_rows_00")]] kernel void layernorm_rows<0, 0>(constant LayerNormArgs&, uint, uint, uint);
template [[host_name("layernorm_rows_01")]] kernel void layernorm_rows<0, 1>(constant LayerNormArgs&, uint, uint, uint);
template [[host_name("layernorm_rows_10")]] kernel void layernorm_rows<1, 0>(constant LayerNormArgs&, uint, uint, uint);
template [[host_name("layernorm_rows_11")]] kernel void layernorm_rows<1, 1>(constant LayerNormArgs&, uint, uint, uint);

// erf in float32, which the Metal library lacks: Eigen's rational approximation on [-4, 4] (a few ulps; erf is 1 to
// float precision past 4).
inline float erf_f32(float a) {
  const float x = clamp(a, -4.0f, 4.0f), x2 = x * x;
  float p = fma(x2, -2.72614225801306e-10f, 2.77068142495902e-08f);
  p = fma(p, x2, -2.10102402082508e-06f);
  p = fma(p, x2, -5.69250639462346e-05f);
  p = fma(p, x2, -7.34990630326855e-04f);
  p = fma(p, x2, -2.95459980854025e-03f);
  p = fma(p, x2, -1.60960333262415e-02f);
  p *= x;
  float q = fma(x2, -1.45660718464996e-05f, -2.13374055278905e-04f);
  q = fma(q, x2, -1.68282697438203e-03f);
  q = fma(q, x2, -7.37332916720468e-03f);
  q = fma(q, x2, -1.42647390514189e-02f);
  return p / q;
}

inline float gelu_of(float x, int approximate) {
  // tanh(u) = 1 - 2 / (exp(2u) + 1): a few float ulps, far below the bf16 the products round the result to, and
  // several times cheaper than precise::tanh.
  if (approximate) {
    const float u = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (2.0f - 2.0f / (exp(2.0f * u) + 1.0f));
  }
  return 0.5f * x * (1.0f + erf_f32(x * 0.7071067811865476f));
}

template <int XB, int YB>
kernel void gelu(constant GeluArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]]) {
  const int c = gid.x;
  if (c >= a.cols) return;
  for (long r = gid.y; r < a.rows; r += grid.y)
    store_val(a.y, r * a.ld_y + c, gelu_of(load_val(a.x, r * a.ld_x + c, XB), a.approximate), YB);
}
template [[host_name("gelu_00")]] kernel void gelu<0, 0>(constant GeluArgs&, uint2, uint2);
template [[host_name("gelu_01")]] kernel void gelu<0, 1>(constant GeluArgs&, uint2, uint2);
template [[host_name("gelu_10")]] kernel void gelu<1, 0>(constant GeluArgs&, uint2, uint2);
template [[host_name("gelu_11")]] kernel void gelu<1, 1>(constant GeluArgs&, uint2, uint2);

// Four columns a thread, for bf16 rows whose strides and width are multiples of four (the tower's).
template <int APPROX>
kernel void gelu4_bf16(constant GeluArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]],
                       uint2 grid [[threads_per_grid]]) {
  const int c = int(gid.x) * 4;
  if (c >= a.cols) return;
  for (long r = gid.y; r < a.rows; r += grid.y) {
    const ushort4 in = *(const device ushort4*)((const device ushort*)a.x + r * a.ld_x + c);
    ushort4 out;
    out.x = to_bf(gelu_of(bf(in.x), APPROX));
    out.y = to_bf(gelu_of(bf(in.y), APPROX));
    out.z = to_bf(gelu_of(bf(in.z), APPROX));
    out.w = to_bf(gelu_of(bf(in.w), APPROX));
    *(device ushort4*)((device ushort*)a.y + r * a.ld_y + c) = out;
  }
}
template [[host_name("gelu4_bf16_0")]] kernel void gelu4_bf16<0>(constant GeluArgs&, uint2, uint2);
template [[host_name("gelu4_bf16_1")]] kernel void gelu4_bf16<1>(constant GeluArgs&, uint2, uint2);

// The attention within each tile, for a head of 72: a threadgroup of 128 threads takes 32 query rows of one tile and
// one head, four threads to a row, each with 18 of its dims; keys and values go through threadgroup memory 32 rows
// at a time, and the softmax runs online, one key at a time, in float32.
kernel void vision_attention(constant VisionAttnArgs& a [[buffer(0)]], threadgroup ushort* smem [[threadgroup(0)]],
                             uint g [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  constexpr int R = 32, BK = 32, D = 72, QD = D / 4;
  threadgroup ushort* sK = smem;         // [BK][D]
  threadgroup ushort* sV = smem + BK * D;  // [BK][D]
  const int H = a.H;
  const long ld = a.ld_qkv, HD = long(H) * D;
  int total = 0;
  for (int t = 0; t < a.n_tiles; ++t) total += (a.cu[t + 1] - a.cu[t] + R - 1) / R * H;
  const int row = int(tid) >> 2, part = int(tid) & 3;
  for (int item = int(g); item < total; item += int(groups)) {
    int t = 0, rest = item;
    for (; t < a.n_tiles; ++t) {
      const int k = (a.cu[t + 1] - a.cu[t] + R - 1) / R * H;
      if (rest < k) break;
      rest -= k;
    }
    const int n = a.cu[t + 1] - a.cu[t], r0 = a.cu[t];
    const int h = rest % H, i = rest / H * R + row;
    const bool live = i < n;
    float q[QD], o[QD];
    const device ushort* qp = a.qkv + long(r0 + min(i, n - 1)) * ld + h * D + part * QD;
    for (int d = 0; d < QD; ++d) {
      q[d] = bf(qp[d]) * a.scale;
      o[d] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int k0 = 0; k0 < n; k0 += BK) {
      const int nk = min(BK, n - k0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int e = int(tid); e < nk * D; e += 128) {
        const int kr = e / D, d = e % D;
        const long at = long(r0 + k0 + kr) * ld + HD + h * D + d;
        sK[e] = a.qkv[at];
        sV[e] = a.qkv[at + HD];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int j = 0; j < nk; ++j) {
        float s = 0.0f;
        for (int d = 0; d < QD; ++d) s += q[d] * bf(sK[j * D + part * QD + d]);
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 2);
        const float mn = max(m, s);
        const float corr = exp(m - mn), p = exp(s - mn);
        l = l * corr + p;
        for (int d = 0; d < QD; ++d) o[d] = o[d] * corr + p * bf(sV[j * D + part * QD + d]);
        m = mn;
      }
    }
    if (live) {
      device ushort* op = a.out + long(r0 + i) * HD + h * D + part * QD;
      const float inv = 1.0f / l;
      for (int d = 0; d < QD; ++d) op[d] = to_bf(o[d] * inv);
    }
  }
}
