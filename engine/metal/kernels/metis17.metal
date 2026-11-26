// Metis-1.7's own kernels (kernels.h, "Metis-1.7"), as engine/cuda/metis17.cu has them: the dynamic hyper-connections,
// the Mamba-3 SISO scan, the compressed attention and its caches, the null-slot routing and the n-gram gate. Every
// kernel works on one token, one (sequence, head) or one (sequence, block) at a time, with its sums in a fixed order,
// so a row's bits never depend on the other rows of its step. Every output is written by one thread.

constant constexpr int kM17S = 4;        // residual streams
constant constexpr int kM17P = 64;       // Mamba-3 head dim
constant constexpr int kM17N = 128;      // state dims
constant constexpr int kM17R = 32;       // rotary angles
constant constexpr int kM17Heads = 16;   // attention heads
constant constexpr int kM17Dh = 256;     // attention head dim
constant constexpr int kM17Window = 128; // the sliding window
constant constexpr int kM17Base = 4096;  // YaRN's base context
constant constexpr float kM17Pi = 3.14159265358979323846f;
constant constexpr int kM17Threads = 256;
constant constexpr int kM17Tile = 16;    // keys per threadgroup tile of the attention
constant constexpr int kM17Stride = 16;  // tokens of a CSA selection group
constant constexpr int kM17IdxQ = 2048;  // the indexer query's columns in a projection row: 16 heads of 64, 16 logits
constant constexpr int kM17Entry = 1040;
constant constexpr int kM17PickThreads = 512;
constant constexpr int kM17MaxTopK = 2048;

inline float m17_round_bf16(float x) { return bf(to_bf(x)); }

// YaRN's frequency and magnitude for a rotary series of `len` positions (rope: inverse frequencies [32], ramps [32]).
inline void m17_yarn(device const float* rope, int len, int i, thread float& freq, thread float& mscale) {
  const float inv = rope[i];
  if (len <= kM17Base) {
    freq = inv;
    mscale = 1.0f;
    return;
  }
  const float scale = float(len) / float(kM17Base);
  const float ramp = rope[32 + i];
  freq = (1.0f - ramp) * (inv / scale) + ramp * inv;
  mscale = 0.1f * log(scale) + 1.0f;
}

// Rotates the pair (x[2j], x[2j + 1]) of a threadgroup row by (cs, sn).
inline void m17_rot_pair(threadgroup float* x, int j, float cs, float sn) {
  const float x0 = x[2 * j], x1 = x[2 * j + 1];
  x[2 * j] = x0 * cs - x1 * sn;
  x[2 * j + 1] = x0 * sn + x1 * cs;
}

// ---- hyper-connections -----------------------------------------------------------------------------

// One threadgroup per token. Thread tid holds columns tid + 256 k (k < 8) of the four streams in registers; the first
// simdgroup computes the token's coefficients (16 lanes run the Sinkhorn sweeps on the 4 x 4 matrix, one entry each).
kernel void m17_mhc_read(constant M17MhcReadArgs& a [[buffer(0)]], uint t [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[32];
  threadgroup float coef[24];
  const int D = a.D;
  const int tok = int(t);
  device float* row = a.streams + long(tok) * kM17S * D;
  float v[kM17S][8];
  float ss = 0.0f;
  for (int k = 0; k < 8; ++k) {
    const int c = int(tid) + k * kM17Threads;
    for (int s = 0; s < kM17S; ++s) {
      v[s][k] = c < D ? row[s * D + c] : 0.0f;
      ss = fma(v[s][k], v[s][k], ss);
    }
  }
  ss = group_sum(ss, red, tid, kM17Threads);
  if (tid < 32) {
    const uint lane = tid;
    const float r = rsqrt(ss / float(kM17S * D) + 1e-6f);
    float raw = 0.0f;
    if (lane < 24) {
      const float al = a.alpha[lane < 16 ? 0 : (lane < 20 ? 1 : 2)];
      raw = a.base[lane] + al * (r * a.proj[long(tok) * a.ld_proj + lane]);
    }
    // Sinkhorn in the log domain on lanes 0..15 (lane = 4 * row + col): rows are groups of 4 adjacent lanes (xor 1, 2),
    // columns the lanes 4 apart (xor 4, 8). Lanes 16..31 carry zeros through the same shuffles.
    float lm = lane < 16 ? raw + (((lane >> 2) == (lane & 3u)) ? 2.0f : 0.0f) : 0.0f;
    for (int it = 0; it < a.iters; ++it) {
      float mx = max(lm, simd_shuffle_xor(lm, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      float e = exp(lm - mx);
      e += simd_shuffle_xor(e, 1);
      e += simd_shuffle_xor(e, 2);
      lm -= mx + log(e);
      mx = max(lm, simd_shuffle_xor(lm, 4));
      mx = max(mx, simd_shuffle_xor(mx, 8));
      e = exp(lm - mx);
      e += simd_shuffle_xor(e, 4);
      e += simd_shuffle_xor(e, 8);
      lm -= mx + log(e);
    }
    // the read (lanes 16..19) and write (20..23) softmaxes: groups of 4 adjacent lanes again
    const float g = (lane >= 16 && lane < 24) ? raw : 0.0f;
    float gm = max(g, simd_shuffle_xor(g, 1));
    gm = max(gm, simd_shuffle_xor(gm, 2));
    const float ge = exp(g - gm);
    float gs = ge + simd_shuffle_xor(ge, 1);
    gs += simd_shuffle_xor(gs, 2);
    if (lane < 16) coef[lane] = exp(lm);
    else if (lane < 24) coef[lane] = ge / gs;
    if (lane >= 20 && lane < 24) a.write_out[long(tok) * 4 + (lane - 20)] = a.scale * (ge / gs);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float src[8];
  float ss2 = 0.0f;
  for (int k = 0; k < 8; ++k) {
    const int c = int(tid) + k * kM17Threads;
    float acc = 0.0f;
    for (int i = 0; i < kM17S; ++i) acc = fma(coef[16 + i], v[i][k], acc);
    src[k] = acc;
    ss2 = fma(acc, acc, ss2);
    if (c < D) {
      for (int o = 0; o < kM17S; ++o) {
        float m = 0.0f;
        for (int i = 0; i < kM17S; ++i) m = fma(coef[o * kM17S + i], v[i][k], m);
        row[o * D + c] = m;
      }
    }
  }
  ss2 = group_sum(ss2, red, tid, kM17Threads);
  const float rinv = rsqrt(ss2 / float(D) + a.eps);
  for (int k = 0; k < 8; ++k) {
    const int c = int(tid) + k * kM17Threads;
    if (c < D) store_val(a.h, long(tok) * D + c, src[k] * rinv * bf(a.norm_w[c]), a.h_bf16);
  }
}

// streams[t, s] += write[t, s] * update[t]; save = streams (when set); streams[t, s] += gate * src[t, s] (when gate is).
kernel void m17_mhc_write(constant M17MhcWriteArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x), t = int(gid.y);
  if (c >= a.D || t >= a.T) return;
  const float u = a.update[long(t) * a.D + c];
  const float g = a.gate ? a.gate[c] : 0.0f;
  for (int s = 0; s < kM17S; ++s) {
    const long i = (long(t) * kM17S + s) * a.D + c;
    float x = fma(a.write[long(t) * kM17S + s], u, a.streams[i]);
    if (a.save) a.save[i] = x;
    if (a.gate) x = fma(g, a.src[i], x);
    a.streams[i] = x;
  }
}

// out[t, c] = mean_s streams[t, s, c] + gate[c] * exit[t, c].
kernel void m17_final(constant M17FinalArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x), t = int(gid.y);
  if (c >= a.D || t >= a.T) return;
  device const float* x = a.streams + long(t) * kM17S * a.D + c;
  float acc = 0.0f;
  for (int s = 0; s < kM17S; ++s) acc += x[s * a.D];
  acc = acc / float(kM17S);
  if (a.gate) acc = fma(a.gate[c], a.exit[long(t) * a.D + c], acc);
  a.out[long(t) * a.D + c] = acc;
}

// ---- Mamba-3 ---------------------------------------------------------------------------------------

// One threadgroup per (head, sequence), walking the sequence's tokens in order. Thread tid = 4 p + q holds the state
// row p over the columns [32 q, 32 q + 32) in registers for the whole sequence.
kernel void m17_mamba3(constant M17MambaArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sh_k[kM17N], sh_q[kM17N], sh_kprev[kM17N], sh_v[kM17P], sh_vprev[kM17P], sh_y[kM17P];
  threadgroup float sh_ang[kM17R], sh_cos[kM17R], sh_sin[kM17R], sh_red[9], sh_sc[4];
  const int H = a.H, h = int(tg.x), seq = int(tg.y);
  const int HP = H * kM17P;
  const int t0 = a.cu[seq], t1 = a.cu[seq + 1];
  if (t0 == t1) return;
  const long slot = a.slots[seq];
  const bool fresh = a.has_state[seq] == 0;
  const int pp = int(tid) >> 2, q = int(tid) & 3;
  device float* ssm = a.ssm + (slot * H + h) * kM17P * kM17N + pp * kM17N + q * 32;
  device float* ang_g = a.angle + (slot * H + h) * kM17R;
  device float* k_g = a.kst + (slot * H + h) * kM17N;
  device float* v_g = a.vst + (slot * H + h) * kM17P;

  float s[32];
  for (int i = 0; i < 32; ++i) s[i] = fresh ? 0.0f : ssm[i];
  if (tid < kM17R) sh_ang[tid] = fresh ? 0.0f : ang_g[tid];
  if (tid < kM17N) sh_kprev[tid] = fresh ? 0.0f : k_g[tid];
  if (tid < kM17P) sh_vprev[tid] = fresh ? 0.0f : v_g[tid];
  const float dt_bias = a.dt_bias[h], Dh = a.D[h];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int t = t0; t < t1; ++t) {
    device const float* c = a.ctrl + long(t) * a.ld_ctrl;
    // B (threads 0..127) and C (128..255), with their sums of squares per simdgroup
    const float bc = c[tid];
    const float sq = simd_sum(bc * bc);
    if ((tid & 31) == 0) sh_red[tid >> 5] = sq;
    if (tid == 0) {
      const float dd_dt = c[2 * kM17N + h], dd_a = c[2 * kM17N + H + h], tr = c[2 * kM17N + 2 * H + h];
      const float dt = softplus(dd_dt + dt_bias);
      const float neg = min(dd_a, 0.0f), pos = max(dd_a, 0.0f);
      const float aa = -max(pos + 1.0f / (1.0f - neg), 1e-4f);
      const float decay = exp(aa * dt);
      const float sg = sigmoid(tr);
      sh_sc[0] = dt;
      sh_sc[1] = decay;
      sh_sc[2] = decay * (dt * (1.0f - sg));
      sh_sc[3] = dt * sg;
    }
    if (tid < kM17P) sh_v[tid] = a.zx[long(t) * a.ld_zx + HP + h * kM17P + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kM17R) {
      float th = sh_ang[tid] + tanh(c[2 * kM17N + 3 * H + int(tid)]) * kM17Pi * sh_sc[0];
      th = th - 2.0f * kM17Pi * floor(th / (2.0f * kM17Pi));
      sh_ang[tid] = th;
      sh_sin[tid] = sin(th);
      sh_cos[tid] = cos(th);
    }
    if (tid < kM17N) {
      const float r = rsqrt((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) / float(kM17N) + a.eps);
      sh_k[tid] = bc * r * bf(a.B_norm[tid]) + a.B_bias[h * kM17N + int(tid)];
    } else {
      const int n = int(tid) - kM17N;
      const float r = rsqrt((sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7]) / float(kM17N) + a.eps);
      sh_q[n] = bc * r * bf(a.C_norm[n]) + a.C_bias[h * kM17N + n];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2 * kM17R) {
      const int j = int(tid) & (kM17R - 1);
      if (tid < kM17R) m17_rot_pair(sh_k, j, sh_cos[j], sh_sin[j]);
      else m17_rot_pair(sh_q, j, sh_cos[j], sh_sin[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const float decay = sh_sc[1], beta = sh_sc[2], gamma = sh_sc[3];
      const float vp = sh_vprev[pp] * beta, vc = sh_v[pp] * gamma;
      float acc = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const int n = q * 32 + i;
        s[i] = fma(decay, s[i], fma(vp, sh_kprev[n], vc * sh_k[n]));
        acc = fma(s[i], sh_q[n], acc);
      }
      acc += simd_shuffle_xor(acc, 1);
      acc += simd_shuffle_xor(acc, 2);
      if (q == 0) sh_y[pp] = fma(Dh, sh_v[pp], acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
      const float y0 = sh_y[tid], y1 = sh_y[tid + 32];
      const float s2 = simd_sum(y0 * y0 + y1 * y1);
      if (tid == 0) sh_red[8] = rsqrt(s2 / float(kM17P) + a.eps);
    }
    if (tid < kM17N) sh_kprev[tid] = sh_k[tid];
    if (tid < kM17P) sh_vprev[tid] = sh_v[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < kM17P) {
      const int col = h * kM17P + int(tid);
      const float z = a.zx[long(t) * a.ld_zx + col];
      const float o = sh_y[tid] * sh_red[8] * bf(a.gate_w[col]) * silu(z);
      store_val(a.out, long(t) * HP + col, o, a.out_bf16);
    }
  }
  for (int i = 0; i < 32; ++i) ssm[i] = s[i];
  if (tid < kM17R) ang_g[tid] = sh_ang[tid];
  if (tid < kM17N) k_g[tid] = sh_kprev[tid];
  if (tid < kM17P) v_g[tid] = sh_vprev[tid];
}

// ---- attention -------------------------------------------------------------------------------------

// q_lat and the window key of one token: two RMSNorms over slices of its projection row (one threadgroup per token).
kernel void m17_attn_prep(constant M17PrepArgs& a [[buffer(0)]], uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[32];
  device const float* row = a.proj + long(t) * a.ld;
  const float x = row[tid], y = row[tid + 256], k = row[512 + tid];
  const float sq = group_sum(x * x + y * y, red, tid, kM17Threads);
  const float rq = rsqrt(sq / 512.0f + a.eps);
  a.q_lat[long(t) * 512 + tid] = to_bf(x * rq * bf(a.q_norm[tid]));
  a.q_lat[long(t) * 512 + tid + 256] = to_bf(y * rq * bf(a.q_norm[tid + 256]));
  const float sk = group_sum(k * k, red, tid, kM17Threads);
  const float rk = rsqrt(sk / 256.0f + a.eps);
  a.key[long(t) * kM17Dh + tid] = to_bf(k * rk * bf(a.kv_norm[tid]));
}

// A compress row of position `pos` of a sequence (its raw row from column 768): from the step (positions from its
// start) or the raw ring.
inline device const float* m17_raw_row(device const float* proj, int ld, const thread M17CacheArgs& c, long slot,
                                       int t0, int start, int pos) {
  if (pos >= start) return proj + long(t0 + pos - start) * ld + 768;
  return c.raw + (slot * c.ring + pos % c.ring) * c.raw_width;
}

// One CSA pooling series over the 4 positions from `first` (zero rows before position 0), for dimension d of the
// series s: score at raw column base + 2 w s + d, value at that + w, bias row (s * 4 + r) of `bias` (width w).
inline float m17_csa_series(device const float* proj, int ld, const thread M17CacheArgs& c,
                            device const ushort* bias, long slot, int t0, int start, int first, int s, int base,
                            int w, int d) {
  float sc[4], kv[4], mx = -INFINITY;
  for (int r = 0; r < 4; ++r) {
    const int pos = first + r;
    float a = 0.0f, v = 0.0f;
    if (pos >= 0) {
      device const float* row = m17_raw_row(proj, ld, c, slot, t0, start, pos);
      a = row[base + 2 * w * s + d];
      v = row[base + 2 * w * s + w + d];
    }
    sc[r] = a + bf(bias[(s * 4 + r) * w + d]);
    kv[r] = v;
    mx = max(mx, sc[r]);
  }
  float l = 0.0f, acc = 0.0f;
  for (int r = 0; r < 4; ++r) {
    const float e = exp(sc[r] - mx);
    l += e;
    acc += e * kv[r];
  }
  return acc / l;
}

// One threadgroup per (sequence, block it may complete); thread d pools dimension d.
kernel void m17_attn_pool(constant M17PoolArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[32];
  const M17CacheArgs c = a.cache;
  const int seq = int(tg.x);
  const int t0 = a.step.cu[seq], n = a.step.cu[seq + 1] - t0;
  const int start = a.step.start[seq];
  const int b = start / c.ratio + int(tg.y);
  if (n == 0 || (b + 1) * c.ratio > start + n || b >= c.cap) return;
  const long slot = a.step.slots[seq];
  float pooled;
  if (c.ratio == 128) {
    // HCA: one series over the block's 128 rows, score [0, 256) + pos_bias[r], value [256, 512)
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int r = 0; r < kM17Window; ++r) {
      device const float* row = m17_raw_row(a.proj, a.ld, c, slot, t0, start, b * kM17Window + r);
      const float sc = row[tid] + bf(c.pos_bias[r * kM17Dh + int(tid)]);
      const float kv = row[256 + tid];
      const float mn = max(m, sc);
      const float f = exp(m - mn), e = exp(sc - mn);
      l = l * f + e;
      acc = acc * f + e * kv;
      m = mn;
    }
    pooled = acc / l;
  } else {
    // CSA: series 0 over positions 4b .. 4b + 3, series 1 over 4b - 2 .. 4b + 1; a position before 0 is a zero row that
    // still takes its weight.
    const float s0 = m17_csa_series(a.proj, a.ld, c, c.pos_bias, slot, t0, start, 4 * b, 0, 0, kM17Dh, int(tid));
    const float s1 = m17_csa_series(a.proj, a.ld, c, c.pos_bias, slot, t0, start, 4 * b - 2, 1, 0, kM17Dh, int(tid));
    pooled = 0.5f * (s0 + s1);
  }
  const float sq = group_sum(pooled * pooled, red, tid, kM17Threads);
  const float r = rsqrt(sq / float(kM17Dh) + a.eps);
  c.blocks[(slot * c.cap + b) * kM17Dh + int(tid)] = to_bf(pooled * r * bf(c.kv_norm[tid]));
  if (c.index != nullptr) {
    // The indexer's key: the same two series over its 64 dims, from raw column 1024, on threads 0..63; the others add
    // zeros to the norm's sum.
    float p = 0.0f;
    if (tid < 64) {
      const float s0 = m17_csa_series(a.proj, a.ld, c, c.idx_bias, slot, t0, start, 4 * b, 0, 1024, 64, int(tid));
      const float s1 = m17_csa_series(a.proj, a.ld, c, c.idx_bias, slot, t0, start, 4 * b - 2, 1, 1024, 64, int(tid));
      p = 0.5f * (s0 + s1);
    }
    const float s2 = group_sum(p * p, red, tid, kM17Threads);
    if (tid < 64) {
      const float ri = rsqrt(s2 / 64.0f + a.eps);
      c.index[(slot * c.cap + b) * 64 + int(tid)] = to_bf(p * ri * bf(c.idx_norm[tid]));
    }
  }
}

// YaRN and the rotary tails: see m17_yarn. The attention of every token over its window (positions p - 127 .. p, the
// step's own keys and the window ring), the compressed blocks it may see, and a learned sink logit per head: one
// online softmax per head over tiles of kM17Tile keys that the threadgroup loads and ropes once for all 16 heads.
// One threadgroup per token, 16 simdgroups (one head each); lane l holds dims [8 l, 8 l + 8).
kernel void m17_attention(constant M17AttnArgs& a [[buffer(0)]], uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tile[kM17Tile][kM17Dh];
  threadgroup int tile_pos[kM17Tile];
  threadgroup float fw[32], fb[32], msw, msb;
  const M17CacheArgs c = a.cache;
  const int tok = int(t);
  const uint warp = tid >> 5, lane = tid & 31u;
  const int seq = a.step.tok_seq[tok], p = a.step.tok_pos[tok];
  const int t0 = a.step.cu[seq], start = a.step.start[seq];
  const int end = start + (a.step.cu[seq + 1] - t0);  // the sequence's length after this step
  const long slot = a.step.slots[seq];
  const int ratio = c.ratio;
  const int blk_len = (end + ratio - 1) / ratio;
  if (tid < 32) {
    float f, ms;
    m17_yarn(a.rope, end, int(tid), f, ms);
    fw[tid] = f;
    if (tid == 0) msw = ms;
    m17_yarn(a.rope, blk_len, int(tid), f, ms);
    fb[tid] = f;
    if (tid == 0) msb = ms;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // the query of head `warp`: lane holds dims [8 lane, 8 lane + 8)
  float qv[8];
  {
    device const float* qr = a.qfull + (long(tok) * kM17Heads + warp) * kM17Dh + lane * 8;
    float ss = 0.0f;
    for (int i = 0; i < 8; ++i) {
      qv[i] = qr[i];
      ss = fma(qv[i], qv[i], ss);
    }
    ss = simd_sum(ss);
    const float r = rsqrt(ss / float(kM17Dh) + a.eps);
    for (int i = 0; i < 8; ++i) qv[i] = qv[i] * r * bf(a.q_head_norm[lane * 8 + i]);
    // rotate halves over [192, 256): lanes 24..27 hold the first half, 28..31 the second; lane l pairs with l ^ 4
    float other[8];
    for (int i = 0; i < 8; ++i) other[i] = simd_shuffle_xor(qv[i], 4);
    if (lane >= 24) {
      const bool first = lane < 28;
      const int f0 = int(lane & 3u) * 8;
      for (int i = 0; i < 8; ++i) {
        const float ang = float(p) * fw[f0 + i];
        const float sn = sin(ang) * msw, cs = cos(ang) * msw;
        qv[i] = first ? qv[i] * cs - other[i] * sn : qv[i] * cs + other[i] * sn;
      }
    }
  }

  // the keys: the window, then the blocks
  const int w_lo = max(0, p - kM17Window + 1);
  const int n_win = p - w_lo + 1;
  int b_lo = 0;
  const int b_hi = min(p / ratio, c.cap);
  const bool use_sel = a.selected != nullptr && ratio == 4 && end > kM17Base;
  if (ratio == 4 && end <= kM17Base) b_lo = max(0, (p / kM17Window + 1) * (kM17Window / 4) - a.horizon);
  const int n_blk = use_sel ? a.top_k : max(0, b_hi - b_lo);
  const int total = n_win + n_blk;

  float m = -INFINITY, l = 0.0f, acc[8];
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
  const float scale = rsqrt(float(kM17Dh));

  for (int k0 = 0; k0 < total; k0 += kM17Tile) {
    const int nk = min(kM17Tile, total - k0);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous tile is consumed
    // load: simdgroup w loads key w (of the tile), lane l dims [8 l, 8 l + 8); 16 keys per tile, one per simdgroup
    {
      const int kk = int(warp);
      const int d0 = int(lane) * 8;
      bool have = false;
      int pos = -1;
      device const ushort* src = a.key;
      if (kk < nk) {
        const int j = k0 + kk;
        if (j < n_win) {
          const int wp = w_lo + j;
          if (wp >= start) src = a.key + (long(t0) + wp - start) * kM17Dh;
          else src = c.window + (slot * kM17Window + wp % kM17Window) * kM17Dh;
          pos = wp;
          have = true;
        } else {
          const int bi = use_sel ? a.selected[long(tok) * a.top_k + (j - n_win)] : b_lo + (j - n_win);
          if (bi >= 0 && bi < b_hi) {
            src = c.blocks + (slot * c.cap + bi) * kM17Dh;
            pos = bi;
            have = true;
          }
        }
      }
      for (int i = 0; i < 8; ++i) tile[kk][d0 + i] = have ? bf(src[d0 + i]) : 0.0f;
      if (lane == 0) tile_pos[kk] = have ? pos : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // rope the tile's tails: 16 keys x 32 pairs, one pair per thread
    {
      const int kk = int(tid) >> 5, i = int(tid) & 31;
      const int pos = tile_pos[kk];
      if (kk < nk && pos >= 0) {
        const bool win = (k0 + kk) < n_win;
        const float ang = float(pos) * (win ? fw[i] : fb[i]);
        const float ms = win ? msw : msb;
        const float sn = sin(ang) * ms, cs = cos(ang) * ms;
        const float x1 = tile[kk][192 + i], x2 = tile[kk][224 + i];
        tile[kk][192 + i] = x1 * cs - x2 * sn;
        tile[kk][224 + i] = x2 * cs + x1 * sn;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < nk; ++kk) {
      if (tile_pos[kk] < 0) continue;  // a selected slot with no block (uniform across the simdgroup)
      float d = 0.0f;
      for (int i = 0; i < 8; ++i) d = fma(qv[i], tile[kk][lane * 8 + i], d);
      d = simd_sum(d) * scale;
      const float mn = max(m, d);
      const float f = exp(m - mn), e = exp(d - mn);
      l = l * f + e;
      for (int i = 0; i < 8; ++i) acc[i] = fma(e, tile[kk][lane * 8 + i], acc[i] * f);
      m = mn;
    }
  }
  // the sink joins the softmax with no value
  const float sk = a.sink[warp];
  const float mn = max(m, sk);
  const float f = exp(m - mn);
  l = l * f + exp(sk - mn);
  for (int i = 0; i < 8; ++i) a.out[(long(tok) * kM17Heads + warp) * kM17Dh + lane * 8 + i] = acc[i] * f / l;
}

// The rings after the step: a token among its sequence's last 128 writes its key to the window ring, and one among the
// last `ring` writes its compress row to the raw ring. The first token of the sequence's last selection group writes
// its indexer query row to the entry.
kernel void m17_attn_store(constant M17StoreArgs& a [[buffer(0)]], uint t [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const M17CacheArgs c = a.cache;
  const int tok = int(t);
  const int seq = a.step.tok_seq[tok], p = a.step.tok_pos[tok];
  const int end = a.step.start[seq] + (a.step.cu[seq + 1] - a.step.cu[seq]);
  const long slot = a.step.slots[seq];
  if (p >= end - kM17Window)
    c.window[(slot * kM17Window + p % kM17Window) * kM17Dh + tid] = a.key[long(tok) * kM17Dh + tid];
  if (p >= end - c.ring) {
    device float* dst = c.raw + (slot * c.ring + p % c.ring) * c.raw_width;
    device const float* src = a.proj + long(tok) * a.ld + 768;
    for (int i = int(tid); i < c.raw_width; i += kM17Threads) dst[i] = src[i];
  }
  if (c.entry != nullptr && p == (end - 1) / kM17Stride * kM17Stride) {
    device float* dst = c.entry + slot * kM17Entry;
    device const float* src = a.proj + long(tok) * a.ld + kM17IdxQ;
    for (int i = int(tid); i < kM17Entry; i += kM17Threads) dst[i] = src[i];
  }
}

// ---- CSA's indexer ---------------------------------------------------------------------------------

// Selection group `row` of the step: its sequence and its first position, or seq = -1 past the last group. A sequence
// of n tokens from `start` has the groups start / 16 .. (start + n - 1) / 16, in order, after those of the sequences
// before it.
inline void m17_index_group(constant M17IndexArgs& a, int row, thread int& seq, thread int& entry) {
  seq = -1;
  entry = 0;
  int base = 0;
  for (int s = 0; s < a.n_seq; ++s) {
    const int n = a.step.cu[s + 1] - a.step.cu[s];
    if (n <= 0) continue;
    const int st = a.step.start[s];
    const int g = (st + n - 1) / kM17Stride - st / kM17Stride + 1;
    if (row < base + g) {
      seq = s;
      entry = (st / kM17Stride + row - base) * kM17Stride;
      return;
    }
    base += g;
  }
}

// Scores of every block a group may select from, one thread per block: the group's roped query in threadgroup memory,
// each thread ropes its block's key as the reference does (bf16 arithmetic) and sums the 16 heads' ReLUs in order.
// Threadgroup (group, y) takes the blocks y * 256 + tid, stepping by the grid's height.
kernel void m17_index_score(constant M17IndexArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint2 ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float q[16 * 64];
  threadgroup float w[16], fk[32], msk;
  const M17CacheArgs c = a.cache;
  int seq, entry;
  m17_index_group(a, int(tg.x), seq, entry);
  if (seq < 0) return;
  const int st = a.step.start[seq], t0 = a.step.cu[seq], end = st + (a.step.cu[seq + 1] - t0);
  const int nb = min(entry / 4, c.cap);
  if (end <= kM17Base || nb <= a.top_k) return;  // the whole threadgroup leaves together
  const long slot = a.step.slots[seq];
  device const float* src =
      entry >= st ? a.proj + long(t0 + entry - st) * a.ld + kM17IdxQ : c.entry + slot * kM17Entry;
  for (int idx = int(tid); idx < 16 * 32; idx += kM17Threads) {
    const int h = idx >> 5, i = idx & 31;
    float f, ms;
    m17_yarn(a.rope, end, i, f, ms);
    const float ang = float(entry) * f;
    const float cs = m17_round_bf16(cos(ang) * ms), sn = m17_round_bf16(sin(ang) * ms);
    const float x1 = m17_round_bf16(src[h * 64 + i]), x2 = m17_round_bf16(src[h * 64 + 32 + i]);
    q[h * 64 + i] = m17_round_bf16(x1 * cs - x2 * sn);
    q[h * 64 + 32 + i] = m17_round_bf16(x2 * cs + x1 * sn);
  }
  if (tid < 16) w[tid] = softplus(m17_round_bf16(src[1024 + int(tid)])) * 0.125f;
  if (tid < 32) {
    float f, ms;
    m17_yarn(a.rope, (end + 3) / 4, int(tid), f, ms);
    fk[tid] = f;
    if (tid == 0) msk = ms;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* out = a.scores + long(tg.x) * c.cap;
  device const ushort* keys = c.index + slot * c.cap * 64;
  for (int b = int(tg.y) * kM17Threads + int(tid); b < nb; b += int(ntg.y) * kM17Threads) {
    float k[64];
    device const uint4* kp = (device const uint4*)(keys + long(b) * 64);
    for (int v = 0; v < 8; ++v) {
      const uint4 u = kp[v];
      for (int j = 0; j < 4; ++j) {
        k[8 * v + 2 * j] = bf_lo(u[j]);
        k[8 * v + 2 * j + 1] = bf_hi(u[j]);
      }
    }
    for (int i = 0; i < 32; ++i) {
      const float ang = float(b) * fk[i];
      const float cs = m17_round_bf16(cos(ang) * msk), sn = m17_round_bf16(sin(ang) * msk);
      const float x1 = k[i], x2 = k[32 + i];
      k[i] = m17_round_bf16(m17_round_bf16(x1 * cs) - m17_round_bf16(x2 * sn));
      k[32 + i] = m17_round_bf16(m17_round_bf16(x2 * cs) + m17_round_bf16(x1 * sn));
    }
    float sc = 0.0f;
    for (int h = 0; h < 16; ++h) {
      float d = 0.0f;
      for (int i = 0; i < 64; ++i) d = fma(q[h * 64 + i], k[i], d);
      const float v = d * w[h];
      sc += v > 0.0f ? v : 0.0f;
    }
    out[b] = sc;
  }
}

// Inclusive prefix sum of v over the threadgroup (kM17PickThreads, whole simdgroups of 32), and its total.
inline int m17_group_scan(int v, threadgroup int* sg_tot, uint tid, thread int& total) {
  const uint lane = tid & 31u, sg = tid >> 5;
  const int x = simd_prefix_inclusive_sum(v);
  if (lane == 31u) sg_tot[sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int y = lane < uint(kM17PickThreads / 32) ? sg_tot[lane] : 0;
    sg_tot[lane] = simd_prefix_inclusive_sum(y);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int before = sg > 0u ? sg_tot[sg - 1] : 0;
  total = sg_tot[kM17PickThreads / 32 - 1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return before + x;
}

// A group's selection, one threadgroup per group: the top_k by a radix select on the scores' bits (non-negative floats
// order as their bits do), the threshold's ties taken from the latest blocks, then the blocks in ascending order,
// written to every token of the group in the step. Only integer counts are shared, so the list never depends on the
// order the threads run in.
kernel void m17_index_pick(constant M17IndexArgs& a [[buffer(0)]], uint g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup int list[kM17MaxTopK];
  threadgroup atomic_uint hist[256];
  threadgroup int sg_tot[32];
  threadgroup uint s_digit, s_above, s_count;
  const M17CacheArgs c = a.cache;
  int seq, entry;
  m17_index_group(a, int(g), seq, entry);
  if (seq < 0) return;
  const int st = a.step.start[seq], t0 = a.step.cu[seq], end = st + (a.step.cu[seq + 1] - t0);
  if (end <= kM17Base) return;
  const int nb = min(entry / 4, c.cap);
  const int top_k = a.top_k;
  if (nb <= top_k) {
    for (int i = int(tid); i < top_k; i += kM17PickThreads) list[i] = i < nb ? i : -1;
  } else {
    device const uint* bits = (device const uint*)(a.scores + long(g) * c.cap);
    uint prefix = 0, mask = 0, ties = 0;
    int need = top_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = int(tid); i < 256; i += kM17PickThreads) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int b = int(tid); b < nb; b += kM17PickThreads) {
        const uint u = bits[b];
        if ((u & mask) == prefix) atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint cum = 0;
        for (int d = 255; d >= 0; --d) {
          const uint n = atomic_load_explicit(&hist[d], memory_order_relaxed);
          if (cum + n >= uint(need)) {
            s_digit = uint(d);
            s_above = cum;
            s_count = n;
            break;
          }
          cum += n;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      need -= int(s_above);
      prefix |= s_digit << uint(shift);
      mask |= 255u << uint(shift);
      ties = s_count;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // `prefix` is the top_k-th score; `need` of its `ties` blocks are taken, the latest ones.
    const int skip = int(ties) - need;
    int taken = 0, ties_seen = 0;
    for (int base = 0; base < nb; base += kM17PickThreads) {
      const int b = base + int(tid);
      const uint u = b < nb ? bits[b] : 0u;
      const bool tie = b < nb && u == prefix;
      int tie_total, sel_total;
      const int tie_incl = m17_group_scan(tie ? 1 : 0, sg_tot, tid, tie_total);
      const bool sel = (b < nb && u > prefix) || (tie && ties_seen + tie_incl > skip);
      const int sel_incl = m17_group_scan(sel ? 1 : 0, sg_tot, tid, sel_total);
      if (sel) list[taken + sel_incl - 1] = b;
      taken += sel_total;
      ties_seen += tie_total;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int p_hi = min(entry + kM17Stride, end);
  for (int p = max(entry, st); p < p_hi; ++p) {
    device int* row = a.selected + long(t0 + p - st) * top_k;
    for (int i = int(tid); i < top_k; i += kM17PickThreads) row[i] = list[i];
  }
}

// ---- routing ---------------------------------------------------------------------------------------

// One simdgroup per token (8 per threadgroup): lane l holds experts l + 32 i (E <= 512). The top `slots` by score
// (sigmoid + bias, ties: lower index) are picked in rounds; with null slots (slots > top_k) a pick is real when its
// score beats the null logit's sigmoid by null_bias, and the weights share the mass of the real picks and the nulls.
kernel void m17_route(constant M17RouteArgs& a [[buffer(0)]], uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int t = int(tg) * 8 + int(sg);
  if (t >= a.T) return;  // the whole simdgroup leaves together
  const int E = a.E;
  device const float* row = a.logits + long(t) * a.ld;
  float score[16], sig[16];
  for (int i = 0; i < 16; ++i) {
    const int e = int(lane) + 32 * i;
    if (e < E) {
      sig[i] = sigmoid(m17_round_bf16(row[e]));
      score[i] = sig[i] + a.bias[e];
    } else {
      sig[i] = 0.0f;
      score[i] = -INFINITY;
    }
  }
  const bool has_null = a.slots > a.top_k;
  const float null_sig = has_null ? sigmoid(m17_round_bf16(row[E])) : 0.0f;
  int pick[16];
  float pick_score[16], pick_sig[16];
  for (int k = 0; k < a.slots; ++k) {
    // this lane's best: the highest score, the lowest index among equals (scanned in ascending index)
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = 0; i < 16; ++i) {
      if (score[i] > best) {
        best = score[i];
        bi = int(lane) + 32 * i;
      }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ob = simd_shuffle_xor(best, o);
      const int oi = simd_shuffle_xor(bi, o);
      if (ob > best || (ob == best && oi < bi)) {
        best = ob;
        bi = oi;
      }
    }
    pick[k] = bi;
    pick_score[k] = best;
    float s = 0.0f;
    for (int i = 0; i < 16; ++i) {
      if (int(lane) + 32 * i == bi) {
        s = sig[i];
        score[i] = -INFINITY;
      }
    }
    pick_sig[k] = simd_sum(s);  // exactly one lane holds the pick
  }
  if (lane == 0) {
    float sum = 0.0f;
    int n_real = 0;
    bool real[16];
    for (int k = 0; k < a.slots; ++k) {
      real[k] = !has_null || (pick_score[k] - null_sig) > a.null_bias;
      if (real[k]) {
        sum += pick_sig[k];
        ++n_real;
      }
    }
    if (has_null) sum += float(a.slots - n_real) * null_sig;
    sum = max(sum, 1e-9f);
    for (int k = 0; k < a.slots; ++k) {
      a.ids[t * a.width + k] = real[k] ? pick[k] : -1;
      a.weights[t * a.width + k] = real[k] ? pick_sig[k] / sum : 0.0f;
    }
    for (int k = a.slots; k < a.width; ++k) {
      a.ids[t * a.width + k] = -1;
      a.weights[t * a.width + k] = 0.0f;
    }
  }
}

// ---- the n-gram gate -------------------------------------------------------------------------------

// h += sigmoid(dot(rmsnorm(h) * qw, rmsnorm(k) * kw) / sqrt(D)) * v, one threadgroup per token; k = kv[0, D), v = [D, 2D).
kernel void m17_engram(constant M17EngramArgs& a [[buffer(0)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[32];
  const int D = a.D;
  const long base = long(t) * D;
  device const float* kr = a.kv + long(t) * a.ld_kv;
  float sh = 0.0f, sk = 0.0f;
  for (int c = int(tid); c < D; c += kM17Threads) {
    const float x = load_val(a.h, base + c, a.h_bf16), y = kr[c];
    sh = fma(x, x, sh);
    sk = fma(y, y, sk);
  }
  sh = group_sum(sh, red, tid, kM17Threads);
  sk = group_sum(sk, red, tid, kM17Threads);
  const float rh = rsqrt(sh / float(D) + a.eps), rk = rsqrt(sk / float(D) + a.eps);
  float dot = 0.0f;
  for (int c = int(tid); c < D; c += kM17Threads) {
    const float x = load_val(a.h, base + c, a.h_bf16);
    dot = fma(x * rh * bf(a.qw[c]), kr[c] * rk * bf(a.kw[c]), dot);
  }
  dot = group_sum(dot, red, tid, kM17Threads);
  const float alpha = sigmoid(dot * rsqrt(float(D)));
  for (int c = int(tid); c < D; c += kM17Threads) {
    const float x = load_val(a.h, base + c, a.h_bf16);
    store_val(a.h, base + c, fma(alpha, kr[D + c], x), a.h_bf16);
  }
}
