// Metis-1.7's kernels on the CPU (kernels.h, "Metis-1.7"): the contracts of engine/cuda/metis17.cu, per token or per
// (sequence, head), each output written by one thread, so a row's values never depend on the other rows of its step.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "cpu/cpu.h"

namespace lx::cpu {
namespace {

constexpr int kS = 4;      // residual streams
constexpr int kP = 64;     // Mamba-3 head dim
constexpr int kN = 128;    // state dims
constexpr int kR = 32;     // rotary angles
constexpr int kHeads = 16;
constexpr int kDh = 256;
constexpr int kWindow = 128;
constexpr int kBase = 4096;
constexpr float kPi = 3.14159265358979323846f;
constexpr int kMaxSlots = 16;
constexpr int kStride = 16;   // tokens of a CSA selection group
constexpr int kIdxQ = 2048;   // the indexer query's columns in a projection row
constexpr int kEntry = 1040;  // its 16 heads of 64 and 16 head-weight logits

inline float bf(const void* p, int64_t i) { return bf16_to_f32(static_cast<const uint16_t*>(p)[i]); }

inline float rms_scale(const float* x, int n, float eps) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
  return 1.0f / std::sqrt(static_cast<float>(s / n) + eps);
}

int64_t grain(int64_t n) { return grain_for(n, 1); }

// YaRN's frequency and magnitude for a rotary series of `len` positions (metis17.cu, yarn).
inline void yarn(const float* rope, int len, int i, float& freq, float& mscale) {
  const float inv = rope[i];
  if (len <= kBase) {
    freq = inv;
    mscale = 1.0f;
    return;
  }
  const float scale = static_cast<float>(len) / static_cast<float>(kBase);
  const float ramp = rope[32 + i];
  freq = (1.0f - ramp) * (inv / scale) + ramp * inv;
  mscale = 0.1f * std::log(scale) + 1.0f;
}

const float* raw_row(const float* proj, int ld, const lx_m17_cache& c, int64_t slot, int t0, int start, int pos) {
  if (pos >= start) return proj + static_cast<int64_t>(t0 + pos - start) * ld + 768;
  return c.raw + (slot * c.ring + pos % c.ring) * c.raw_width;
}

// One pooling series over 4 positions from `first` (zero rows before position 0), columns [col, col + w) score and
// [col + w, col + 2w) value, with the bias rows from bias_row.
float csa_series(const float* proj, int ld, const lx_m17_cache& c, int64_t slot, int t0, int start, int first, int col,
                 int w, const void* bias, int bias_row, int d) {
  float sc[4], kv[4], mx = -std::numeric_limits<float>::infinity();
  for (int r = 0; r < 4; ++r) {
    const int pos = first + r;
    float a = 0.0f, v = 0.0f;
    if (pos >= 0) {
      const float* row = raw_row(proj, ld, c, slot, t0, start, pos);
      a = row[col + d];
      v = row[col + w + d];
    }
    sc[r] = a + bf(bias, static_cast<int64_t>(bias_row + r) * w + d);
    kv[r] = v;
    mx = std::max(mx, sc[r]);
  }
  float l = 0.0f, acc = 0.0f;
  for (int r = 0; r < 4; ++r) {
    const float e = std::exp(sc[r] - mx);
    l += e;
    acc += e * kv[r];
  }
  return acc / l;
}

}  // namespace
}  // namespace lx::cpu

using namespace lx::cpu;

extern "C" {

int lx_m17_mhc_read(float* streams, const float* proj, int ld_proj, const float* base, const float* alpha, int iters,
                    const void* norm_w, float eps, void* h, lx_dtype h_dtype, float* write_out, float scale, int T, int D,
                    void* stream) {
  LX_PROFILE("m17_mhc_read");
  (void)stream;
  if (T <= 0) return kOk;
  if (!streams || !proj || !base || !alpha || !norm_w || !h || !write_out || D <= 0 || !valid_dtype(h_dtype))
    return fail(kInvalid);
  parallel_for(T, grain(T), [&](int64_t t0, int64_t t1) {
    float* src = static_cast<float*>(scratch(sizeof(float) * (static_cast<size_t>(kS) * D + D)));
    float* mixed = src + D;
    for (int64_t t = t0; t < t1; ++t) {
      float* x = streams + t * kS * D;
      const float r = rms_scale(x, kS * D, 1e-6f);
      float raw[24];
      for (int j = 0; j < 24; ++j) {
        const int g = j < 16 ? 0 : j < 20 ? 1 : 2;
        raw[j] = base[j] + alpha[g] * r * proj[t * ld_proj + j];
      }
      // log-domain Sinkhorn of raw[0:16] + 2 I: rows, then columns
      float lm[16];
      for (int i = 0; i < 16; ++i) lm[i] = raw[i] + ((i / 4 == i % 4) ? 2.0f : 0.0f);
      for (int it = 0; it < iters; ++it) {
        for (int o = 0; o < 4; ++o) {
          float mx = lm[o * 4];
          for (int i = 1; i < 4; ++i) mx = std::max(mx, lm[o * 4 + i]);
          float s = 0;
          for (int i = 0; i < 4; ++i) s += std::exp(lm[o * 4 + i] - mx);
          const float lse = mx + std::log(s);
          for (int i = 0; i < 4; ++i) lm[o * 4 + i] -= lse;
        }
        for (int i = 0; i < 4; ++i) {
          float mx = lm[i];
          for (int o = 1; o < 4; ++o) mx = std::max(mx, lm[o * 4 + i]);
          float s = 0;
          for (int o = 0; o < 4; ++o) s += std::exp(lm[o * 4 + i] - mx);
          const float lse = mx + std::log(s);
          for (int o = 0; o < 4; ++o) lm[o * 4 + i] -= lse;
        }
      }
      float M[16];
      for (int i = 0; i < 16; ++i) M[i] = std::exp(lm[i]);
      auto softmax4 = [](const float* v, float* out) {
        const float mx = std::max(std::max(v[0], v[1]), std::max(v[2], v[3]));
        float s = 0;
        for (int i = 0; i < 4; ++i) s += (out[i] = std::exp(v[i] - mx));
        for (int i = 0; i < 4; ++i) out[i] /= s;
      };
      float rd[4], wr[4];
      softmax4(raw + 16, rd);
      softmax4(raw + 20, wr);
      for (int d = 0; d < D; ++d) {
        src[d] = rd[0] * x[d] + rd[1] * x[D + d] + rd[2] * x[2 * D + d] + rd[3] * x[3 * D + d];
        for (int o = 0; o < 4; ++o)
          mixed[o * D + d] = M[o * 4] * x[d] + M[o * 4 + 1] * x[D + d] + M[o * 4 + 2] * x[2 * D + d] +
                             M[o * 4 + 3] * x[3 * D + d];
      }
      const float rs = rms_scale(src, D, eps);
      for (int d = 0; d < D; ++d) store_from_f32(h, h_dtype, t * D + d, src[d] * rs * bf(norm_w, d));
      std::copy(mixed, mixed + kS * D, x);
      for (int s = 0; s < 4; ++s) write_out[t * 4 + s] = scale * wr[s];
    }
  });
  return kOk;
}

int lx_m17_mhc_write(float* streams, const float* write, const float* update, float* save, const float* gate,
                     const float* src, int T, int D, void* stream) {
  LX_PROFILE("m17_mhc_write");
  (void)stream;
  if (T <= 0) return kOk;
  if (!streams || !write || !update || (gate && !src)) return fail(kInvalid);
  parallel_for(T, grain(T), [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; ++t)
      for (int s = 0; s < kS; ++s) {
        float* x = streams + (t * kS + s) * D;
        const float w = write[t * kS + s];
        const float* u = update + t * D;
        for (int d = 0; d < D; ++d) x[d] += w * u[d];
        if (save) std::copy(x, x + D, save + (t * kS + s) * D);
        if (gate) {
          const float* y = src + (t * kS + s) * D;
          for (int d = 0; d < D; ++d) x[d] += gate[d] * y[d];
        }
      }
  });
  return kOk;
}

int lx_m17_final(const float* streams, const float* gate, const float* exit, float* out, int T, int D, void* stream) {
  LX_PROFILE("m17_final");
  (void)stream;
  if (T <= 0) return kOk;
  if (!streams || !out || (gate && !exit)) return fail(kInvalid);
  parallel_for(T, grain(T), [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; ++t) {
      const float* x = streams + t * kS * D;
      for (int d = 0; d < D; ++d) {
        float v = (x[d] + x[D + d] + x[2 * D + d] + x[3 * D + d]) * 0.25f;
        if (gate) v += gate[d] * exit[t * D + d];
        out[t * D + d] = v;
      }
    }
  });
  return kOk;
}

int lx_m17_mamba3(const float* zx, int ld_zx, const float* ctrl, int ld_ctrl, const lx_m17_mamba* prm, float* angle,
                  float* ssm, float* kst, float* vst, const lx_m17_step* step, int n_seq, void* out, lx_dtype out_dtype,
                  int H, float eps, void* stream) {
  LX_PROFILE("m17_mamba3");
  (void)stream;
  if (n_seq <= 0) return kOk;
  if (!zx || !ctrl || !prm || !angle || !ssm || !kst || !vst || !step || !out || H <= 0 ||
      ld_ctrl < 2 * kN + 3 * H + kR || ld_zx < 2 * H * kP || !valid_dtype(out_dtype))
    return fail(kInvalid);
  const int HP = H * kP;
  // One job per (sequence, head): its own state, its own output columns.
  parallel_for(static_cast<int64_t>(n_seq) * H, 1, [&](int64_t j0, int64_t j1) {
    for (int64_t j = j0; j < j1; ++j) {
      const int seq = static_cast<int>(j / H), h = static_cast<int>(j % H);
      const int t0 = step->cu[seq], t1 = step->cu[seq + 1];
      if (t0 == t1) continue;
      const int64_t slot = step->slots[seq];
      const bool fresh = step->has_state[seq] == 0;
      float* S = ssm + (slot * H + h) * kP * kN;
      float* ang = angle + (slot * H + h) * kR;
      float* kp = kst + (slot * H + h) * kN;
      float* vp = vst + (slot * H + h) * kP;
      if (fresh) {
        std::fill(S, S + kP * kN, 0.0f);
        std::fill(ang, ang + kR, 0.0f);
        std::fill(kp, kp + kN, 0.0f);
        std::fill(vp, vp + kP, 0.0f);
      }
      const float dt_bias = prm->dt_bias[h], Dh = prm->D[h];
      float k[kN], q[kN], y[kP];
      for (int t = t0; t < t1; ++t) {
        const float* c = ctrl + static_cast<int64_t>(t) * ld_ctrl;
        const float* B = c;
        const float* C = c + kN;
        const float dt = softplus(c[2 * kN + h] + dt_bias);
        const float ddA = c[2 * kN + H + h];
        const float a = -std::max(std::max(ddA, 0.0f) + 1.0f / (1.0f - std::min(ddA, 0.0f)), 1e-4f);
        const float sg = sigmoid(c[2 * kN + 2 * H + h]);
        const float decay = std::exp(a * dt);
        const float bprev = decay * dt * (1.0f - sg), bcur = dt * sg;
        for (int r = 0; r < kR; ++r) {
          float th = ang[r] + std::tanh(c[2 * kN + 3 * H + r]) * kPi * dt;
          th = th - 2.0f * kPi * std::floor(th / (2.0f * kPi));
          ang[r] = th;
        }
        const float rb = rms_scale(B, kN, eps), rc = rms_scale(C, kN, eps);
        for (int n = 0; n < kN; ++n) {
          k[n] = B[n] * rb * bf(prm->B_norm, n) + prm->B_bias[h * kN + n];
          q[n] = C[n] * rc * bf(prm->C_norm, n) + prm->C_bias[h * kN + n];
        }
        for (int r = 0; r < kR; ++r) {
          const float cs = std::cos(ang[r]), sn = std::sin(ang[r]);
          const float k0 = k[2 * r], k1 = k[2 * r + 1], q0 = q[2 * r], q1 = q[2 * r + 1];
          k[2 * r] = k0 * cs - k1 * sn;
          k[2 * r + 1] = k0 * sn + k1 * cs;
          q[2 * r] = q0 * cs - q1 * sn;
          q[2 * r + 1] = q0 * sn + q1 * cs;
        }
        const float* v = zx + static_cast<int64_t>(t) * ld_zx + HP + h * kP;
        for (int p = 0; p < kP; ++p) {
          float* s = S + p * kN;
          const float vprev = bprev * vp[p], vcur = bcur * v[p];
          float acc = 0;
          for (int n = 0; n < kN; ++n) {
            s[n] = decay * s[n] + vprev * kp[n] + vcur * k[n];
            acc += s[n] * q[n];
          }
          y[p] = acc + Dh * v[p];
        }
        std::copy(k, k + kN, kp);
        std::copy(v, v + kP, vp);
        const float ry = rms_scale(y, kP, eps);
        const float* z = zx + static_cast<int64_t>(t) * ld_zx + h * kP;
        for (int p = 0; p < kP; ++p)
          store_from_f32(out, out_dtype, static_cast<int64_t>(t) * HP + h * kP + p,
                         y[p] * ry * bf(prm->gate_w, h * kP + p) * silu(z[p]));
      }
    }
  });
  return kOk;
}

int lx_m17_attn_prep(const float* proj, int ld, const void* q_norm, const void* kv_norm, float eps, void* q_lat,
                     void* key, int T, void* stream) {
  LX_PROFILE("m17_attn_prep");
  (void)stream;
  if (T <= 0) return kOk;
  if (!proj || ld < 768 || !q_norm || !kv_norm || !q_lat || !key) return fail(kInvalid);
  uint16_t* ql = static_cast<uint16_t*>(q_lat);
  uint16_t* kk = static_cast<uint16_t*>(key);
  parallel_for(T, grain(T), [&](int64_t t0, int64_t t1) {
    for (int64_t t = t0; t < t1; ++t) {
      const float* row = proj + t * ld;
      const float rq = rms_scale(row, 512, eps), rk = rms_scale(row + 512, 256, eps);
      for (int i = 0; i < 512; ++i) ql[t * 512 + i] = f32_to_bf16(row[i] * rq * bf(q_norm, i));
      for (int i = 0; i < 256; ++i) kk[t * kDh + i] = f32_to_bf16(row[512 + i] * rk * bf(kv_norm, i));
    }
  });
  return kOk;
}

int lx_m17_attn_pool(const float* proj, int ld, const lx_m17_cache* cache, const lx_m17_step* step, int n_seq,
                     int max_blocks, float eps, void* stream) {
  LX_PROFILE("m17_attn_pool");
  (void)stream;
  if (n_seq <= 0 || max_blocks <= 0) return kOk;
  if (!proj || !cache || !step || (cache->ratio != 128 && cache->ratio != 4)) return fail(kInvalid);
  const lx_m17_cache& c = *cache;
  parallel_for(static_cast<int64_t>(n_seq) * max_blocks, 1, [&](int64_t j0, int64_t j1) {
    float pooled[kDh];
    for (int64_t j = j0; j < j1; ++j) {
      const int seq = static_cast<int>(j / max_blocks);
      const int t0 = step->cu[seq], n = step->cu[seq + 1] - t0, start = step->start[seq];
      const int b = start / c.ratio + static_cast<int>(j % max_blocks);
      if (n == 0 || (b + 1) * c.ratio > start + n || b >= c.cap) continue;
      const int64_t slot = step->slots[seq];
      for (int d = 0; d < kDh; ++d) {
        if (c.ratio == 128) {
          float m = -std::numeric_limits<float>::infinity(), l = 0.0f, acc = 0.0f;
          for (int r = 0; r < 128; ++r) {
            const float* row = raw_row(proj, ld, c, slot, t0, start, b * 128 + r);
            const float sc = row[d] + bf(c.pos_bias, r * kDh + d);
            const float mn = std::max(m, sc);
            const float f = std::exp(m - mn), e = std::exp(sc - mn);
            l = l * f + e;
            acc = acc * f + e * row[256 + d];
            m = mn;
          }
          pooled[d] = acc / l;
        } else {
          pooled[d] = 0.5f * (csa_series(proj, ld, c, slot, t0, start, 4 * b, 0, kDh, c.pos_bias, 0, d) +
                              csa_series(proj, ld, c, slot, t0, start, 4 * b - 2, 512, kDh, c.pos_bias, 4, d));
        }
      }
      const float r = rms_scale(pooled, kDh, eps);
      uint16_t* blk = static_cast<uint16_t*>(c.blocks) + (slot * c.cap + b) * kDh;
      for (int d = 0; d < kDh; ++d) blk[d] = f32_to_bf16(pooled[d] * r * bf(c.kv_norm, d));
      if (c.index) {
        float p[64];
        for (int d = 0; d < 64; ++d)
          p[d] = 0.5f * (csa_series(proj, ld, c, slot, t0, start, 4 * b, 1024, 64, c.idx_bias, 0, d) +
                         csa_series(proj, ld, c, slot, t0, start, 4 * b - 2, 1024 + 128, 64, c.idx_bias, 4, d));
        const float ri = rms_scale(p, 64, eps);
        uint16_t* ix = static_cast<uint16_t*>(c.index) + (slot * c.cap + b) * 64;
        for (int d = 0; d < 64; ++d) ix[d] = f32_to_bf16(p[d] * ri * bf(c.idx_norm, d));
      }
    }
  });
  return kOk;
}

int lx_m17_attention(const float* qfull, const void* q_head_norm, float eps, const void* key,
                     const lx_m17_cache* cache, const float* sink, const float* rope, int horizon,
                     const int32_t* selected, int top_k, const lx_m17_step* step, float* out, int T, void* stream) {
  LX_PROFILE("m17_attention");
  (void)stream;
  if (T <= 0) return kOk;
  if (!qfull || !q_head_norm || !key || !cache || !sink || !rope || !step || !out) return fail(kInvalid);
  const lx_m17_cache& c = *cache;
  parallel_for(T, 1, [&](int64_t t0_, int64_t t1_) {
    float* keys = static_cast<float*>(scratch(sizeof(float) * (static_cast<size_t>(kWindow) + 4096 + 1) * kDh));
    for (int64_t t = t0_; t < t1_; ++t) {
      const int seq = step->tok_seq[t], p = step->tok_pos[t];
      const int t0 = step->cu[seq], start = step->start[seq];
      const int end = start + (step->cu[seq + 1] - t0);
      const int64_t slot = step->slots[seq];
      const int blk_len = (end + c.ratio - 1) / c.ratio;
      float fw[32], fb[32], msw = 1, msb = 1;
      for (int i = 0; i < 32; ++i) {
        yarn(rope, end, i, fw[i], msw);
        yarn(rope, blk_len, i, fb[i], msb);
      }
      // the keys, roped: the window, then the blocks
      const int w_lo = std::max(0, p - kWindow + 1), n_win = p - w_lo + 1;
      int b_lo = 0, b_hi = std::min(p / c.ratio, c.cap);
      const bool use_sel = selected != nullptr && c.ratio == 4 && end > kBase;
      if (c.ratio == 4 && end <= kBase) b_lo = std::max(0, (p / kWindow + 1) * (kWindow / 4) - horizon);
      const int n_blk = use_sel ? top_k : std::max(0, b_hi - b_lo);
      int n = 0;
      auto put = [&](const uint16_t* src, int pos, const float* f, float ms) {
        float* k = keys + static_cast<int64_t>(n) * kDh;
        for (int d = 0; d < kDh; ++d) k[d] = bf16_to_f32(src[d]);
        for (int i = 0; i < 32; ++i) {
          const float a = static_cast<float>(pos) * f[i];
          const float cs = std::cos(a) * ms, sn = std::sin(a) * ms;
          const float x1 = k[192 + i], x2 = k[224 + i];
          k[192 + i] = x1 * cs - x2 * sn;
          k[224 + i] = x2 * cs + x1 * sn;
        }
        ++n;
      };
      for (int j = 0; j < n_win; ++j) {
        const int wp = w_lo + j;
        const uint16_t* src = wp >= start ? static_cast<const uint16_t*>(key) + static_cast<int64_t>(t0 + wp - start) * kDh
                                          : static_cast<const uint16_t*>(c.window) + (slot * kWindow + wp % kWindow) * kDh;
        put(src, wp, fw, msw);
      }
      for (int j = 0; j < n_blk && n < kWindow + 4096; ++j) {
        const int bi = use_sel ? selected[t * top_k + j] : b_lo + j;
        if (bi < 0 || bi >= b_hi) continue;
        put(static_cast<const uint16_t*>(c.blocks) + (slot * c.cap + bi) * kDh, bi, fb, msb);
      }
      for (int h = 0; h < kHeads; ++h) {
        float q[kDh];
        const float* qr = qfull + (t * kHeads + h) * kDh;
        const float r = rms_scale(qr, kDh, eps);
        for (int d = 0; d < kDh; ++d) q[d] = qr[d] * r * bf(q_head_norm, d);
        for (int i = 0; i < 32; ++i) {
          const float a = static_cast<float>(p) * fw[i];
          const float cs = std::cos(a) * msw, sn = std::sin(a) * msw;
          const float x1 = q[192 + i], x2 = q[224 + i];
          q[192 + i] = x1 * cs - x2 * sn;
          q[224 + i] = x2 * cs + x1 * sn;
        }
        float m = sink[h];
        std::vector<float> sc(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
          float d = 0;
          for (int i = 0; i < kDh; ++i) d += q[i] * keys[static_cast<int64_t>(k) * kDh + i];
          sc[static_cast<size_t>(k)] = d / 16.0f;
          m = std::max(m, sc[static_cast<size_t>(k)]);
        }
        float l = std::exp(sink[h] - m);
        float acc[kDh] = {};
        for (int k = 0; k < n; ++k) {
          const float e = std::exp(sc[static_cast<size_t>(k)] - m);
          l += e;
          for (int i = 0; i < kDh; ++i) acc[i] += e * keys[static_cast<int64_t>(k) * kDh + i];
        }
        float* o = out + (t * kHeads + h) * kDh;
        for (int i = 0; i < kDh; ++i) o[i] = acc[i] / l;
      }
    }
  });
  return kOk;
}

int lx_m17_attn_store(const float* proj, int ld, const void* key, const lx_m17_cache* cache, const lx_m17_step* step,
                      int T, void* stream) {
  LX_PROFILE("m17_attn_store");
  (void)stream;
  if (T <= 0) return kOk;
  if (!proj || !key || !cache || !step) return fail(kInvalid);
  const lx_m17_cache& c = *cache;
  for (int t = 0; t < T; ++t) {
    const int seq = step->tok_seq[t], p = step->tok_pos[t];
    const int end = step->start[seq] + (step->cu[seq + 1] - step->cu[seq]);
    const int64_t slot = step->slots[seq];
    if (p >= end - kWindow)
      std::copy_n(static_cast<const uint16_t*>(key) + static_cast<int64_t>(t) * kDh, kDh,
                  static_cast<uint16_t*>(c.window) + (slot * kWindow + p % kWindow) * kDh);
    if (p >= end - c.ring)
      std::copy_n(proj + static_cast<int64_t>(t) * ld + 768, c.raw_width, c.raw + (slot * c.ring + p % c.ring) * c.raw_width);
    if (c.entry && p == (end - 1) / kStride * kStride)
      std::copy_n(proj + static_cast<int64_t>(t) * ld + kIdxQ, kEntry, c.entry + slot * kEntry);
  }
  return kOk;
}

int lx_m17_index_select(const float* proj, int ld, const lx_m17_cache* cache, const float* rope, int top_k,
                        const lx_m17_step* step, int n_seq, int32_t* selected, float* scores, int T, void* stream) {
  LX_PROFILE("m17_index_select");
  (void)stream;
  if (T <= 0 || n_seq <= 0) return kOk;
  if (!proj || ld < kIdxQ + kEntry || !cache || cache->ratio != 4 || !cache->index || !cache->entry || !rope || !step ||
      !selected || !scores || top_k < 1 || top_k > 2048)
    return fail(kInvalid);
  const lx_m17_cache& c = *cache;
  // The step's selection groups as (sequence, first position), in the order kernels.h gives their score rows.
  std::vector<std::pair<int, int>> groups;
  for (int s = 0; s < n_seq; ++s) {
    const int n = step->cu[s + 1] - step->cu[s], st = step->start[s];
    if (n <= 0) continue;
    for (int g = st / kStride; g <= (st + n - 1) / kStride; ++g) groups.emplace_back(s, g * kStride);
  }
  parallel_for(static_cast<int64_t>(groups.size()), 1, [&](int64_t j0, int64_t j1) {
    std::vector<uint64_t> keys;
    std::vector<int32_t> list(static_cast<size_t>(top_k));
    for (int64_t j = j0; j < j1; ++j) {
      const int seq = groups[static_cast<size_t>(j)].first, entry = groups[static_cast<size_t>(j)].second;
      const int st = step->start[seq], t0 = step->cu[seq], end = st + (step->cu[seq + 1] - t0);
      if (end <= kBase) continue;
      const int nb = std::min(entry / 4, c.cap);
      const int64_t slot = step->slots[seq];
      if (nb <= top_k) {
        for (int i = 0; i < top_k; ++i) list[static_cast<size_t>(i)] = i < nb ? i : -1;
      } else {
        const float* src = entry >= st ? proj + static_cast<int64_t>(t0 + entry - st) * ld + kIdxQ : c.entry + slot * kEntry;
        float q[16 * 64], w[16], fk[32], msk = 1.0f;
        for (int i = 0; i < 32; ++i) {
          float f, ms;
          yarn(rope, end, i, f, ms);
          const float a = static_cast<float>(entry) * f;
          const float cs = round_bf16(std::cos(a) * ms), sn = round_bf16(std::sin(a) * ms);
          for (int h = 0; h < 16; ++h) {
            const float x1 = round_bf16(src[h * 64 + i]), x2 = round_bf16(src[h * 64 + 32 + i]);
            q[h * 64 + i] = round_bf16(x1 * cs - x2 * sn);
            q[h * 64 + 32 + i] = round_bf16(x2 * cs + x1 * sn);
          }
          yarn(rope, (end + 3) / 4, i, fk[i], msk);
        }
        for (int h = 0; h < 16; ++h) {
          const float x = round_bf16(src[1024 + h]);
          w[h] = (x > 20.0f ? x : std::log1p(std::exp(x))) * 0.125f;
        }
        float* out = scores + j * c.cap;
        const uint16_t* kb = static_cast<const uint16_t*>(c.index) + slot * c.cap * 64;
        keys.resize(static_cast<size_t>(nb));
        for (int b = 0; b < nb; ++b) {
          float k[64];
          for (int d = 0; d < 64; ++d) k[d] = bf16_to_f32(kb[static_cast<int64_t>(b) * 64 + d]);
          for (int i = 0; i < 32; ++i) {
            const float a = static_cast<float>(b) * fk[i];
            const float cs = round_bf16(std::cos(a) * msk), sn = round_bf16(std::sin(a) * msk);
            const float x1 = k[i], x2 = k[32 + i];
            k[i] = round_bf16(round_bf16(x1 * cs) - round_bf16(x2 * sn));
            k[32 + i] = round_bf16(round_bf16(x2 * cs) + round_bf16(x1 * sn));
          }
          float s = 0.0f;
          for (int h = 0; h < 16; ++h) {
            float d = 0.0f;
            for (int i = 0; i < 64; ++i) d = std::fma(q[h * 64 + i], k[i], d);
            const float v = d * w[h];
            s += v > 0.0f ? v : 0.0f;
          }
          out[b] = s;
          uint32_t u;
          std::memcpy(&u, &s, 4);
          // the score's bits order as the score does (never negative), and a tie goes to the later block
          keys[static_cast<size_t>(b)] = (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(b);
        }
        std::nth_element(keys.begin(), keys.begin() + (top_k - 1), keys.end(), std::greater<uint64_t>());
        for (int i = 0; i < top_k; ++i) list[static_cast<size_t>(i)] = static_cast<int32_t>(keys[static_cast<size_t>(i)] & 0xffffffffu);
        std::sort(list.begin(), list.end());
      }
      for (int p = std::max(entry, st); p < std::min(entry + kStride, end); ++p)
        std::copy(list.begin(), list.end(), selected + static_cast<int64_t>(t0 + p - st) * top_k);
    }
  });
  return kOk;
}

int lx_m17_route(const float* logits, int ld, const float* bias, int32_t* ids, float* weights, int T, int E, int slots,
                 int top_k, int width, float null_bias, void* stream) {
  LX_PROFILE("m17_route");
  (void)stream;
  if (T <= 0) return kOk;
  if (!logits || !bias || !ids || !weights || E <= 0 || E > 512 || slots < top_k || width < slots ||
      width > kMaxSlots || top_k < 1 || ld < E + (slots > top_k ? 1 : 0))
    return fail(kInvalid);
  parallel_for(T, grain(T), [&](int64_t t0, int64_t t1) {
    float sig[513], score[512];
    for (int64_t t = t0; t < t1; ++t) {
      const float* lg = logits + t * ld;
      for (int e = 0; e < E; ++e) {
        sig[e] = sigmoid(round_bf16(lg[e]));
        score[e] = sig[e] + bias[e];
      }
      int pick[kMaxSlots];
      for (int k = 0; k < slots; ++k) {
        int best = -1;
        for (int e = 0; e < E; ++e) {
          bool taken = false;
          for (int j = 0; j < k; ++j) taken |= pick[j] == e;
          if (!taken && (best < 0 || score[e] > score[best])) best = e;
        }
        pick[k] = best;
      }
      int32_t* id = ids + t * width;
      float* w = weights + t * width;
      for (int k = slots; k < width; ++k) {
        id[k] = -1;
        w[k] = 0.0f;
      }
      if (slots == top_k) {
        float sum = 0;
        for (int k = 0; k < slots; ++k) sum += sig[pick[k]];
        for (int k = 0; k < slots; ++k) {
          id[k] = pick[k];
          w[k] = sig[pick[k]] / sum;
        }
        continue;
      }
      const float null_sig = sigmoid(round_bf16(lg[E]));
      float mass = 0;
      int real = 0;
      bool is_real[kMaxSlots];
      for (int k = 0; k < slots; ++k) {
        is_real[k] = score[pick[k]] - null_sig > null_bias;
        if (is_real[k]) {
          mass += sig[pick[k]];
          ++real;
        }
      }
      mass += static_cast<float>(slots - real) * null_sig;
      for (int k = 0; k < slots; ++k) {
        id[k] = is_real[k] ? pick[k] : -1;
        w[k] = is_real[k] ? sig[pick[k]] / mass : 0.0f;
      }
    }
  });
  return kOk;
}

int lx_m17_engram(void* h, lx_dtype h_dtype, const float* kv, int ld_kv, const void* qw, const void* kw, float eps,
                  int T, int D, void* stream) {
  LX_PROFILE("m17_engram");
  (void)stream;
  if (T <= 0) return kOk;
  if (!h || !kv || !qw || !kw || D <= 0 || !valid_dtype(h_dtype)) return fail(kInvalid);
  parallel_for(T, grain(T), [&](int64_t t0, int64_t t1) {
    float* x = static_cast<float*>(scratch(sizeof(float) * D));
    for (int64_t t = t0; t < t1; ++t) {
      for (int d = 0; d < D; ++d) x[d] = load_as_f32(h, h_dtype, t * D + d);
      const float* k = kv + t * ld_kv;
      const float rq = rms_scale(x, D, eps), rk = rms_scale(k, D, eps);
      double dot = 0;
      for (int d = 0; d < D; ++d) dot += static_cast<double>(x[d] * rq * bf(qw, d)) * (k[d] * rk * bf(kw, d));
      const float a = sigmoid(static_cast<float>(dot) / std::sqrt(static_cast<float>(D)));
      for (int d = 0; d < D; ++d) store_from_f32(h, h_dtype, t * D + d, x[d] + a * k[D + d]);
    }
  });
  return kOk;
}

}  // extern "C"
