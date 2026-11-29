// The plan: from the device, the model and its checkpoint, the weight format, the math each kind of
// product runs in, and how many sequences of what length fit. The weight accounting follows the loader
// (core/checkpoint.cpp: one buffer per projection, in the format its recipe holds it) and the model's own
// allocations (engine/model/metis.cpp: its constructor is the list); the tests check both against the
// checkpoints on disk and the device memory a load takes.
#include "runtime/plan.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>

#include "core/checkpoint.h"
#include "core/safetensors.h"
#include "cuda/kernels.h"  // LX_SPEC_MAX_PENDING
#include "model/metis17.h"
#include "model/traffic.h"
#include "model/vision.h"
#include "lx_build_info.h"  // LX_BUILT_ARCHS, written by CMake
#include "runtime/engine.h"  // kMaxTopLogprobs
#include "runtime/offload_plan.h"

namespace lx::runtime {
namespace {

constexpr size_t kAlign = 256;  // Weights::upload and the model's allocations start on this boundary
constexpr size_t kMiB = 1024ull * 1024ull;

// Sized for the decisions the plan makes (kUsefulSlots and kUsefulContext are in plan.h). Automatic sizing aims
// for kDefaultContext and at most kMaxSlots sequences, and steps are at most kMaxStepTokens tokens.
constexpr int kLimitedContext = 2048;
constexpr int kDefaultContext = 8192;
constexpr int kMaxSlots = 64;
constexpr int kMinStepTokens = 512;
constexpr int kMaxStepTokens = 2048;
// What the plan keeps back beyond its own accounting: cuBLASLt's workspace and the allocator's slack.
constexpr size_t kReserveBytes = 256 * kMiB;
// The fixed margin a card nothing else uses holds back from its free memory, in place of the default share (8%).
// The share exists for other processes that may grow into the card after the plan is made; with none on the card
// there is nothing to grow, and what the engine adds on its own (lazily loaded kernels, CUDA graph capture, the
// cuBLASLt workspace) is what kReserveBytes and this margin cover together. On an 8 GiB card the share is 0.6 GiB, and
// the margin 0.25 GiB.
constexpr size_t kIdleHeadroomBytes = 256 * kMiB;
// Memory in use beyond this process's own CUDA context that still counts as a card nothing else uses: the driver's
// reservation and a display's small share. More than this is another process on the card, and the share holds.
constexpr size_t kOtherUsersBytes = 384 * kMiB;
// Free memory the plan leaves untouched at startup, so another process that grows (or an allocator
// that needs slack) does not turn a working plan into an out-of-memory failure.
constexpr size_t kStartupMarginBytes = 1024 * kMiB;
// The prefix cache's shares: device memory up to a cap, and pinned host memory spilled into.
constexpr size_t kPrefixDeviceCap = 8192 * kMiB;
constexpr size_t kPrefixHostBytes = 4096 * kMiB;
// On unified memory the device is the machine's RAM, which the system and every other program use too, and "pinned
// host memory" is the same RAM again. There the cache takes a quarter of what the plan leaves, no more than this, and
// has no second tier: on a 16 GB Mac the two shares above came to 12 GB of snapshots beside a 4.6 GB plan.
constexpr size_t kPrefixUnifiedCap = 2048 * kMiB;
// Decode-sized products (at most this many rows) run as GEMVs, and the decode experts' workspace is sized
// for them (metis.cpp, kGemvRows).
constexpr int kGemvRows = 8;

size_t aligned(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

// The prefix cache's shares beside a plan that leaves `planned` of `budget`: on a discrete GPU the spare VRAM up to a cap
// and pinned host memory behind it, on unified memory a quarter of what is spare and no second tier. An offloaded plan
// gives every spare byte of VRAM to its expert cache, so its snapshots live in pinned host memory alone, a smaller
// share since its experts already hold much of the host's.
void set_prefix_budget(Plan& p, const DeviceInfo& d, size_t budget, size_t planned, bool offloaded) {
  const size_t spare = budget > planned + kStartupMarginBytes ? budget - planned - kStartupMarginBytes : 0;
  if (d.unified) {
    p.prefix_device_bytes = std::min(spare / 4, offloaded ? kPrefixUnifiedCap / 2 : kPrefixUnifiedCap);
    p.prefix_host_bytes = 0;
  } else if (offloaded) {
    p.prefix_device_bytes = 0;
    p.prefix_host_bytes = kPrefixHostBytes / 2;
  } else {
    p.prefix_device_bytes = std::min(spare, kPrefixDeviceCap);
    p.prefix_host_bytes = kPrefixHostBytes;
  }
}

std::string gb(size_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2f GB", static_cast<double>(bytes) / 1e9);
  return buf;
}
std::string mb(size_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.0f MB", static_cast<double>(bytes) / 1e6);
  return buf;
}
std::string tps(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.0f", v);
  return buf;
}
std::string math_name(lx_math m, const DeviceInfo& d) {
  if (d.cpu) {
    const bool native = d.native_math & (1 << m);
    switch (m) {
      case LX_MATH_BF16: return native ? "BF16 dot products" : "f32 (BF16 widened)";
      case LX_MATH_INT8: return native ? "INT8 dot products" : "INT8 (16-bit multiplies)";
      case LX_MATH_FP8: return "FP8 (exact products, summed in double)";
      case LX_MATH_FP4: return "FP4 (exact products, summed in double)";
    }
    return "?";
  }
  switch (m) {
    case LX_MATH_BF16: return "BF16 tensor cores";
    case LX_MATH_INT8: return "INT8 tensor cores";
    case LX_MATH_FP8: return "FP8 tensor cores";
    case LX_MATH_FP4: return "FP4 tensor cores";
  }
  return "?";
}
// The device as the notes name it.
const char* this_device(const DeviceInfo& d) { return d.cpu ? "this machine" : "this GPU"; }

// Bits per stored value: what "narrower" and "wider" mean between formats.
int width_of(lx_wtype w) {
  switch (w) {
    case LX_W_NVFP4: return 4;
    case LX_W_INT8:
    case LX_W_FP8: return 8;
    default: return 16;
  }
}

// A convenience for the accounting: one bf16 or f32 tensor, aligned as the upload aligns it.
size_t bf16_bytes(int64_t n) { return aligned(static_cast<size_t>(n) * 2); }
size_t f32_bytes(int64_t n) { return aligned(static_cast<size_t>(n) * 4); }

// Attention layers of the config, and the Mamba layers that remain.
int attention_layers(const MetisConfig& c) { return static_cast<int>(c.attention_layer_indices.size()); }
int mamba_layers(const MetisConfig& c) { return c.num_hidden_layers - attention_layers(c); }

// The kinds of projection ModelFormats names: the head and the dense projections, latent_up, the routed experts.
enum class Kind { Dense, LatentUp, Experts };

// Every projection the loader holds, by the name it holds it under (checkpoint.cpp), with its shape: E experts of
// [N, K] (E = 1 for a matrix). The tied head ("embedding") is not among them; its own copy is counted apart.
template <typename Fn>
void each_projection(const MetisConfig& c, Fn&& fn) {
  const int64_t D = c.hidden_size, Mm = c.memory_dim, R = c.route_feature_dim, E = c.n_routed_experts;
  const int64_t Lat = c.latent_dim, Iexp = c.expert_intermediate_size, Ish = c.shared_expert_intermediate_size;
  const int64_t I = c.mamba_intermediate(), H = c.mamba_heads(), G = c.mamba_n_groups, N = c.mamba_d_state;
  const int64_t proj = 2 * I + 2 * G * N + H;
  const int64_t AH = c.num_attention_heads, Dh = c.head_dim, KVH = c.num_key_value_heads;
  const int64_t qkv_width = (AH + 2 * KVH) * Dh, rank = c.attention_pass_lora_rank;
  for (int layer = 0; layer < c.num_hidden_layers; ++layer) {
    const std::string p = "layers." + std::to_string(layer) + ".";
    if (c.is_attention(layer)) {
      fn(p + "mixer.qkv", Kind::Dense, 1, qkv_width, D);
      fn(p + "mixer.out", Kind::Dense, 1, D, AH * Dh);
      fn(p + "mixer.pass_lora_down", Kind::Dense, 1, rank, D);
      fn(p + "mixer.pass_lora_up", Kind::Dense, 1, qkv_width, rank);
    } else {
      fn(p + "mixer.impl.mixer.in_proj", Kind::Dense, 1, proj, D);
      fn(p + "mixer.impl.mixer.out_proj", Kind::Dense, 1, D, I);
    }
    fn(p + "moe.latent_down", Kind::Dense, 1, Lat, D);
    fn(p + "moe.latent_up", Kind::LatentUp, 1, D, Lat);
    fn(p + "moe.shared_expert.gate_up", Kind::Dense, 1, 2 * Ish, Lat);
    fn(p + "moe.shared_expert.down", Kind::Dense, 1, Lat, Ish);
    fn(p + "moe.local_experts.gate_up", Kind::Experts, E, 2 * Iexp, Lat);
    fn(p + "moe.local_experts.down", Kind::Experts, E, Lat, Iexp);
  }
  const std::string dm = "depth_memory.";
  fn(dm + "query", Kind::Dense, 1, Mm, D);
  fn(dm + "state_write", Kind::Dense, 1, Mm, D);
  fn(dm + "output", Kind::Dense, 1, D, Mm);
  fn(dm + "route_projection", Kind::Dense, 1, R, 3 * D + R);
  fn(dm + "key", Kind::Dense, 1, Mm, Mm);
  fn(dm + "value", Kind::Dense, 1, Mm, Mm);
  fn(dm + "metadata_write", Kind::Dense, 1, Mm, R + 4);
}

// Whether the BF16X encoding of rows of K values is smaller than the bf16 rows (metis.cpp, bf16x_smaller).
bool bf16x_smaller(int64_t K) {
  const int64_t row = lx_bf16x_row_bytes(static_cast<int>(K));
  return row > 0 && row < 2 * K;
}

// Per projection, what the loader holds and what decode reads: the BF16X copy where the model makes one
// (metis.cpp: make_linear for a matrix held in BF16 whose encoding is smaller; expert_stack for the stacks held in
// BF16), the held weight otherwise. A quantized target's BF16 tensors (the ones its recipe keeps wide) get their
// copies too, so the kinds are not consulted: only the format each projection is held in.
struct Held {
  size_t held = 0, copy = 0;
  size_t decode() const { return copy ? copy : held; }
};
Held held_bytes(lx_wtype target, bool bf16x_decode, const std::string& key, Kind kind, int64_t E, int64_t N,
                int64_t K) {
  const lx_wtype format = projection_format(target, key);
  Held h;
  h.held = projection_bytes(format, E * N, K, E > 1 ? E : 0);
  if (bf16x_decode && format == LX_W_BF16 && (kind == Kind::Experts || bf16x_smaller(K)))
    h.copy = projection_bytes(LX_W_BF16X, E * N, K);
  return h;
}

// A BF16X decode copy, by the unit it belongs to (metis.h, bf16x_copy_made): a projection, a layer's routed experts
// (both stacks, which the decode kernel reads together), or the LM head. `bytes` is what the copies hold, `saved` the
// bytes decode stops reading per step: a projection once per pass, the head once, and a routed expert's stacks the
// share of them the planned sequences touch each pass, 1 - (1 - top_k/E)^N (the expected experts touched, over E).
// Every-step units (everything but the routed experts) are read whole each step, so they come first; the routed experts
// follow. Within a tier, the saving per byte held decides (a projection is read once per pass, the head once a step, so
// a projection saves twice what the head does per byte: the head goes after them when the room is short).
struct CopyUnit {
  std::string unit;
  size_t bytes = 0;
  double saved = 0;
  bool every_step = true;
  double density() const { return bytes ? saved / static_cast<double>(bytes) : 0.0; }
};

std::string copy_unit(const std::string& key, Kind kind) {
  return kind == Kind::Experts ? key.substr(0, key.rfind('.')) : key;
}

// Every copy the target makes, in the order the room goes to them (see CopyUnit), for `sequences` in the plan.
std::vector<CopyUnit> copy_units(const MetisConfig& c, lx_wtype target, int sequences) {
  std::map<std::string, CopyUnit> by;
  const double passes = c.num_passes, k = c.num_experts_per_tok, E = c.n_routed_experts;
  const double touched = 1.0 - std::pow(1.0 - k / E, std::max(1, sequences));  // the share of the experts a step touches
  each_projection(c, [&](const std::string& key, Kind kind, int64_t e, int64_t n, int64_t kk) {
    if (projection_format(target, key) != LX_W_BF16 || (kind != Kind::Experts && !bf16x_smaller(kk))) return;
    const double held = static_cast<double>(projection_bytes(LX_W_BF16, e * n, kk, e > 1 ? e : 0));
    const double copy = static_cast<double>(projection_bytes(LX_W_BF16X, e * n, kk));
    const std::string unit = copy_unit(key, kind);
    CopyUnit& u = by[unit];
    u.unit = unit;
    u.bytes += static_cast<size_t>(copy);
    u.saved += (held - copy) * passes * (kind == Kind::Experts ? touched : 1.0);
    u.every_step = kind != Kind::Experts;
  });
  if (projection_format(target, "embedding") == LX_W_BF16 && bf16x_smaller(c.hidden_size)) {
    const double held = static_cast<double>(projection_bytes(LX_W_BF16, c.vocab_size, c.hidden_size));
    const double copy = static_cast<double>(projection_bytes(LX_W_BF16X, c.vocab_size, c.hidden_size));
    by["lm_head"] = CopyUnit{"lm_head", static_cast<size_t>(copy), held - copy, true};
  }
  std::vector<CopyUnit> units;
  for (const auto& kv : by)
    if (kv.second.bytes > 0) units.push_back(kv.second);
  std::sort(units.begin(), units.end(), [](const CopyUnit& a, const CopyUnit& b) {
    if (a.every_step != b.every_step) return a.every_step;
    if (a.density() != b.density()) return a.density() > b.density();
    return a.unit < b.unit;
  });
  return units;
}

// What a copy unit is, for the notes.
std::string copy_label(const std::string& u) {
  if (u == "lm_head") return "the LM head";
  if (u.find("local_experts") != std::string::npos) return "routed experts";
  if (u.find("shared_expert") != std::string::npos) return "shared experts";
  if (u.find("latent_") != std::string::npos) return "latent projections";
  if (u.compare(0, 13, "depth_memory.") == 0) return "depth memory";
  if (u.find("mixer.impl.") != std::string::npos) return "Mamba projections";
  return "attention projections";
}

// The loader's plain tensors (every bf16 or f32 tensor that is not a projection), the bf16 gather table among
// them, and the hyper-connections' per-pass parameters the model computes from them.
struct Plain {
  size_t plain = 0, gather = 0, derived = 0;
};
Plain plain_bytes(const MetisConfig& c) {
  const int64_t V = c.vocab_size, D = c.hidden_size, S = c.n_streams, Mm = c.memory_dim, R = c.route_feature_dim;
  const int64_t E = c.n_routed_experts, Lat = c.latent_dim, P = c.num_passes, MP = c.max_passes;
  const int64_t I = c.mamba_intermediate(), H = c.mamba_heads(), G = c.mamba_n_groups, N = c.mamba_d_state;
  const int64_t W = c.mamba_d_conv, conv_dim = I + 2 * G * N, A = attention_layers(c);
  const int64_t E_mhc = c.mhc_pass_embedding_dim, SS2 = S * S + 2 * S;
  Plain out;
  size_t& b = out.plain;
  out.gather = bf16_bytes(V * D);  // the gather table: bf16 in every format (dequantized from a quantized file)
  b += out.gather;
  b += bf16_bytes(S * D) + bf16_bytes(D);  // stream embeddings, final norm
  b += bf16_bytes(MP * E_mhc);             // pass embeddings
  // depth memory: pass and anchor embeddings, the stream gate and its bias, the projections' biases
  b += bf16_bytes(MP * Mm) + bf16_bytes((A + 1) * Mm) + bf16_bytes(S * D) + bf16_bytes(S);
  b += 5 * bf16_bytes(Mm) + bf16_bytes(D) + bf16_bytes(R);  // key, value, metadata_write, query, state_write; output; route
  // the depth head: f32 hidden layer, its bias, the output row and its bias
  b += f32_bytes(R * (3 * D + R)) + f32_bytes(R) + f32_bytes(R) + f32_bytes(1);
  for (int layer = 0; layer < c.num_hidden_layers; ++layer) {
    b += 2 * bf16_bytes(D);  // mixer and moe connection norms
    // the two hyper-connections' controllers (counted as bf16), and the per-pass f32 mix, read and write the
    // model computes at load
    b += 2 * (bf16_bytes(SS2 * E_mhc) + bf16_bytes(SS2) + bf16_bytes(S * S) + 2 * bf16_bytes(S));
    out.derived += 2 * f32_bytes(P * SS2);
    // MoE expert embeddings, router and selection bias
    b += bf16_bytes(E * R) + f32_bytes(E * (Lat + R)) + f32_bytes(E) + f32_bytes(E);
    if (c.is_attention(layer)) {
      b += bf16_bytes(MP);  // pass gates
    } else {
      b += bf16_bytes(conv_dim * W) + bf16_bytes(conv_dim) + bf16_bytes(I);  // conv, conv bias, gated norm
      b += 3 * f32_bytes(H);                                                  // A_log, D, dt_bias
    }
  }
  return out;
}

}  // namespace

bool kernels_built_for(int cc) {
  static constexpr int kBuilt[] = {LX_BUILT_ARCHS};
  return std::find(std::begin(kBuilt), std::end(kBuilt), cc) != std::end(kBuilt);
}

std::vector<int> built_archs() {
  static constexpr int kBuilt[] = {LX_BUILT_ARCHS};
  return {std::begin(kBuilt), std::end(kBuilt)};
}

std::string format_name(lx_wtype w) {
  switch (w) {
    case LX_W_BF16: return "BF16";
    case LX_W_INT8: return "INT8";
    case LX_W_FP8: return "FP8";
    case LX_W_NVFP4: return "NVFP4";
    case LX_W_BF16X: return "BF16X";
  }
  return "?";
}

std::string weights_flag(lx_wtype w) {
  std::string name = format_name(w);
  for (char& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return name;
}

int weights_from_flag(const std::string& name) {
  for (const lx_wtype w : {LX_W_BF16, LX_W_INT8, LX_W_FP8, LX_W_NVFP4, LX_W_BF16X})
    if (name == weights_flag(w)) return static_cast<int>(w);
  throw std::runtime_error("--weights takes bf16, int8, fp8, nvfp4 or bf16x, not " + name);
}

bool bf16x_available() { return lx_bf16x_row_bytes(1024) > 0; }

// A GPU decodes faster from the BF16X copies: it reads about 1.3x fewer bytes, and the expansion hides behind the loads.
// A CPU does not. Praxis BF16 on an AVX2 desktop (i5-14500, 6 threads, 2026-10-29) decoded a 200-word answer at 17 to
// 18 tok/s with the copies and 19 to 20 without: expanding the encoding costs the cores more than the bytes it saves.
bool bf16x_copies_pay(const DeviceInfo& d) { return !d.cpu; }

WeightRecipe recipe_for(lx_wtype target) {
  WeightRecipe r;
  switch (target) {
    case LX_W_BF16:
      break;  // everything bf16
    case LX_W_INT8:
      r.dense = r.experts = r.latent_up = LX_W_INT8;
      break;
    case LX_W_FP8:
      // the published FP8 folders: experts, attention qkv and out, Mamba in_proj FP8; latent_up stays BF16
      r.dense = r.experts = LX_W_FP8;
      break;
    case LX_W_NVFP4:
      r.dense = LX_W_FP8;  // the GPTQ folder: dense projections and the head FP8, the experts the 4-bit part
      r.experts = LX_W_NVFP4;
      break;
    case LX_W_BF16X:
      r.dense = r.experts = r.latent_up = LX_W_BF16X;
      break;
  }
  return r;
}

// The sm_120 family: the block-scaled FP4 and mixed e2m1 x e4m3 instructions the GEMM kernels use (gemm_w.cuh,
// kind_for) exist there and nowhere else in this build.
static bool sm120_family(const DeviceInfo& d) { return d.cc() >= 120 && d.cc() < 130; }

// The default maths are BF16 for every format, on every device. KL against the FP32 reference on Praxis (tools/compare.py,
// top-20, full prefill, chat_think / chat_direct_tools / prose): INT8 maths 0.0116 / 0.0308 / 0.0072 against 0.0034 /
// 0.0156 / 0.0031 in BF16; FP8 maths 0.0075 / 0.0385 / 0.0080 against 0.0047 / 0.0319 / 0.0048; NVFP4 with FP8 dense
// and FP4 experts 0.0441 / 0.1367 / 0.0199 against 0.0245 / 0.0874 / 0.0107. BF16 maths give up 1 to 7 percent of
// decode at 32 streams and 10 to 19 percent of prefill, and every format still beats BF16 on both.
lx_math native_math(lx_wtype format, const DeviceInfo& d, bool fast) {
  if (!fast) return LX_MATH_BF16;
  switch (format) {
    case LX_W_INT8: return d.int8_mma ? LX_MATH_INT8 : LX_MATH_BF16;
    case LX_W_FP8: return d.fp8_mma ? LX_MATH_FP8 : LX_MATH_BF16;
    case LX_W_NVFP4: return sm120_family(d) ? LX_MATH_FP4 : LX_MATH_BF16;
    default: return LX_MATH_BF16;
  }
}

lx::ModelFormats model_formats(lx_wtype target, const DeviceInfo& d, bool bf16x_decode, bool fast) {
  const WeightRecipe r = recipe_for(target);
  lx::ModelFormats f;
  f.dense = r.dense;
  f.experts = r.experts;
  f.latent_up = r.latent_up;
  f.prefill_math = native_math(r.dense, d, fast);
  f.expert_math = native_math(r.experts, d, fast);
  f.bf16x_decode = bf16x_decode && target != LX_W_BF16X;
  return f;
}

lx::ModelFormats Plan::formats() const {
  lx::ModelFormats f;
  f.dense = recipe.dense;
  f.experts = recipe.experts;
  f.latent_up = recipe.latent_up;
  f.prefill_math = prefill_math;
  f.expert_math = expert_math;
  f.bf16x_decode = bf16x_decode;
  f.bf16x_dropped = bf16x_dropped;
  return f;
}

bool can_load(lx_wtype target, lx_wtype stored, const MetisConfig& config, std::string* how) {
  std::string why;
  bool ok = true;
  const std::string file = "the " + format_name(stored) + " file";
  if (target == stored) {
    why = "as stored";
  } else if (target == LX_W_NVFP4) {
    // NVFP4 comes from its own checkpoint, never from conversion: the note names the command that loads it.
    const std::string repo = nvfp4_checkpoint(config);
    const std::string who = config.family.empty() ? std::string("this model") : config.family;
    why = repo.empty() ? "but no NVFP4 checkpoint of " + who + " is published yet"
                       : "from its own checkpoint: dromos run " + repo;
    ok = false;
  } else if (target == LX_W_BF16X) {
    if (stored != LX_W_BF16) {
      why = "BF16X encodes BF16 weights, and this is " + file;
      ok = false;
    } else if (!bf16x_available()) {
      why = "the loaded backend has no BF16X kernels";
      ok = false;
    } else {
      why = "lossless encoding of " + file;
    }
  } else if (width_of(target) > width_of(stored)) {
    why = "wider than " + file + ": the same values in more bytes";
    ok = false;
  } else {
    why = "round-to-nearest from " + file;
  }
  if (how) *how = why;
  return ok;
}

size_t projection_bytes(lx_wtype format, int64_t rows, int64_t cols, int64_t stack_experts) {
  const size_t r = static_cast<size_t>(rows), k = static_cast<size_t>(cols);
  switch (format) {
    case LX_W_BF16:
      return aligned(r * k * 2);
    case LX_W_INT8:
    case LX_W_FP8:
      return aligned(r * k) + aligned(r * 4);
    case LX_W_NVFP4:
      // two e2m1 per byte, one e4m3 block scale per 16 values, and a stack's per-expert f32 globals
      return aligned(r * k / 2) + aligned(r * k / 16) +
             (stack_experts > 0 ? aligned(static_cast<size_t>(stack_experts) * 4) : 0);
    case LX_W_BF16X: {
      const int64_t row = lx_bf16x_row_bytes(static_cast<int>(cols));
      return row > 0 ? aligned(r * static_cast<size_t>(row)) : 0;
    }
  }
  return 0;
}

WeightBytes weight_bytes(const MetisConfig& c, lx_wtype target, bool bf16x_decode, const std::set<std::string>* dropped) {
  const bool copies = bf16x_decode && target != LX_W_BF16X;  // the lossless target is the encoding: no second copy
  // A copy is made unless the plan left its unit out (copy_units).
  const auto made = [&](const std::string& unit) { return copies && !(dropped && dropped->count(unit)); };
  WeightBytes wb;
  const Plain plain = plain_bytes(c);
  wb.plain = plain.plain;
  wb.derived = plain.derived;
  each_projection(c, [&](const std::string& key, Kind kind, int64_t E, int64_t N, int64_t K) {
    const Held h = held_bytes(target, made(copy_unit(key, kind)), key, kind, E, N, K);
    (kind == Kind::Experts ? wb.experts : wb.projections) += h.held;
    wb.bf16x += h.copy;
  });
  // The tied head: a BF16 head reads the gather table (and has a BF16X copy of it with the decode copies); any
  // other format is its own copy of the table.
  const Held head = held_bytes(target, made("lm_head"), "embedding", Kind::Dense, 1, c.vocab_size, c.hidden_size);
  if (projection_format(target, "embedding") != LX_W_BF16) wb.head = head.held;
  wb.bf16x += head.copy;
  return wb;
}

double decode_bytes_per_token(const MetisConfig& c, lx_wtype target, bool bf16x_decode, int context,
                             const std::set<std::string>* dropped) {
  return config_decode_traffic(c, target, bf16x_decode, context, dropped).bytes_per_token();
}

// The share of the measured bandwidth one stream's decode reaches on each path: the tokens per second the kernels
// measure times the bytes a token reads, over the bandwidth. The decode estimates scale the bandwidth by these, so a note
// never promises more than the kernels deliver.
//   GPU: Praxis on an RTX 5070 Ti, bench at one stream, 2026-10-30 (the median of three runs, cut to three places),
//   against the card's peak.
//   CPU: Praxis on an i5-14500 (AVX2 with VNNI), 2026-10-29, against the backend's own read probe. Bare metal on 14
//   threads read 0.876 (BF16), 0.818 (INT8), 0.778 (FP8) and 0.666 (NVFP4); a 6-vCPU VM on the same chip reached 0.868 of
//   bare metal on BF16 (0.76), so each is scaled by that and rounded down, the smaller machine's figure. BF16X is the VM's
//   own: 17.5 tok/s from 2028 MB a token at 64.5 GB/s.
double decode_efficiency(const DeviceInfo& d, lx_wtype target, bool bf16x_decode) {
  if (d.cpu) {
    constexpr double kBF16 = 0.76, kBF16X = 0.55, kINT8 = 0.71, kFP8 = 0.67, kNVFP4 = 0.57;
    switch (target) {
      case LX_W_BF16: return bf16x_decode ? kBF16X : kBF16;
      case LX_W_BF16X: return kBF16X;
      case LX_W_INT8: return kINT8;
      case LX_W_FP8: return kFP8;
      case LX_W_NVFP4: return kNVFP4;
      default: return kBF16;
    }
  }
  constexpr double kBF16 = 0.795, kBF16X = 0.720, kINT8 = 0.650, kFP8 = 0.680, kNVFP4 = 0.648;
  switch (target) {
    case LX_W_BF16: return bf16x_decode ? kBF16X : kBF16;
    case LX_W_BF16X: return kBF16X;
    case LX_W_INT8: return kINT8;
    case LX_W_FP8: return kFP8;
    case LX_W_NVFP4: return kNVFP4;
    default: return kBF16;
  }
}

double decode_ceiling_tps(const DeviceInfo& d, const MetisConfig& c, lx_wtype target, bool bf16x_decode, int context,
                          const std::set<std::string>* dropped) {
  const double bytes = decode_bytes_per_token(c, target, bf16x_decode, context, dropped);
  return d.bandwidth_gbs > 0 && bytes > 0 ? d.bandwidth_gbs * 1e9 * decode_efficiency(d, target, bf16x_decode) / bytes : 0.0;
}

size_t state_bytes_per_slot(const MetisConfig& c) {
  const int64_t I = c.mamba_intermediate(), H = c.mamba_heads(), Pd = c.mamba_head_dim, N = c.mamba_d_state;
  const int64_t G = c.mamba_n_groups, W = c.mamba_d_conv, conv_dim = I + 2 * G * N;
  const size_t per_layer = f32_bytes((W - 1) * conv_dim) + f32_bytes(H * Pd * N);  // conv then SSM state
  return static_cast<size_t>(c.num_passes) * static_cast<size_t>(mamba_layers(c)) * per_layer;
}

// The speculative history (kernels.h, Speculative decoding): per Mamba layer and pass, the conv inputs of up to
// LX_SPEC_MAX_PENDING positions and each head's SSM inputs for them. One history serves the one stream that verifies at
// a time (MetisModel::claim_history), so it is a fixed cost, not a per-slot one.
size_t spec_history_bytes(const MetisConfig& c) {
  const int64_t I = c.mamba_intermediate(), H = c.mamba_heads(), Pd = c.mamba_head_dim, N = c.mamba_d_state;
  const int64_t G = c.mamba_n_groups, conv_dim = I + 2 * G * N;
  const int64_t row = (Pd + 3) / 4 * 4 + (N + 3) / 4 * 4 + 4;  // lx_spec_ssm_hist_floats: H * LX_SPEC_MAX_PENDING rows
  const size_t per_layer = f32_bytes(LX_SPEC_MAX_PENDING * conv_dim) + f32_bytes(H * LX_SPEC_MAX_PENDING * row);
  return static_cast<size_t>(c.num_passes) * static_cast<size_t>(mamba_layers(c)) * per_layer;
}

size_t kv_bytes_per_position(const MetisConfig& c) {
  // K and V, bf16, per attention layer and pass
  const size_t per_layer = 2 * static_cast<size_t>(c.num_key_value_heads) * c.head_dim * 2;
  return static_cast<size_t>(c.num_passes) * static_cast<size_t>(attention_layers(c)) * per_layer;
}

size_t scratch_bytes(const MetisConfig& c, int tokens, int slots, const lx::ModelFormats& formats) {
  const size_t T = static_cast<size_t>(tokens), TS = T * c.n_streams, S = static_cast<size_t>(slots);
  const size_t D = c.hidden_size, Mm = c.memory_dim, R = c.route_feature_dim, E = c.n_routed_experts;
  const size_t Lat = c.latent_dim, Iexp = c.expert_intermediate_size, Ish = c.shared_expert_intermediate_size;
  const size_t K = c.num_experts_per_tok;
  const size_t I = static_cast<size_t>(c.mamba_intermediate()), H = static_cast<size_t>(c.mamba_heads());
  const size_t G = c.mamba_n_groups, N = c.mamba_d_state;
  const size_t conv_dim = I + 2 * G * N, proj = 2 * I + 2 * G * N + H;
  const size_t qkv_width = static_cast<size_t>(c.num_attention_heads + 2 * c.num_key_value_heads) * c.head_dim;
  const size_t rank = c.attention_pass_lora_rank, att = static_cast<size_t>(c.num_attention_heads) * c.head_dim;
  const size_t Emax = static_cast<size_t>(attention_layers(c) + 1) * c.num_passes;
  const size_t cast = std::max({3 * D + R, I, proj, D});

  size_t b = 0;
  auto add = [&](size_t bytes) { b += aligned(bytes); };
  // Weights held as BF16X (the lossless target) have no GEMM: a prefill product expands its weight into a bf16
  // scratch first, sized for the largest one, or an expert layer's two stacks together (metis.cpp, unpack).
  if (formats.dense == LX_W_BF16X || formats.experts == LX_W_BF16X || formats.latent_up == LX_W_BF16X) {
    size_t unpack = 0, gu = 0, dn = 0;
    each_projection(c, [&](const std::string& key, Kind kind, int64_t e, int64_t n, int64_t k) {
      if (projection_format(LX_W_BF16X, key) != LX_W_BF16X) return;
      const size_t bytes = static_cast<size_t>(e * n * k) * 2;
      if (kind != Kind::Experts) unpack = std::max(unpack, bytes);
      else if (key.find("gate_up") != std::string::npos) gu = aligned(bytes);
      else dn = bytes;
    });
    if (projection_format(LX_W_BF16X, "embedding") == LX_W_BF16X)
      unpack = std::max(unpack, static_cast<size_t>(c.vocab_size) * c.hidden_size * 2);
    add(std::max(unpack, gu + dn));
  }
  // f32 and bf16 buffers, in the order metis.cpp allocates them
  add(TS * D * 4); add(TS * D * 4); add(TS * D * 2);                  // streams, mixed, streams_bf
  add(TS * Mm * 4); add(TS * Mm * 2);                                 // q, retrieved_bf
  add(TS * D * 4);                                                    // projected
  add(T * D * 4); add(T * D * 4); add(T * D * 4); add(T * D * 4);     // mem_summary, state, previous, difference
  add(T * R * 4); add(T * R * 4); add(T * (3 * D + R) * 2);           // history, features, feat_in_bf
  add(T * (3 * D + R) * 4); add(T * R * 4); add(T * 4); add(T * 4);  // cont_in, cont_hidden, cont_logit, continuation
  add(T * D * 2); add(T * D * 4);                                     // h_bf, update
  add(T * proj * 4); add(T * conv_dim * 4); add(T * I * 4);          // zxbcdt, xbc, ssm_y
  add(T * I * 2);                                                     // normed_bf
  add(T * qkv_width * 4); add(T * rank * 2); add(T * att * 2);       // qkv_buf, lora_bf, att_bf
  add(T * Lat * 4); add(T * Lat * 2);                                 // latent, latent_bf
  add(T * (Lat + R) * 4); add(T * E * 4);                             // router_in, router_logits
  add(T * K * 4); add(T * K * 4); add(T * 4); add(T * 4);            // route_ids, route_w, entropy, confidence
  add(T * Lat * 4); add(T * 2 * Ish * 4); add(T * Ish * 2); add(T * Lat * 2);  // routed, shared_gu, shared_bf, routed_bf
  add(T * R * 4);                                                     // summary
  add(T * Emax * Mm * 4); add(T * Emax * Mm * 4);                     // bank_k, bank_v
  add(T * Mm * 4); add(T * Mm * 2); add(T * (R + 4) * 2); add(T * D * 2);  // entry, entry_bf, meta_bf, out_bf
  add(S * D * 4);                                                     // last_rows
  add(TS * cast * 2);                                                 // cast_bf
  // The decode experts' workspace, for every format (the BF16X kernels' and the others' share it).
  const int iexp = static_cast<int>(Iexp), top_k = static_cast<int>(K);
  add(static_cast<size_t>(std::max(lx_moe_decode_workspace_bytes(kGemvRows, iexp, top_k),
                                   lx_moe_bf16x_workspace_bytes(kGemvRows, iexp, top_k))));
  // The prefill products' workspaces, for every math a product can run in: the plan's, the one FP4 falls back to
  // (FP8, for FP8 weights under FP4 math), and BF16. Most products have T rows; the depth memory's query and
  // output have one row per stream. The grouped expert kernel's is laid out for the ordered sum.
  {
    const int kmax = static_cast<int>(std::max({3 * D + R, I, proj, D, Lat, Ish, att, Mm}));
    const int rows = static_cast<int>(T), stream_rows = static_cast<int>(TS);
    std::vector<lx_math> dense_maths = {LX_MATH_BF16, formats.prefill_math};
    std::vector<lx_math> expert_maths = {LX_MATH_BF16, formats.expert_math};
    if (formats.prefill_math == LX_MATH_FP4) dense_maths.push_back(LX_MATH_FP8);
    if (formats.expert_math == LX_MATH_FP4) expert_maths.push_back(LX_MATH_FP8);
    int64_t ws = 0, grouped = 0;
    for (const lx_math math : dense_maths)
      ws = std::max({ws, lx_gemm_workspace_bytes(rows, kmax, math),
                     lx_gemm_workspace_bytes(stream_rows, static_cast<int>(std::max(D, Mm)), math)});
    for (const lx_math math : expert_maths)
      grouped = std::max(grouped, lx_moe_grouped_workspace_bytes(rows, static_cast<int>(Lat), iexp,
                                                                 static_cast<int>(E), top_k, math));
    add(static_cast<size_t>(ws));
    add(static_cast<size_t>(grouped));
  }
  add((T + (S + 1) + 5 * S) * 4);                                     // the step's int32 metadata
  return b;
}

CheckpointInfo inspect_checkpoint(const std::string& model_dir) {
  const SafetensorsSet set = SafetensorsSet::open(model_dir);
  CheckpointInfo info;
  info.bytes = set.total_bytes();
  info.stored = ModelWeights::stored_format(model_dir);  // the loader's own reading of the folder
  info.dir = model_dir;
  char buf[160];
  std::snprintf(buf, sizeof buf, "%s checkpoint, %s on disk", format_name(info.stored).c_str(), gb(info.bytes).c_str());
  info.description = buf;
  return info;
}

namespace {

// The budget a resident plan may fill: the request's share of the free memory, no more than the VRAM budget
// (which counts this process's CUDA context too), less what the plan keeps back.
// A CPU's model lives in RAM the OS manages, which pages other programs out to make room: what is free at startup is
// not the limit there. The budget is the machine's RAM less a reserve for the system (an eighth, at least 1.5 GiB), no
// more than LX_RAM_BUDGET_GB when that is set.
size_t cpu_budget(const DeviceInfo& d, const PlanRequest& req) {
  const size_t total = std::max(d.total_bytes, d.free_bytes);
  const size_t reserve = std::max<size_t>(1536 * kMiB, total / 8);
  size_t budget = total > reserve ? total - reserve : 0;
  if (req.ram_budget > 0) budget = std::min(budget, req.ram_budget);
  return budget;
}

// Whether another process uses the card: the memory in use beyond this process's own context is more than
// kOtherUsersBytes. Read when the plan is made, before the model is loaded.
bool card_shared(const DeviceInfo& d) {
  const size_t used = d.total_bytes > d.free_bytes ? d.total_bytes - d.free_bytes : 0;
  return used > kCudaContextBytes + kOtherUsersBytes;
}

// The free memory a resident plan may fill. The request's fraction holds back its share of the free memory. On a
// card nothing else uses, the default fraction's share is replaced by kIdleHeadroomBytes, whichever is smaller; a
// fraction the user set (or a card another process uses) keeps the share as asked.
size_t plan_free(const DeviceInfo& d, double fraction) {
  size_t hold = d.free_bytes - static_cast<size_t>(static_cast<double>(d.free_bytes) * fraction);
  if (fraction == kDefaultMemoryFraction && !card_shared(d)) hold = std::min(hold, kIdleHeadroomBytes);
  return d.free_bytes - hold;
}

size_t resident_budget(const DeviceInfo& d, const PlanRequest& req) {
  if (d.cpu) return cpu_budget(d, req);
  size_t free_budget = plan_free(d, req.memory_fraction);
  if (req.vram_budget > 0)
    free_budget = std::min(free_budget, req.vram_budget > kCudaContextBytes ? req.vram_budget - kCudaContextBytes : 0);
  return free_budget > kReserveBytes ? free_budget - kReserveBytes : 0;
}

// What each kind holds in a target, for the notes.
std::string recipe_text(lx_wtype target) {
  switch (target) {
    case LX_W_BF16: return "every projection BF16";
    case LX_W_INT8: return "projections INT8; Mamba out_proj, the pass LoRA and three depth-memory projections BF16";
    case LX_W_FP8: return "experts, attention and Mamba in_proj FP8, the rest BF16 (the published FP8 recipe)";
    case LX_W_NVFP4: return "experts NVFP4, the dense projections and the head FP8, latent_up and a few small ones BF16";
    case LX_W_BF16X: return "projections in the lossless BF16X encoding, the few small ones BF16";
  }
  return "";
}

}  // namespace

// The products' maths as dromos doctor names them: one name, or the dense and the expert ones.
std::string maths_text(const lx::ModelFormats& f) {
  auto name = [](lx_math m) {
    return m == LX_MATH_INT8 ? "INT8" : m == LX_MATH_FP8 ? "FP8" : m == LX_MATH_FP4 ? "FP4" : "BF16";
  };
  if (f.prefill_math == f.expert_math) return name(f.prefill_math);
  return std::string("dense ") + name(f.prefill_math) + ", experts " + name(f.expert_math);
}

namespace {

// ---- Metis-1.7 (docs/METIS17.md) ---------------------------------------------------------------
// Its projections by the loader's names, with the shapes the config gives: fn(key, kind, E, N, K, reads), where reads
// is how many times one decode step reads the matrix (a pass's own mixer once, the MoE's dense parts once per pass,
// a routed expert stack in experts_read below).
template <typename Fn>
void each_projection17(const MetisConfig& c, Fn&& fn) {
  const Metis17Spec& x = c.m17;
  const int64_t D = c.hidden_size, HP = static_cast<int64_t>(c.hidden_size) * x.mamba_expand;
  const int64_t H = HP / x.mamba_head_dim, N = x.mamba_d_state;
  const int64_t R = static_cast<int64_t>(x.mamba_d_state * x.mamba_rope_fraction) / 2, ctrl = 2 * N + 3 * H + R;
  const int64_t E = c.n_routed_experts, Lat = c.latent_dim, I = c.expert_intermediate_size;
  const int64_t Is = c.shared_expert_intermediate_size, P = c.num_passes;
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const int kind = x.layer_kinds[static_cast<size_t>(l)];
    for (int pass = 0; pass < P; ++pass) {
      const std::string a = p + (pass ? "pass_mixer." : "mixer.");
      if (kind == Metis17Spec::kMamba3) {
        fn(a + "zx_proj", Kind::Dense, 1, 2 * HP, D, 1.0);
        fn(a + "dt_proj", Kind::Dense, 1, ctrl, D, 1.0);
        fn(a + "out_proj", Kind::Dense, 1, D, HP, 1.0);
      } else {
        const bool csa = kind == Metis17Spec::kCsa;
        fn(a + "q_down", Kind::Dense, 1, 512, D, 1.0);
        fn(a + "window_kv", Kind::Dense, 1, 256, D, 1.0);
        fn(a + "compress_proj", Kind::Dense, 1, csa ? 1024 : 512, D, 1.0);
        fn(a + "q_up", Kind::Dense, 1, 4096, 512, 1.0);
        fn(a + "out_group", Kind::Dense, 4, 512, 1024, 1.0);
        fn(a + "out_proj", Kind::Dense, 1, D, 2048, 1.0);
        if (csa) {
          fn(a + "indexer_kv_proj", Kind::Dense, 1, 256, D, 1.0);
          fn(a + "indexer_q_proj", Kind::Dense, 1, 1024, 512, 0.0);
          fn(a + "indexer_head_weights", Kind::Dense, 1, 16, D, 0.0);
        }
      }
    }
    const double passes = static_cast<double>(P);
    fn(p + "moe.latent_down", Kind::Dense, 1, Lat, D, passes);
    fn(p + "moe.latent_up", Kind::LatentUp, 1, D, Lat, passes);
    fn(p + "moe.shared_expert.gate_up", Kind::Dense, 1, 2 * Is, D, passes);
    fn(p + "moe.shared_expert.down", Kind::Dense, 1, D, Is, passes);
    fn(p + "moe.local_experts.gate_up", Kind::Experts, E, 2 * I, Lat, 0.0);
    fn(p + "moe.local_experts.down", Kind::Experts, E, Lat, I, 0.0);
  }
  fn("ngram_memory.w_k", Kind::Dense, 1, D, x.ngram_width(), 1.0);
  fn("ngram_memory.w_v", Kind::Dense, 1, D, x.ngram_width(), 1.0);
  fn("lm_head", Kind::Dense, 1, c.vocab_size, D, 1.0);
}

// The routed experts one stream reads per layer in a decode step: pass 0's top-k, and pass 1's real slots, taken as
// top-k too (its null slots cut a share of its 16; the census measures the real count).
double experts_read17(const MetisConfig& c) {
  return static_cast<double>(c.num_experts_per_tok) * c.num_passes;
}

struct Bytes17 {
  WeightBytes wb;
  double decode_weights = 0;  // bytes one decode step of one stream reads from the weights
  size_t copies = 0;          // the BF16X decode copies of the BF16-held projections and stacks
};
// The copy unit a projection's BF16X copy belongs to (Metis17Model::footprint): the projection, or a layer's routed
// experts (both stacks).
std::string copy_unit17(const std::string& key, Kind kind) {
  return kind == Kind::Experts ? key.substr(0, key.rfind('.')) : key;
}
// `held` is each projection's format as the load holds it (the recipe's where it names none), and `dropped` the copy
// units the plan leaves out.
Bytes17 bytes17(const MetisConfig& c, lx_wtype target, bool bf16x, const std::map<std::string, lx_wtype>* held = nullptr,
                const std::set<std::string>* dropped = nullptr) {
  Bytes17 b;
  const double per_expert_reads = experts_read17(c) / c.n_routed_experts;  // per layer: the stack's share read
  each_projection17(c, [&](const std::string& key, Kind kind, int64_t E, int64_t N, int64_t K, double reads) {
    const auto it = held ? held->find(key) : std::map<std::string, lx_wtype>::const_iterator();
    const lx_wtype f = held && it != held->end() ? it->second : projection_format17(target, key);
    const size_t bytes = projection_bytes(f, E * N, K, kind == Kind::Experts ? E : 0);
    size_t copy = 0;
    if (bf16x && f == LX_W_BF16 && target != LX_W_BF16X && (kind == Kind::Experts || bf16x_smaller(K)) &&
        !(dropped && dropped->count(copy_unit17(key, kind))))
      copy = projection_bytes(LX_W_BF16X, E * N, K);
    (kind == Kind::Experts ? b.wb.experts : b.wb.projections) += bytes;
    b.copies += copy;
    const double decode = static_cast<double>(copy ? copy : bytes);
    b.decode_weights += kind == Kind::Experts ? decode * per_expert_reads : decode * reads;
  });
  const Metis17Spec& x = c.m17;
  const int64_t V = c.vocab_size, D = c.hidden_size, E = c.n_routed_experts, L = c.num_hidden_layers, P = c.num_passes;
  const int64_t HP = static_cast<int64_t>(D) * x.mamba_expand, H = HP / x.mamba_head_dim, N = x.mamba_d_state;
  size_t& plain = b.wb.plain;
  plain += bf16_bytes(V * D) + bf16_bytes(2 * D);                 // the gather table, the final norms
  plain += bf16_bytes(L * 2 * D) + f32_bytes(L * 2 * D);           // the highway gates, and their tanh
  plain += 2 * bf16_bytes(2 * D);                                  // the n-gram memory's norms
  for (int64_t l = 0; l < L; ++l) {
    plain += 2 * bf16_bytes(2 * D);                                // mixer and MoE norms
    plain += 2 * static_cast<size_t>(P) * (bf16_bytes(24 * 4 * D) + 3 * bf16_bytes(24) + f32_bytes(24) + f32_bytes(3));
    plain += static_cast<size_t>(P) * bf16_bytes((E + 1) * D);    // the routers, which the load holds in bf16
    plain += 4 * f32_bytes(E) + f32_bytes(2) + bf16_bytes(c.latent_dim);  // selection biases, null bias, latent norm
    if (x.layer_kinds[static_cast<size_t>(l)] == Metis17Spec::kMamba3)
      plain += static_cast<size_t>(P) * (2 * f32_bytes(H * N) + 2 * f32_bytes(H) + 2 * bf16_bytes(N) + bf16_bytes(HP));
    else
      plain += static_cast<size_t>(P) * (bf16_bytes(512) + 2 * bf16_bytes(256) + bf16_bytes(128 * 256) + f32_bytes(16) +
                                         bf16_bytes(64) + bf16_bytes(2 * 4 * 64));
    // decode reads the controllers and the bf16 routers every step
    b.decode_weights += static_cast<double>(2 * P) * 24 * 4 * D * 2 + static_cast<double>(P) * (E + 1) * D * 2;
  }
  return b;
}

// A slot's fixed state (the Mamba-3 states, the attention windows and raw rings) and its bytes per position (the
// compressed blocks and the CSA index).
size_t state17(const MetisConfig& c) {
  const Metis17Spec& x = c.m17;
  const int64_t HP = static_cast<int64_t>(c.hidden_size) * x.mamba_expand, H = HP / x.mamba_head_dim;
  const int64_t N = x.mamba_d_state, Pm = x.mamba_head_dim;
  const int64_t R = static_cast<int64_t>(x.mamba_d_state * x.mamba_rope_fraction) / 2;
  size_t b = 0;
  for (const int kind : x.layer_kinds) {
    if (kind == Metis17Spec::kMamba3)
      b += static_cast<size_t>(H * (R + Pm * N + N + Pm)) * 4;
    else
      b += 128 * 256 * 2 + (kind == Metis17Spec::kCsa ? 8 * 1280 * 4 : 128 * 512 * 4);
  }
  return b * static_cast<size_t>(c.num_passes);
}
size_t position17(const MetisConfig& c) {
  size_t b = 0;
  for (const int kind : c.m17.layer_kinds)
    if (kind == Metis17Spec::kHca) b += 256 * 2 / 128 + 1;
    else if (kind == Metis17Spec::kCsa) b += 256 * 2 / 4 + 64 * 2 / 4;
  return b * static_cast<size_t>(c.num_passes);
}
bool long17(const MetisConfig& c, int context) { return context > c.m17.rope_base_context; }
// What a position of context costs, and what changes past the base context.
std::string context_note17(const MetisConfig& c, int context) {
  char buf[400];
  const size_t per = position17(c);
  std::snprintf(buf, sizeof buf, "The cache grows by %zu bytes a position (the compressed blocks and the CSA index): %s for %d "
                "tokens.", per, mb(per * static_cast<size_t>(context)).c_str(), context);
  std::string out = buf;
  if (long17(c, context)) {
    std::snprintf(buf, sizeof buf, " Past %d tokens the rope stretches (YaRN) and each CSA layer attends the %d blocks "
                  "its indexer picks for every %d tokens.", c.m17.rope_base_context, c.m17.csa_top_k,
                  c.m17.csa_select_stride);
    out += buf;
  }
  return out;
}

// The step's scratch for `tokens` (model/metis17.cpp allocates it): per token, pass 0's saved streams for every layer
// (the highway) dominate; the products' workspaces; the engine's sampling rows per slot.
// Past the base context, CSA's selection of each token's blocks and the indexer scores of a step's groups.
size_t scratch17(const MetisConfig& c, int tokens, int slots, const lx::ModelFormats& f, int context) {
  const size_t T = static_cast<size_t>(tokens), D = static_cast<size_t>(c.hidden_size), L = c.num_hidden_layers;
  const size_t D4 = 4 * D, V = static_cast<size_t>(c.vocab_size);
  const bool selects = long17(c, context);
  size_t per_token = (L + 1) * D4 * 4;                // the streams and pass 0's copies of them
  per_token += 4 * D * 4 + 3 * D * 2 + 2 * D * 4;     // exit, update, final rows; h, hidden; the n-gram keys and values
  per_token += 2 * D * 2 * 4 + 432 * 4 + D * 2 * 2;  // zx, Mamba control, y
  per_token += (selects ? 3088 : 2048) * 4 + 512 * 2 + 256 * 2 + 2 * 4096 * 4 + 2048 * 2;  // attention
  if (selects) per_token += static_cast<size_t>(c.m17.csa_top_k) * 4;  // the selected blocks
  per_token += 3 * 512 * 4 + (c.n_routed_experts + 1) * 4 + 32 * 4 + 2 * 1280 * 4 + 1280 * 2;  // MoE
  per_token += D4 * 2 + 1024 * 2 * 2 + 3 * 4;         // the cast copy, the n-gram rows, the metadata
  size_t b = aligned(T * per_token);
  const int kmax = static_cast<int>(std::max<size_t>(D4, 4096));
  int64_t ws = 0, grouped = 0;
  for (const lx_math m : {LX_MATH_BF16, f.prefill_math, LX_MATH_FP8})
    ws = std::max(ws, lx_gemm_workspace_bytes(tokens, kmax, m));
  for (const lx_math m : {LX_MATH_BF16, f.expert_math, LX_MATH_FP8})
    grouped = std::max(grouped, lx_moe_grouped_workspace_bytes(tokens, c.latent_dim, c.expert_intermediate_size,
                                                                 c.n_routed_experts, c.m17.expert_slots, m));
  b += aligned(static_cast<size_t>(ws)) + aligned(static_cast<size_t>(grouped));
  b += static_cast<size_t>(slots) * (D4 * 4 + D * 4 + 4 * V * 4);  // last rows; the engine's logits and counts
  if (selects)
    b += aligned((T / 16 + 2 * static_cast<size_t>(std::max(slots, 1))) *
                 (static_cast<size_t>(context) / static_cast<size_t>(c.m17.csa_ratio) + 1) * 4);  // the scores
  return b;
}

// ---- Metis-1.7's memory, exactly ---------------------------------------------------------------
// The driver hands out device memory in pages of 2 MiB: an allocation of its own takes whole pages (on the RTX 5070 Ti
// a buffer of 1 MiB to 2 MiB took 2 MiB, and 300-odd buffers of their own held 0.3 GB that a count of bytes never saw).
// The load and the model each take an arena or two, so the plan counts each allocation in pages.
constexpr size_t kDevicePage = 2 * kMiB;
size_t pages(size_t bytes) { return (bytes + kDevicePage - 1) / kDevicePage * kDevicePage; }

// The engine's buffers for `slots` sequences of `context` (runtime/engine.cpp): each slot's sampling rows (the logits,
// the seen and output counts, the work row), its parameters, pick and logprob, the top logprobs, the prompt's scratch
// and the grammar masks, each an allocation of its own.
size_t engine_bytes17(const MetisConfig& c, int slots, int context) {
  const size_t S = static_cast<size_t>(slots), V = static_cast<size_t>(c.vocab_size);
  size_t b = 4 * pages(S * V * 4);
  b += pages(S * sizeof(lx_sampling)) + 2 * pages(S * 4) + 2 * pages(S * static_cast<size_t>(kMaxTopLogprobs) * 4);
  b += pages(static_cast<size_t>(context) * 4) + pages(S * 4) + pages(S * ((V + 31) / 32) * 4);
  return b;
}

// What a resident Metis-1.7 plan allocates in one target: the load (ModelWeights::layout, from the folder's headers),
// the model (Metis17Model::footprint) and the engine (engine_bytes17), each allocation in whole pages. The BF16X decode
// copies are the model's, by unit, for the plan to keep or leave out. With no folder (a config alone, as the tests
// give), the load holds the recipe's formats (projection_format17) and bytes17's count of the bytes.
// What it does not count, the CUDA context aside (the free memory is read with it), kReserveBytes holds back: the
// lazily loaded kernels, the decode steps' captured graphs and the cuBLASLt workspace, about 0.2 GB together on the RTX
// 5070 Ti at 32 streams.
struct Memory17 {
  const MetisConfig* c = nullptr;
  lx::ModelFormats formats;  // the model's, the copies on when the plan may keep them
  std::map<std::string, lx_wtype> held;
  size_t weights = 0;  // the load's allocations, in pages
  std::map<std::string, Metis17Model::Footprint::Copy> copies;
  int context = 0, step = 0;
  // Everything, for `slots` sequences with `copy_bytes` of the copies kept, at the plan's context or `at`.
  size_t total(int slots, size_t copy_bytes, int at = 0) const {
    const int ctx = at > 0 ? at : context;
    const Metis17Model::Footprint f = Metis17Model::footprint(*c, held, formats, slots, ctx, step, false);
    return weights + pages(f.bytes + copy_bytes + overflow_allowance(copy_bytes)) + engine_bytes17(*c, slots, ctx);
  }
  // The copies' overflow records depend on the weights, which the plan does not read (Metis17Model::footprint): it
  // allows 1/4096 of the copies' bytes for them. Metis-1.7's folders hold 2 KB of them in 1 GB of copies.
  static size_t overflow_allowance(size_t copy_bytes) { return copy_bytes / 4096; }
};

Memory17 memory17(const MetisConfig& c, const CheckpointInfo& ck, lx_wtype target, const lx::ModelFormats& formats,
                  int context, int step) {
  Memory17 m;
  m.c = &c;
  m.formats = formats;
  m.context = context;
  m.step = step;
  if (!ck.dir.empty()) {
    const ModelWeights::Layout l = ModelWeights::layout(ck.dir, c, target);
    m.held = l.held;
    for (const size_t a : l.allocations) m.weights += pages(a);
  } else {
    each_projection17(c, [&](const std::string& key, Kind, int64_t, int64_t, int64_t, double) {
      m.held[key] = projection_format17(target, key);
    });
    m.weights = pages(bytes17(c, target, false, &m.held).wb.total());
  }
  m.copies = Metis17Model::footprint(c, m.held, formats, 1, context, step, false).copies;
  return m;
}

// The copies, in the order the room goes to them (CopyUnit): the ones read every step first, by the decode bytes each
// saves per byte it holds. The MoE's dense products are read by both passes, every other projection by its own pass
// once (the head and the n-gram memory's once a step), and a layer's routed experts by the share of them the planned
// sequences touch in each pass.
std::vector<CopyUnit> copy_units17(const MetisConfig& c, const std::map<std::string, Metis17Model::Footprint::Copy>& copies,
                                   int sequences) {
  const double passes = c.num_passes, k = c.num_experts_per_tok, E = c.n_routed_experts;
  const double touched = 1.0 - std::pow(1.0 - k / E, std::max(1, sequences));
  std::vector<CopyUnit> units;
  for (const auto& [unit, copy] : copies) {
    const bool experts = unit.find("local_experts") != std::string::npos;
    const bool router = unit.size() >= 6 && unit.compare(unit.size() - 6, 6, "router") == 0;
    const double reads = experts ? passes * touched : unit.find(".moe.") != std::string::npos && !router ? passes : 1.0;
    const double saved = (static_cast<double>(copy.source) - static_cast<double>(copy.bytes)) * reads;
    units.push_back(CopyUnit{unit, copy.bytes, saved, !experts});
  }
  std::sort(units.begin(), units.end(), [](const CopyUnit& a, const CopyUnit& b) {
    if (a.every_step != b.every_step) return a.every_step;
    if (a.density() != b.density()) return a.density() > b.density();
    return a.unit < b.unit;
  });
  return units;
}

// What a copy unit is, for the notes.
std::string copy_label17(const MetisConfig& c, const std::string& u) {
  if (u == "lm_head") return "the LM head";
  if (u.rfind("ngram_memory.", 0) == 0) return "n-gram projections";
  if (u.find("local_experts") != std::string::npos) return "routed experts";
  if (u.find("shared_expert") != std::string::npos) return "shared experts";
  if (u.find("latent_") != std::string::npos) return "latent projections";
  if (u.size() >= 6 && u.compare(u.size() - 6, 6, "router") == 0) return "routers";
  const int l = u.rfind("layers.", 0) == 0 ? std::atoi(u.c_str() + 7) : -1;
  if (l >= 0 && l < static_cast<int>(c.m17.layer_kinds.size()) && c.m17.layer_kinds[static_cast<size_t>(l)] == Metis17Spec::kMamba3)
    return "Mamba-3 projections";
  return "attention projections";
}

}  // namespace

// Metis-1.7's plan: resident in the format asked for (or stored), as many sequences as fit at the context asked for,
// steps of kMinStepTokens (pass 0's saved streams cost 0.6 MB a token). The n-gram tables stay on the host.
// Every format, for dromos doctor: its bytes, whether the useful sequences fit beside it, and its decode ceiling.
std::vector<FormatOption> options17(const DeviceInfo& d, const MetisConfig& c, const CheckpointInfo& ck, int step,
                                    int useful, size_t per_slot, size_t budget, int context, bool fast_math) {
  std::vector<FormatOption> out;
  const lx_wtype stored = ck.stored;
  for (const lx_wtype f : {LX_W_BF16, LX_W_BF16X, LX_W_INT8, LX_W_FP8, LX_W_NVFP4}) {
    FormatOption o;
    o.format = f;
    o.loadable = can_load(f, stored, c, &o.load);
    if (f == LX_W_BF16X && !o.loadable && stored != LX_W_BF16) continue;
    const lx::ModelFormats formats = model_formats(f, d, false, fast_math);
    if (o.loadable) {  // what the load would hold, counted as the plan counts it
      const Memory17 m = memory17(c, ck, f, formats, context, step);
      o.weight_bytes = m.weights;
      o.fits = m.total(useful, 0) <= budget;
      const Bytes17 fb = bytes17(c, f, false, &m.held);
      if (d.bandwidth_gbs > 0)
        o.decode_ceiling_tps = d.bandwidth_gbs * 1e9 * decode_efficiency(d, f, false) /
                               (fb.decode_weights + 2.0 * static_cast<double>(state17(c)));
    } else {  // the recipe's, from another folder
      const Bytes17 fb = bytes17(c, f, false);
      o.weight_bytes = fb.wb.total();
      o.fits = o.weight_bytes + scratch17(c, step, useful, formats, context) + useful * per_slot < budget;
      if (d.bandwidth_gbs > 0)
        o.decode_ceiling_tps = d.bandwidth_gbs * 1e9 * decode_efficiency(d, f, false) /
                               (fb.decode_weights + 2.0 * static_cast<double>(state17(c)));
    }
    o.maths = maths_text(model_formats(f, d, false));
    const std::string fast = maths_text(model_formats(f, d, false, true));
    o.fast_maths = fast == o.maths ? std::string("-") : fast;
    out.push_back(o);
  }
  return out;
}

// Metis-1.7 with its routed experts offloaded (runtime/offload.h): the dense weights, the sequences' state and blocks
// and a step's scratch in VRAM, and what is left as the expert cache. Both passes hand the runtime 16 slots a token.
Plan make_offload_plan_metis17(const DeviceInfo& d, const MetisConfig& c, const CheckpointInfo& ck,
                               const PlanRequest& req, int context, const Bytes17& b, size_t per_slot) {
  const lx_wtype format = req.weights >= 0 ? static_cast<lx_wtype>(req.weights) : ck.stored;
  size_t budget = static_cast<size_t>(static_cast<double>(d.free_bytes) * req.memory_fraction);
  if (req.vram_budget > 0)
    budget = std::min(budget, req.vram_budget > kCudaContextBytes ? req.vram_budget - kCudaContextBytes : 0);
  budget = budget > kOffloadMarginBytes ? budget - kOffloadMarginBytes : 0;
  lx::ModelFormats formats = model_formats(format, d, false);
  formats.expert_math = LX_MATH_BF16;
  const int step = kMinStepTokens;
  const int64_t n_experts = static_cast<int64_t>(c.num_hidden_layers) * c.n_routed_experts;
  const size_t dense = b.wb.total() - b.wb.experts;
  const size_t expert = b.wb.experts / static_cast<size_t>(n_experts);
  auto fixed_for = [&](int n) {
    return dense + static_cast<size_t>(n) * per_slot + scratch17(c, step, n, formats, context);
  };
  // At the least every layer holds one decode step's slots.
  const size_t least = expert * static_cast<size_t>(c.num_hidden_layers) * static_cast<size_t>(c.m17.expert_slots);
  int slots = std::max(1, req.sequences);
  while (slots > 1 && budget < fixed_for(slots) + least) --slots;
  if (budget < fixed_for(slots) + least)
    throw std::runtime_error("Metis-1.7 does not run on " + std::string(this_device(d)) + " even with its experts offloaded: " +
                             format_name(format) + " needs " + gb(fixed_for(1) + least) + " (dense weights, one sequence of " +
                             std::to_string(context) + " tokens and one step of experts); " + gb(budget) +
                             " is available");
  // The vision tower, when the room past one step of experts holds it: an offloaded plan has no spare beside its expert
  // cache, so the tower's bytes come out of the cache (--no-vision keeps them there).
  size_t vision = 0;
  std::string vision_note;
  bool streamed = false;
  if (req.vision && !ck.dir.empty() && lx::vision::Tower::present(ck.dir)) {
    // Streamed: the cache gives up a fifth of what holding the tower's weights would take.
    streamed = !d.unified;
    const size_t vb = pages(lx::vision::Tower::device_bytes(lx::vision::Tower::kDefaultMaxPatches, streamed));
    if (budget >= fixed_for(slots) + least + vb) {
      vision = vb;
      vision_note = "Images: the vision tower takes " + gb(vb) + " of VRAM from the expert cache" +
                    (streamed ? std::string(", its weights streamed from pinned host memory") : std::string()) +
                    " (--no-vision gives it back).";
    } else {
      vision_note = "Images off: the vision tower's " + gb(vb) + " does not fit beside one step of experts.";
    }
  }
  const size_t cache = std::min(budget - fixed_for(slots) - vision, b.wb.experts) / expert * expert;
  Plan p;
  p.vision_bytes = vision;
  p.vision_streamed = streamed && vision > 0;
  p.stored = ck.stored;
  p.weights = format;
  p.recipe = recipe_for(format);
  p.convert_at_load = ck.stored != format;
  p.prefill_math = p.batch_math = formats.prefill_math;
  p.expert_math = formats.expert_math;
  p.max_slots = slots;
  p.kv_capacity = context;
  p.max_step_tokens = step;
  p.prefill_chunk = std::max(1, step - slots);
  p.weight_bytes = dense + cache;
  p.state_bytes = state17(c) * static_cast<size_t>(slots);
  p.kv_bytes = position17(c) * static_cast<size_t>(context) * static_cast<size_t>(slots);
  p.scratch_bytes = scratch17(c, step, slots, formats, context);
  p.budget_bytes = budget;
  set_prefix_budget(p, d, budget, budget, true);
  p.reason = req.weights < 0 ? std::string("the format the file stores") : std::string("as asked");
  Plan::Offload& o = p.offload;
  o.enabled = true;
  o.expert_cache_bytes = cache;
  o.resident_fraction = static_cast<double>(cache) / static_cast<double>(b.wb.experts);
  o.ram_expert_bytes = req.ram_budget > 0 ? std::min(req.ram_budget, b.wb.experts) : b.wb.experts;
  o.disk_expert_bytes = b.wb.experts - o.ram_expert_bytes;
  o.vram_budget = req.vram_budget;
  o.ram_budget = req.ram_budget;
  offload::ExpertShape shape;
  shape.n_layers = c.num_hidden_layers;
  shape.n_experts = c.n_routed_experts;
  shape.top_k = c.m17.expert_slots;
  shape.L = c.latent_dim;
  shape.I = c.expert_intermediate_size;
  shape.type = p.recipe.experts;
  const offload::Placement placement = offload::plan_placement(
      shape, static_cast<int64_t>(cache), req.ram_budget > 0 ? static_cast<int64_t>(req.ram_budget) : -1, nullptr);
  o.cpu_fraction = placement.cpu_fraction;
  o.max_cpu_pairs = placement.max_cpu_pairs;
  o.prefetch = 0;
  auto& n = p.notes;
  n.push_back("Metis-1.7: holding the weights as " + format_name(format) + ", " + p.reason + ".");
  char buf[256];
  std::snprintf(buf, sizeof buf, "It does not fit this GPU usefully, so its routed experts are offloaded: %.0f%% of them "
                "(%s) cached in VRAM, all of them in %s.", 100.0 * o.resident_fraction, gb(cache).c_str(),
                o.disk_expert_bytes ? "pinned RAM and on NVMe" : "pinned RAM");
  n.push_back(buf);
  if (!vision_note.empty()) n.push_back(vision_note);
  n.push_back("Dense weights " + gb(dense) + " in VRAM.");
  if (o.resident_fraction < kMinResident)
    n.push_back("Less than half of the experts fit in VRAM, so most decode steps read some across PCIe.");
  for (const std::string& line : placement.notes) n.push_back(line);
  n.push_back((slots == 1 ? std::string("One sequence, ") : "Up to " + std::to_string(slots) + " sequences, ") +
              std::to_string(context) + (slots == 1 ? " tokens." : " tokens each."));
  n.push_back(context_note17(c, context));
  n.push_back("The n-gram memory stays on the host, memory-mapped: the CPU decodes each step's rows while the GPU runs "
              "the first layers, and 2 KB a token crosses to the GPU.");
  return p;
}

Plan make_plan_metis17(const DeviceInfo& d, const MetisConfig& c, const CheckpointInfo& ck, const PlanRequest& req) {
  const lx_wtype stored = ck.stored;
  const bool asked = req.weights >= 0;
  const lx_wtype target = asked ? static_cast<lx_wtype>(req.weights) : stored;
  std::string how;
  if (!can_load(target, stored, c, &how)) throw std::runtime_error(format_name(target) + " cannot be planned: " + how);
  const size_t budget = resident_budget(d, req);
  const int step = kMinStepTokens;
  // Past the base context the CSA layers pick their blocks with the indexer and the rope stretches (YaRN), up to the
  // length the config gives.
  const int context_cap = std::max(c.max_position_embeddings, c.m17.rope_base_context);
  const int context = std::clamp(req.context > 0 ? req.context : kDefaultContext, 16, context_cap);
  const size_t per_slot = state17(c) + position17(c) * static_cast<size_t>(context);
  const bool copies_ok = req.bf16x && bf16x_available() && bf16x_copies_pay(d) && target != LX_W_BF16X;
  const lx::ModelFormats plain_formats = model_formats(target, d, false, req.fast_math);
  // Everything the load, the model and the engine allocate, counted as they allocate it (Memory17).
  const Memory17 mem = memory17(c, ck, target, model_formats(target, d, copies_ok, req.fast_math), context, step);
  auto fits = [&](int slots, size_t copy_bytes) { return mem.total(slots, copy_bytes) <= budget; };
  auto most = [&](int n, size_t copy_bytes) {
    while (n > 0 && !fits(n, copy_bytes)) --n;
    return n;
  };
  const int useful = req.sequences > 0 ? std::min(req.sequences, kUsefulSlots) : kUsefulSlots;
  // Not resident usefully: the routed experts go to the offload runtime in the same format (BF16 is 24.3 GB, more than
  // a 16 GB card holds), before anything narrower is considered.
  const bool offloadable = !d.cpu && (target == LX_W_BF16 || target == LX_W_INT8 || target == LX_W_FP8);
  if (offloadable && most(useful, 0) < useful) {
    Plan p = make_offload_plan_metis17(d, c, ck, req, context, bytes17(c, target, false, &mem.held), per_slot);
    p.options = options17(d, c, ck, step, useful, per_slot, budget, context, req.fast_math);
    return p;
  }
  // The sequences first: the ones asked for, or the useful count when the plan sizes them.
  int slots = most(req.sequences > 0 ? req.sequences : useful, 0);
  if (slots < 1) {
    std::string why = format_name(target) + " needs " + gb(mem.total(1, 0)) + " for one sequence of " +
                      std::to_string(context) + " tokens; " + gb(budget) + " is free for the model";
    for (const lx_wtype f : {LX_W_INT8, LX_W_FP8, LX_W_NVFP4}) {
      if (f == target || !can_load(f, stored, c)) continue;
      const Memory17 other = memory17(c, ck, f, model_formats(f, d, false, req.fast_math), context, step);
      if (other.total(1, 0) <= budget) why += "\n  " + format_name(f) + " fits (" + gb(other.weights) + "): --weights " + weights_flag(f);
    }
    throw std::runtime_error("Metis-1.7 does not run on " + std::string(this_device(d)) + " as " + format_name(target) +
                             ":\n  " + why);
  }
  // Then the BF16X decode copies, in the room the sequences leave, the copy that saves the most decode bytes per byte it
  // holds first (copy_units17). One that does not fit is left out and named in the notes: a copy never takes a sequence.
  std::set<std::string> dropped;
  std::vector<CopyUnit> left_out;
  size_t copy_bytes = 0, dropped_bytes = 0, kept_units = 0;
  const std::vector<CopyUnit> units = copies_ok ? copy_units17(c, mem.copies, slots) : std::vector<CopyUnit>{};
  for (const CopyUnit& u : units) {
    if (fits(slots, copy_bytes + u.bytes)) {
      copy_bytes += u.bytes;
      ++kept_units;
    } else {
      dropped.insert(u.unit);
      left_out.push_back(u);
      dropped_bytes += u.bytes;
    }
  }
  // When the plan sizes them, the sequences past the useful count take what the copies leave.
  if (req.sequences <= 0)
    while (slots < kMaxSlots && fits(slots + 1, copy_bytes)) ++slots;
  const bool copies = copy_bytes > 0;
  if (!copies && !units.empty()) {  // every copy left out: none is made
    dropped.clear();
    for (const CopyUnit& u : units) dropped.insert(u.unit);
  }
  // The vision tower, in the room the sequences and copies leave: it takes no copy, and no sequence asked for. On a
  // discrete GPU with too little room for its weights it streams them from pinned host memory a layer at a time
  // (model/vision.h), in about a fifth of the device memory; when even that does not fit and the plan sizes the
  // sequences itself, it takes the room of up to a quarter of them (FP8 on a 16 GB card: 3 of 22). What is left goes
  // to the prefix cache.
  std::string vision_note;
  size_t vision_bytes = 0;
  bool vision_streamed = false;
  if (req.vision && !ck.dir.empty() && lx::vision::Tower::present(ck.dir)) {
    const int patches = lx::vision::Tower::kDefaultMaxPatches;
    const size_t vb = pages(lx::vision::Tower::device_bytes(patches));
    const size_t vs = pages(lx::vision::Tower::device_bytes(patches, true));
    // The budget the sequences and copies fill: the startup margin is the prefix cache's to leave, not the tower's.
    auto room = [&](int n, size_t need) { return mem.total(n, copy_bytes) + need <= budget; };
    if (room(slots, vb)) {
      vision_bytes = vb;
      vision_note = "Images: the vision tower holds " + gb(vb) + " (BF16 weights and the workspace for " +
                    std::to_string(patches / 4) + " image tokens at a time).";
    } else {
      const size_t need = d.unified ? vb : vs;
      int n = slots;
      if (req.sequences <= 0)
        while (n > std::max(1, slots - slots / 4) && !room(n, need)) --n;
      if (room(n, need)) {
        const int given = slots - n;
        slots = n;
        vision_bytes = need;
        vision_streamed = !d.unified;
        vision_note = std::string("Images: the vision tower ") +
                      (vision_streamed ? "streams its BF16 weights from pinned host memory a layer at a time, in " +
                                             gb(need) + " of VRAM (" + gb(vb) + " would hold them all)"
                                       : "holds " + gb(need)) +
                      (given > 0 ? ", in the room of " + std::to_string(given) + (given == 1 ? " sequence" : " sequences") +
                                       " (--no-vision gives it back)"
                                 : std::string()) +
                      ".";
      } else {
        vision_note = "Images off: the vision tower's " + gb(need) +
                      " does not fit beside the sequences and copies (fewer --sequences or a shorter --context makes room).";
      }
    }
  }
  const size_t total = mem.total(slots, copy_bytes);
  const Bytes17 chosen = bytes17(c, target, copies, &mem.held, &dropped);

  Plan p;
  p.stored = stored;
  p.weights = target;
  p.recipe = recipe_for(target);
  p.convert_at_load = stored != target;
  p.bf16x_decode = copies;
  p.bf16x_dropped = copies ? dropped : std::set<std::string>{};
  p.prefill_math = plain_formats.prefill_math;
  p.batch_math = p.prefill_math;
  p.expert_math = plain_formats.expert_math;
  p.max_slots = slots;
  p.kv_capacity = context;
  p.max_step_tokens = step;
  p.prefill_chunk = std::max(1, step - slots);
  p.weight_bytes = mem.weights + copy_bytes;
  p.bf16x_bytes = copy_bytes;
  p.state_bytes = state17(c) * static_cast<size_t>(slots);
  p.kv_bytes = position17(c) * static_cast<size_t>(context) * static_cast<size_t>(slots);
  // The rest of the model's arena and the engine's buffers: every byte the plan counts is in one of the four.
  const size_t counted = p.weight_bytes + p.state_bytes + p.kv_bytes;
  p.scratch_bytes = total > counted ? total - counted : 0;
  p.budget_bytes = budget;
  p.offload.vram_budget = req.vram_budget;
  p.offload.ram_budget = req.ram_budget;
  p.vision_bytes = vision_bytes;
  p.vision_streamed = vision_streamed;
  set_prefix_budget(p, d, budget, total + p.vision_bytes, false);
  // One stream's decode: the weights it reads, and its state read and written.
  const double active = chosen.decode_weights + 2.0 * static_cast<double>(state17(c)) +
                        static_cast<double>(position17(c)) * kUsefulContext;
  if (d.bandwidth_gbs > 0) p.decode_ceiling_tps = d.bandwidth_gbs * 1e9 * decode_efficiency(d, target, copies) / active;
  p.reason = !asked ? std::string("the format the file stores")
                    : target == stored ? std::string("as asked, the format the file stores") : "as asked: " + how + " at load";
  p.options = options17(d, c, ck, step, useful, per_slot, budget, context, req.fast_math);
  auto& n = p.notes;
  n.push_back("Metis-1.7: holding the weights as " + format_name(target) + ", " + p.reason + ".");
  n.push_back("Weights " + gb(p.weight_bytes) + (copies ? " with lossless BF16X decode copies (" + gb(p.bf16x_bytes) + ")" : "") + ".");
  if (!left_out.empty()) {
    const std::string seqs = std::to_string(slots) + (slots == 1 ? " sequence" : " sequences");
    n.push_back(copies ? "Decode reads lossless BF16X copies of " + std::to_string(kept_units) + " of " +
                             std::to_string(units.size()) + " of the BF16 tensors; the rest (" + gb(dropped_bytes) +
                             ") read the BF16 weights, as their copies do not fit beside the " + seqs + "."
                       : "BF16X decode copies left out: their " + gb(dropped_bytes) + " does not fit beside the " + seqs +
                             "; decode reads the BF16 weights.");
    std::map<std::string, std::pair<size_t, size_t>> by_label;  // label: copy units, bytes
    for (const CopyUnit& u : left_out) {
      auto& e = by_label[copy_label17(c, u.unit)];
      e.first += 1;
      e.second += u.bytes;
    }
    std::string list;
    for (const auto& kv : by_label) {
      if (!list.empty()) list += ", ";
      list += kv.first + (kv.second.first > 1 ? " x" + std::to_string(kv.second.first) : std::string()) + " (" +
              mb(kv.second.second) + ")";
    }
    if (copies) n.push_back("  Copies left out, for want of room beside the " + seqs + ": " + list + ".");
  }
  n.push_back("Dense products multiply in " + math_name(p.prefill_math, d) + "; routed experts in " +
              math_name(p.expert_math, d) + ".");
  std::string asked_for;
  if (req.sequences > slots) {
    // What the sequences asked for would need: the longest context they fit at, the copies left out.
    int lo = 0, hi = context;
    while (lo < hi) {
      const int mid = (lo + hi + 1) / 2;
      if (mid >= 16 && mem.total(req.sequences, 0, mid) <= budget) lo = mid;
      else hi = mid - 1;
    }
    asked_for = ": " + std::to_string(req.sequences) + " were asked for, " +
                (lo >= 16 ? "which fit at up to " + std::to_string(lo) + " tokens each"
                          : "more than this GPU holds at any context");
  }
  n.push_back((slots == 1 ? std::string("One sequence, ") : "Up to " + std::to_string(slots) + " sequences, ") +
              std::to_string(context) + (slots == 1 ? " tokens (" : " tokens each (") + gb(p.state_bytes + p.kv_bytes) +
              " of state and cache)" + asked_for + ".");
  n.push_back(context_note17(c, context));
  if (!vision_note.empty()) n.push_back(vision_note);
  n.push_back("A step takes up to " + std::to_string(step) + " tokens; prompts are prefilled " +
              std::to_string(p.prefill_chunk) + " tokens at a time.");
  n.push_back("The n-gram memory stays on the host, memory-mapped: the CPU decodes each step's rows while the GPU runs "
              "the first layers, and 2 KB a token crosses to the GPU.");
  if (p.decode_ceiling_tps > 0) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "One stream reads about %s per token, so it decodes at about %.0f tokens per second.",
                  mb(static_cast<size_t>(active)).c_str(), p.decode_ceiling_tps);
    n.push_back(buf);
  }
  n.push_back("Memory: " + gb(total) + " planned of " + gb(budget) + " available.");
  return p;
}

Plan make_plan(const DeviceInfo& d, const MetisConfig& c, const CheckpointInfo& ck, const PlanRequest& req) {
  if (c.metis17) {
    if (!d.built)
      throw std::runtime_error("this build has no kernels for sm_" + std::to_string(d.real_cc()) +
                               "; rebuild with -DLX_ARCHS=all to include every architecture the engine runs on");
    return make_plan_metis17(d, c, ck, req);
  }
  if (!d.built)
    throw std::runtime_error("this build has no kernels for sm_" + std::to_string(d.real_cc()) +
                             "; rebuild with -DLX_ARCHS=all to include every architecture the engine runs on");

  // The format: the file's own, or the one the user named. Never wider than the file, and NVFP4 only from a
  // stored NVFP4 folder (can_load); nothing narrower is ever picked for the user.
  const lx_wtype stored = ck.stored;
  const bool asked = req.weights >= 0;
  const lx_wtype target = asked ? static_cast<lx_wtype>(req.weights) : stored;
  std::string how;
  if (!can_load(target, stored, c, &how)) throw std::runtime_error(format_name(target) + " cannot be planned: " + how);

  const size_t budget = resident_budget(d, req);
  const size_t per_slot_state = state_bytes_per_slot(c);
  const size_t history = req.speculative ? spec_history_bytes(c) : 0;  // one buffer, whatever the slot count
  const size_t per_position = kv_bytes_per_position(c);
  const int context_cap = c.max_position_embeddings > 0 ? c.max_position_embeddings : kDefaultContext;
  const int slot_cap = req.sequences > 0 ? req.sequences : kMaxSlots;
  const int context_wanted = std::clamp(req.context > 0 ? req.context : kDefaultContext, 1, context_cap);
  // Fitting usefully takes kUsefulSlots sequences (or as many as were asked for, when fewer); the plan then
  // gives as many as fit, up to what was asked.
  const int useful_slots = req.sequences > 0 ? std::min(req.sequences, kUsefulSlots) : kUsefulSlots;

  // One format at one tier: the largest context (from context_wanted, halving down to floor_ctx) at which
  // at least want_slots sequences fit beside the weights and a step. The full step (kMaxStepTokens) is kept
  // when the useful sequences fit beside it, so extra sequences never shrink prefill to its smallest step;
  // otherwise the smallest step (kMinStepTokens) is taken.
  struct Fit {
    lx_wtype format = LX_W_BF16;
    bool bf16x = false;
    lx::ModelFormats formats;
    WeightBytes wb;
    size_t need = 0;  // the bytes the format needs for want_slots at floor_ctx
    int context = 0, slots = 0, step = kMaxStepTokens;
    bool ok = false;
  };
  auto attempt = [&](lx_wtype format, bool bf16x, int want_slots, int floor_ctx, int cap) {
    Fit f;
    f.format = format;
    f.bf16x = bf16x;
    f.formats = model_formats(format, d, bf16x, req.fast_math);
    f.wb = weight_bytes(c, format, bf16x);
    f.need = f.wb.total() + scratch_bytes(c, kMinStepTokens, 0, f.formats) + history +
             static_cast<size_t>(want_slots) * (per_slot_state + per_position * static_cast<size_t>(floor_ctx));
    const int need_slots = std::min(want_slots, cap);
    for (int ctx = context_wanted;; ctx = std::max(floor_ctx, ctx / 2)) {
      const size_t per_slot = per_slot_state + per_position * static_cast<size_t>(ctx);
      // The largest step tier that holds the sequences. An explicit count is held in full when some tier does: the
      // full step first, then the smaller one, so 32 asked for never settle for the 23 a 2048-token step leaves room
      // for. Without a count, the first tier that holds the useful sequences is kept, as before.
      int got = -1, got_step = kMaxStepTokens;
      for (const int step : {kMaxStepTokens, kMinStepTokens}) {
        const size_t fixed = f.wb.total() + scratch_bytes(c, step, 0, f.formats) + history;
        if (budget <= fixed || per_slot == 0) continue;
        int slots = static_cast<int>(std::min<size_t>((budget - fixed) / per_slot, static_cast<size_t>(cap)));
        // the scratch grows with the slots' metadata too; take back any slot that no longer fits
        while (slots > 0 && fixed + scratch_bytes(c, step, slots, f.formats) - scratch_bytes(c, step, 0, f.formats) +
                                    static_cast<size_t>(slots) * per_slot > budget)
          --slots;
        if (slots < need_slots) continue;
        if (slots > got) got = slots, got_step = step;
        if (req.sequences <= 0 || got >= cap) break;
      }
      if (got >= 0) {
        f.context = ctx;
        f.slots = got;
        f.step = got_step;
        f.ok = true;
        return f;
      }
      if (req.context > 0 || ctx <= floor_ctx) break;  // an explicit context is kept, or nothing smaller helps
    }
    return f;
  };

  // Every format, for dromos doctor and for the notes that name a faster one.
  const bool bf16x_kernels = bf16x_available();
  std::vector<FormatOption> options;
  for (const lx_wtype f : {LX_W_BF16, LX_W_BF16X, LX_W_INT8, LX_W_FP8, LX_W_NVFP4}) {
    FormatOption o;
    o.format = f;
    o.loadable = can_load(f, stored, c, &o.load);
    if (f == LX_W_BF16X && !o.loadable && stored != LX_W_BF16) continue;  // only a BF16 file has a BF16X form
    o.weight_bytes = weight_bytes(c, f).total();
    if (f != LX_W_BF16X && bf16x_kernels && bf16x_copies_pay(d)) o.bf16x_bytes = weight_bytes(c, f, true).bf16x;
    o.fits = attempt(f, false, useful_slots, kUsefulContext, slot_cap).ok;
    o.decode_ceiling_tps = decode_ceiling_tps(d, c, f, f != LX_W_BF16X && bf16x_kernels && bf16x_copies_pay(d), kUsefulContext);
    o.maths = maths_text(model_formats(f, d, false));
    const std::string fast = maths_text(model_formats(f, d, false, true));
    o.fast_maths = fast == o.maths ? std::string("-") : fast;
    options.push_back(o);
  }
  // The narrower format to name when this plan is slower than it needs to be: of the ones this file loads into
  // and this GPU holds usefully, the one that decodes fastest, INT8 on a tie. On Metis that is INT8 wherever it
  // loads: it quantizes the tensors the FP8 recipe keeps wide, so it reads fewer bytes, and it measured closer to
  // BF16 than FP8 on every reference prompt (Praxis, 2026-10-28).
  auto faster = [&](double here) -> const FormatOption* {
    const FormatOption* best = nullptr;
    for (const FormatOption& o : options) {
      if (!o.loadable || !o.fits || width_of(o.format) >= width_of(target) || o.decode_ceiling_tps <= here * 1.1) continue;  // 10%: a note names a format only when it is clearly faster
      if (!best || o.decode_ceiling_tps > best->decode_ceiling_tps ||
          (o.decode_ceiling_tps == best->decode_ceiling_tps && o.format == LX_W_INT8))
        best = &o;
    }
    return best;
  };
  auto describe_load = [&]() {
    if (!asked) return std::string("the format the file stores");
    if (target == stored) return std::string("as asked, the format the file stores");
    return "as asked: " + how + " at load";
  };

  // Resident first, without the BF16X decode copies: at least the useful sequences, as many as fit up to the count asked
  // for (the useful count, by default), and the step's scratch. The copies come after, from what is left (block C).
  const int reserve = req.sequences > 0 ? req.sequences : kUsefulSlots;
  const size_t copies = target == LX_W_BF16X ? 0 : weight_bytes(c, target, true).bf16x;
  const bool copies_wanted = copies > 0 && req.bf16x && bf16x_kernels && bf16x_copies_pay(d);
  // The count asked for is tried first, in full; failing that, the useful count, with as many as fit up to the count asked.
  Fit chosen = attempt(target, false, reserve, kUsefulContext, reserve);
  if (!chosen.ok) chosen = attempt(target, false, useful_slots, kUsefulContext, reserve);
  std::string bf16x_off;  // why the plan makes no copies, for the offloaded plan to say
  if (copies > 0) {
    if (!req.bf16x) bf16x_off = "BF16X decode copies off (--no-bf16x): decode reads the BF16 weights.";
    else if (!bf16x_kernels) bf16x_off = "No BF16X decode copies: the loaded backend has no BF16X kernels.";
    else if (!bf16x_copies_pay(d))
      bf16x_off = "No BF16X decode copies: on a CPU, expanding them costs more time than the bytes they save, so decode "
                  "reads the BF16 weights.";
  }

  // Not resident usefully: offload the routed experts in the same format before anything narrower is considered.
  // A CPU keeps every expert in RAM, which is where an offload would keep them too: no offload applies, and a model that
  // does not fit RAM is said to need that much and no more.
  std::string offload_why;
  if (!chosen.ok && !d.cpu) {
    if (target == LX_W_BF16 || target == LX_W_INT8 || target == LX_W_FP8) {
      try {
        PlanRequest same = req;
        same.weights = target;
        Plan p = make_offload_plan(d, c, ck, same);
        p.stored = stored;
        p.options = options;
        set_prefix_budget(p, d, p.budget_bytes, p.budget_bytes, true);
        const FormatOption* self = nullptr;
        for (const FormatOption& o : options)
          if (o.format == target) self = &o;
        p.reason = describe_load();
        if (copies > 0)
          p.bf16x_reason = req.bf16x && bf16x_kernels
                               ? "No BF16X decode copies: offloaded, the VRAM goes to the expert cache."
                               : bf16x_off;
        std::vector<std::string> notes;
        notes.push_back("Holding the weights as " + format_name(target) + ", " + p.reason + ".");
        notes.push_back("It does not fit this GPU usefully (" + gb(self ? self->weight_bytes : 0) + " of weights, " +
                        gb(budget) + " free for the model), so its routed experts are offloaded:");
        for (const std::string& n : p.notes) notes.push_back("  " + n);
        notes.push_back("Weights in VRAM " + gb(p.weight_bytes) + " (" + recipe_text(target) + "), " +
                        std::to_string(p.max_slots) + (p.max_slots == 1 ? " sequence" : " sequences") + " of " +
                        std::to_string(p.kv_capacity) + " tokens.");
        if (!p.bf16x_reason.empty()) notes.push_back(p.bf16x_reason);
        notes.push_back("Dense products multiply in " + math_name(p.prefill_math, d) +
                        "; offloaded experts weight-only, in BF16 math.");
        if (const FormatOption* o = faster(0.0))
          notes.push_back("--weights " + weights_flag(o->format) + " would fit on the GPU (" +
                          gb(o->weight_bytes) + ") and decode at about " + tps(o->decode_ceiling_tps) +
                          " tok/s, with every expert resident (" + o->load + ").");
        p.notes = std::move(notes);
        return p;
      } catch (const std::runtime_error& e) {
        offload_why = e.what();
      }
    } else {
      offload_why = "offloaded experts run in BF16, INT8 or FP8, not " + format_name(target);
    }
  }
  // Then the limited tier: one sequence of kLimitedContext positions, said so in the notes.
  bool limited = false;
  if (!chosen.ok) {
    chosen = attempt(target, false, 1, kLimitedContext, slot_cap);
    limited = chosen.ok;
  }
  if (!chosen.ok) {
    std::string why = "\n  " + format_name(target) + " needs " + gb(chosen.need) + " for one sequence of " +
                      std::to_string(kLimitedContext) + " tokens; " +
                      (d.cpu ? gb(budget) + " of this machine's " + gb(std::max(d.total_bytes, d.free_bytes)) +
                                   " of RAM can hold the model, less what the system keeps"
                             : gb(budget) + " is free for the model");
    if (!offload_why.empty()) why += "\n  and offloading the experts does not help: " + offload_why;
    // "Fits" names only what runs from this checkpoint; NVFP4, which loads from its own, says how to run it.
    for (const FormatOption& o : options) {
      if (!o.fits || o.format == target) continue;
      if (o.loadable)
        why += "\n  " + format_name(o.format) + " fits (" + gb(o.weight_bytes) + "): --weights " + weights_flag(o.format) +
               ", " + o.load;
      else if (o.format == LX_W_NVFP4)
        why += "\n  " + format_name(o.format) + " would fit (" + gb(o.weight_bytes) + ")" +
               (o.load.rfind("from ", 0) == 0 ? " " : ", ") + o.load;
    }
    throw std::runtime_error("the model does not run on " + std::string(this_device(d)) + " as " + format_name(target) + ":" + why);
  }

  // The BF16X decode copies take the room the reserved sequences and the step's scratch leave, the copy with the most
  // decode bytes saved per byte held first. One that does not fit is skipped and named in the notes. A copy never takes a
  // sequence, and a single stream has the room for every copy.
  std::string bf16x_reason;
  std::set<std::string> dropped;
  std::vector<CopyUnit> left_out;
  size_t copy_bytes = 0, kept_units = 0, dropped_bytes = 0;
  const size_t reserved = chosen.wb.total() + scratch_bytes(c, chosen.step, chosen.slots, chosen.formats) + history +
                          static_cast<size_t>(chosen.slots) * (per_slot_state + per_position * static_cast<size_t>(chosen.context));
  size_t room = budget > reserved ? budget - reserved : 0;
  const std::vector<CopyUnit> units = copies_wanted ? copy_units(c, target, chosen.slots) : std::vector<CopyUnit>{};
  for (const CopyUnit& u : units) {
    if (u.bytes <= room) {
      room -= u.bytes;
      copy_bytes += u.bytes;
      ++kept_units;
    } else {
      dropped.insert(u.unit);
      left_out.push_back(u);
      dropped_bytes += u.bytes;
    }
  }
  // By default, the sequences past the useful count take what the copies leave.
  int slots = chosen.slots;
  if (req.sequences <= 0) {
    const int64_t per_slot = static_cast<int64_t>(per_slot_state + per_position * static_cast<size_t>(chosen.context));
    while (slots < slot_cap) {
      const int64_t grow = per_slot + static_cast<int64_t>(scratch_bytes(c, chosen.step, slots + 1, chosen.formats)) -
                           static_cast<int64_t>(scratch_bytes(c, chosen.step, slots, chosen.formats));
      if (grow > static_cast<int64_t>(room)) break;
      room -= static_cast<size_t>(grow);
      ++slots;
    }
  }
  if (copies > 0) {
    const std::string decode = d.cpu ? "Decode" : "Graph decode";
    const std::string kept =
        target == LX_W_BF16 ? "the BF16 weights" : "the BF16 tensors " + format_name(target) + " keeps wide";
    const std::string seqs = std::to_string(slots) + (slots == 1 ? " sequence" : " sequences");
    // The graph decode reads the copies. The opt-in decode program reads the same tensors as stored, which holds the
    // same bits, since a BF16X copy decodes to exactly the bf16 values it was made from.
    const std::string program = d.cpu ? "" : " The opt-in decode program reads " + kept + " as stored, to the same bits.";
    if (!bf16x_off.empty()) bf16x_reason = bf16x_off;
    else if (dropped.empty())
      bf16x_reason = decode + " reads lossless BF16X copies of " + kept + " (" + gb(copy_bytes) +
                     " more): the same logits to the bit from about 1.3x fewer bytes." + program +
                     " Prefill reads the BF16 copy.";
    else if (kept_units > 0)
      bf16x_reason = decode + " reads lossless BF16X copies of " + std::to_string(kept_units) + " of " +
                     std::to_string(units.size()) + " projections of " + kept + " (" + gb(copy_bytes) +
                     " more); the rest (" + gb(dropped_bytes) + ") read the BF16 weights, as their copies do not fit beside the " +
                     seqs + "." + program;
    else
      bf16x_reason = "BF16X decode copies dropped: their " + gb(copies) + " does not fit beside the " + seqs +
                     "; decode reads the BF16 weights.";
  }

  Plan p;
  p.stored = stored;
  p.weights = target;
  p.recipe = recipe_for(target);
  p.convert_at_load = stored != target;
  p.bf16x_decode = copy_bytes > 0;
  p.bf16x_dropped = dropped;
  p.prefill_math = chosen.formats.prefill_math;
  p.batch_math = p.prefill_math;
  p.expert_math = chosen.formats.expert_math;
  p.max_slots = slots;
  p.kv_capacity = chosen.context;
  p.weight_bytes = chosen.wb.total() + copy_bytes;
  p.bf16x_bytes = copy_bytes;
  p.state_bytes = per_slot_state * static_cast<size_t>(slots);
  p.kv_bytes = per_position * static_cast<size_t>(chosen.context) * static_cast<size_t>(slots);
  p.options = options;
  p.offload.vram_budget = req.vram_budget;
  p.offload.ram_budget = req.ram_budget;

  // The step the sequences were given, and the scratch for the sequences the plan holds.
  p.max_step_tokens = chosen.step;
  p.scratch_bytes = scratch_bytes(c, chosen.step, slots, chosen.formats) + history;
  p.prefill_chunk = std::max(1, chosen.step - slots);
  p.budget_bytes = budget;
  set_prefix_budget(p, d, budget, p.weight_bytes + p.state_bytes + p.kv_bytes + p.scratch_bytes, false);
  const double active = decode_bytes_per_token(c, target, p.bf16x_decode, p.kv_capacity, &p.bf16x_dropped);
  if (d.bandwidth_gbs > 0 && active > 0)
    p.decode_ceiling_tps = d.bandwidth_gbs * 1e9 * decode_efficiency(d, target, p.bf16x_decode) / active;

  // Notes, in the order a person reads them.
  p.reason = describe_load();
  p.bf16x_reason = bf16x_reason;
  auto& n = p.notes;
  n.push_back("Holding the weights as " + format_name(target) + ", " + p.reason + ".");
  if (limited)
    n.push_back(std::string(d.cpu ? "This machine's memory" : "This GPU") + " is small for the model: it runs " + std::to_string(p.max_slots) + " sequence" +
                (p.max_slots == 1 ? "" : "s") + " of up to " + std::to_string(p.kv_capacity) + " tokens" +
                (offload_why.empty() ? "" : " (offloading the experts does not apply: " + offload_why + ")") + ".");
  n.push_back("Weights " + gb(p.weight_bytes) + ": " + recipe_text(target) + ".");
  if (!p.bf16x_reason.empty()) n.push_back(p.bf16x_reason);
  if (!left_out.empty()) {
    std::map<std::string, std::pair<size_t, size_t>> by_label;  // label: copy units, bytes
    for (const CopyUnit& u : left_out) {
      auto& e = by_label[copy_label(u.unit)];
      e.first += 1;
      e.second += u.bytes;
    }
    std::string list;
    for (const auto& kv : by_label) {
      if (!list.empty()) list += ", ";
      list += kv.first + (kv.second.first > 1 ? " x" + std::to_string(kv.second.first) : std::string()) + " (" +
              gb(kv.second.second) + ")";
    }
    n.push_back("  Copies left out, for want of room beside the " + std::to_string(p.max_slots) +
                (p.max_slots == 1 ? " sequence" : " sequences") + ": " + list + ".");
  }
  n.push_back("Dense products multiply in " + math_name(p.prefill_math, d) + "; routed experts in " +
              math_name(p.expert_math, d) + ".");
  if (req.fast_math && p.prefill_math == LX_MATH_BF16 && p.recipe.dense != LX_W_BF16 && p.recipe.dense != LX_W_BF16X)
    n.push_back(std::string(d.cpu ? "This CPU has no instruction for " : "This GPU has no tensor-core instruction for ") +
                format_name(p.recipe.dense) + " math, so the weights are expanded in registers and multiplied in " +
                (d.cpu ? "f32." : "BF16."));
  n.push_back((p.max_slots == 1 ? std::string("One sequence, ") : "Up to " + std::to_string(p.max_slots) + " sequences, ") +
              std::to_string(p.kv_capacity) + (p.max_slots == 1 ? " tokens (" : " tokens each (") + gb(p.state_bytes + p.kv_bytes) +
              " of state and cache)" +
              (req.sequences > p.max_slots ? ": " + std::to_string(req.sequences) + " were asked for" : "") + ".");
  n.push_back("A step takes up to " + std::to_string(p.max_step_tokens) + " tokens; prompts are prefilled " +
              std::to_string(p.prefill_chunk) + " tokens at a time.");
  if (p.decode_ceiling_tps > 0) {
    char buf[200];
    std::snprintf(buf, sizeof buf,
                  "One stream reads about %s per token, so it decodes at about %.0f tokens per second.",
                  mb(static_cast<size_t>(active)).c_str(), p.decode_ceiling_tps);
    n.push_back(buf);
  }
  if (!req.fast_math) {
    const std::string fast = maths_text(model_formats(target, d, p.bf16x_decode, true));
    if (fast != maths_text(p.formats()))
      n.push_back("--fast-math multiplies in " + fast + " instead: faster prefill, less accurate than BF16.");
  }
  if (const FormatOption* o = faster(p.decode_ceiling_tps))
    n.push_back("--weights " + weights_flag(o->format) +
                " would decode at about " + tps(o->decode_ceiling_tps) + " tok/s against " +
                tps(p.decode_ceiling_tps) + " here (" + o->load + ").");
  const size_t planned = p.weight_bytes + p.state_bytes + p.kv_bytes + p.scratch_bytes;
  n.push_back("Memory: " + gb(planned) + " planned of " + gb(budget) + " available.");
  if (d.cpu && planned > d.free_bytes)
    n.push_back("Only " + gb(d.free_bytes) + " of RAM is free now, so the system pages other programs out to make room "
                "as the model loads; the first tokens may be slow.");
  return p;
}

}  // namespace lx::runtime
