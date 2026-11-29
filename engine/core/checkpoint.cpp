// The Metis checkpoint loader (checkpoint.h).
//
// A folder is read as the file says: a tensor's dtype names its format (BF16; F8_E4M3 with a per-row
// F32 weight_scale for FP8; U8 packed nibbles with an e4m3 weight_scale per 16 values and an F32
// weight_scale_2 per expert for NVFP4). Projections are the weights the engine multiplies by; every
// other BF16 or F32 tensor is a plain tensor, uploaded as it is.
//
// The target (LoadOptions::target) decides the format each projection is held in:
//   - the target equal to the folder's own format keeps every projection exactly as the file stores it;
//   - otherwise the recipe for the target decides, per projection (recipe() below), and a projection
//     whose file format differs is converted: its bf16 values (copied from the file, or dequantized
//     from its quantized bytes) are rounded to the target with lx_quantize_weight, one expert at a time,
//     so the peak device memory is the final footprint plus one expert's scratch.
//
// Recipes (recipe() below), each checked against the folder it describes:
//   - FP8: the published FP8 folders (Praxis, Logos) quantize the Mamba in_proj, the attention qkv and out,
//     and the routed experts; everything else is BF16, the tied head included.
//   - NVFP4: the GPTQ NVFP4 folder (Praxis, Logos) quantizes the routed experts to NVFP4, the dense projections
//     and the tied head to FP8, and keeps the MoE latent_up BF16.
//   - INT8: the engine's int8 decode policy (metis.cpp: every projection made with quantize = true is int8
//     unless LX_W8_KEEP names it, default out_proj). The projections the engine makes with quantize = false
//     stay bf16 there too: the pass LoRA, and the depth memory's key, value and metadata write. So the INT8
//     keep set is the Mamba out_proj and those five, all bf16 in every target.
// The lossless target (BF16X) is no rounding at all: every projection the other targets quantize is held
// in the lossless encoding of bf16x.cu, which reproduces the checkpoint's bf16 bits exactly. The wide ones
// stay bf16 there too, as in every target.
//
// The NVFP4 path has no conversion: a stored NVFP4 folder is loaded as it is (GPTQ-rounded block scales and
// all), and converting a BF16 or FP8 folder to NVFP4 is refused, because round-to-nearest fails its KL.
// The folder's conversion_receipt.json files are the provenance of the BF16 source (their tensors are the
// source's dtypes); they carry no list of projections kept wide, so no receipt is read for the recipe.
#include "core/checkpoint.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/safetensors.h"
#include "cuda/kernels.h"

namespace lx {
namespace {

void check(int status, const std::string& what) {
  if (status != 0) throw std::runtime_error(what + ": " + lx_rt_error_string(status));
}

void check_lx(int status, const std::string& what) {
  if (status != 0) throw std::runtime_error(what + " failed with error code " + std::to_string(status));
}

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

// Whether `name` ends with the dotted component `suffix` ("mixer.qkv" matches "layers.4.mixer.qkv").
bool ends_with_part(std::string_view name, std::string_view suffix) {
  if (name.size() < suffix.size() || name.substr(name.size() - suffix.size()) != suffix) return false;
  return name.size() == suffix.size() || name[name.size() - suffix.size() - 1] == '.';
}

bool contains(std::string_view s, std::string_view part) { return s.find(part) != std::string_view::npos; }

// Bytes of one row of an [N, K] matrix in a format, and of its scales (kernels.h, "Weight formats").
size_t row_bytes(lx_wtype t, int64_t K) {
  switch (t) {
    case LX_W_BF16: return 2 * static_cast<size_t>(K);
    case LX_W_NVFP4: return static_cast<size_t>(K / 2);
    case LX_W_BF16X: return static_cast<size_t>(lx_bf16x_row_bytes(static_cast<int>(K)));
    default: return static_cast<size_t>(K);
  }
}

// The projection a name refers to: the ".weight" suffix is optional.
std::string projection_key(const std::string& name) {
  if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) return name.substr(0, name.size() - 7);
  return name;
}
size_t scale_row_bytes(lx_wtype t, int64_t K) {
  switch (t) {
    case LX_W_INT8:
    case LX_W_FP8: return 4;
    case LX_W_NVFP4: return static_cast<size_t>(K / 16);
    default: return 0;
  }
}

// The format a projection's data has, from its dtype in the file.
lx_wtype format_of(DType dtype) {
  switch (dtype) {
    case DType::BF16: return LX_W_BF16;
    case DType::F8_E4M3: return LX_W_FP8;
    case DType::U8: return LX_W_NVFP4;
    case DType::I8: return LX_W_INT8;
    default: throw std::runtime_error("a projection cannot be stored as " + std::string(dtype_name(dtype)));
  }
}

// The weights the engine multiplies by, named by the tensor name without ".weight". The tied head is
// "embedding" (its gather table is the plain "embedding.weight").
constexpr std::string_view kProjectionParts[] = {
    "mixer.impl.mixer.in_proj", "mixer.impl.mixer.out_proj", "mixer.qkv",
    "mixer.out",                "mixer.pass_lora_down",      "mixer.pass_lora_up",
    "moe.latent_down",          "moe.latent_up",             "moe.shared_expert.gate_up",
    "moe.shared_expert.down",   "moe.local_experts.gate_up", "moe.local_experts.down",
    "depth_memory.query",       "depth_memory.state_write",  "depth_memory.output",
    "depth_memory.route_projection", "depth_memory.key",     "depth_memory.value",
    "depth_memory.metadata_write",
};

// Metis-1.7's projections (docs/METIS17.md). Each layer's second-pass mixer is "pass_mixer", which no "mixer." suffix
// matches, so both spellings are listed. q_up ([heads, head_dim, rank]) is held as one [heads * head_dim, rank] matrix;
// out_group ([groups, rank, group_width]) and the expert stacks are stacks. The untied head is "lm_head".
constexpr std::string_view kMixer17Parts[] = {
    "zx_proj", "dt_proj", "out_proj", "q_down", "window_kv", "compress_proj", "indexer_kv_proj", "indexer_q_proj",
    "indexer_head_weights", "q_up", "out_group",
};
constexpr std::string_view kOther17Parts[] = {
    "moe.latent_down", "moe.latent_up", "moe.shared_expert.gate_up", "moe.shared_expert.down",
    "moe.local_experts.gate_up", "moe.local_experts.down", "ngram_memory.w_k", "ngram_memory.w_v",
};

bool is_projection_key17(std::string_view key) {
  if (key == "lm_head") return true;
  for (const std::string_view part : kMixer17Parts) {
    const std::string a = "mixer." + std::string(part), b = "pass_mixer." + std::string(part);
    if (ends_with_part(key, a) || ends_with_part(key, b)) return true;
  }
  for (const std::string_view part : kOther17Parts)
    if (ends_with_part(key, part)) return true;
  return false;
}

// Tensors of a Metis-1.7 file the engine never reads: a drafter and a vision tower.
bool skipped17(std::string_view name) {
  return name.rfind("drafter.", 0) == 0 || name.rfind("vision_", 0) == 0;
}

// A 1.7 mixer projection by its part name ("zx_proj"), in either pass.
bool mixer17(std::string_view key, std::string_view part) {
  return ends_with_part(key, "mixer." + std::string(part)) || ends_with_part(key, "pass_mixer." + std::string(part));
}

// The 1.7 recipes. The routed experts take the target in every one; the small control projections (the Mamba-3
// dt_proj with its B, C, dt, A, trapezoid and angle rows, and the indexer's head weights) and the n-gram memory's
// projections stay BF16; FP8 quantizes the large dense projections too and keeps the head BF16, as 1.6's FP8 folder
// does; NVFP4 is the published NVFP4 folder's recipe (below).
bool is_expert(std::string_view key);

lx_wtype recipe17(lx_wtype target, std::string_view key) {
  const bool expert = is_expert(key);
  if (mixer17(key, "dt_proj") || mixer17(key, "indexer_head_weights") || ends_with_part(key, "ngram_memory.w_k") ||
      ends_with_part(key, "ngram_memory.w_v"))
    return target == LX_W_BF16X ? LX_W_BF16X : LX_W_BF16;
  switch (target) {
    case LX_W_BF16: return LX_W_BF16;
    case LX_W_INT8: return LX_W_INT8;
    case LX_W_BF16X: return LX_W_BF16X;
    case LX_W_FP8: return key == "lm_head" ? LX_W_BF16 : LX_W_FP8;
    case LX_W_NVFP4:
      // As the NVFP4 folder holds it: experts NVFP4; the wide dense products and the head FP8; the Mamba output,
      // the latent projections and the attention's per-head factors BF16. (The folder holds the attention layers'
      // out_proj in FP8; an NVFP4 load keeps every tensor as stored, so only the plan's byte count sees this.)
      if (expert) return LX_W_NVFP4;
      if (key == "lm_head" || mixer17(key, "zx_proj") || mixer17(key, "q_down") || mixer17(key, "window_kv") ||
          mixer17(key, "compress_proj") || ends_with_part(key, "moe.shared_expert.gate_up") ||
          ends_with_part(key, "moe.shared_expert.down"))
        return LX_W_FP8;
      return LX_W_BF16;
    default: return LX_W_BF16;
  }
}

bool is_projection_key(std::string_view key) {
  if (key == "embedding") return true;
  for (const std::string_view part : kProjectionParts)
    if (ends_with_part(key, part)) return true;
  return false;
}

bool is_scale_name(std::string_view name) {
  return ends_with_part(name, "weight_scale") || ends_with_part(name, "weight_scale_2") ||
         ends_with_part(name, "input_scale");
}

// The routed expert stacks, whose stored bytes a skip_experts load leaves off the device.
bool is_expert(std::string_view key) { return contains(key, "local_experts."); }

// The format a projection is held in for a target (see the recipes at the top of this file).
lx_wtype recipe(lx_wtype target, std::string_view key) {
  const bool expert = is_expert(key);
  if (key == "embedding") {
    // The tied head: FP8 for NVFP4 (as the published folder), its own format otherwise. The FP8 folder
    // keeps it BF16, so FP8 is the one target that does too.
    switch (target) {
      case LX_W_NVFP4: return LX_W_FP8;
      case LX_W_FP8: return LX_W_BF16;
      default: return target;
    }
  }
  // Wide in every target: the Mamba-2 out_proj, the pass LoRA, and the depth memory's metadata write.
  if (ends_with_part(key, "mixer.impl.mixer.out_proj") || ends_with_part(key, "mixer.pass_lora_down") ||
      ends_with_part(key, "mixer.pass_lora_up") || ends_with_part(key, "depth_memory.metadata_write"))
    return LX_W_BF16;
  // The depth memory's key and value: bf16 in the FP8 folder and in the engine's int8 policy, FP8 in the
  // GPTQ NVFP4 folder.
  if (ends_with_part(key, "depth_memory.key") || ends_with_part(key, "depth_memory.value"))
    return target == LX_W_NVFP4 ? LX_W_FP8 : LX_W_BF16;
  switch (target) {
    case LX_W_BF16:
      return LX_W_BF16;
    case LX_W_INT8:
      return LX_W_INT8;
    case LX_W_FP8:
      if (expert || ends_with_part(key, "mixer.impl.mixer.in_proj") || ends_with_part(key, "mixer.qkv") ||
          ends_with_part(key, "mixer.out"))
        return LX_W_FP8;
      return LX_W_BF16;
    case LX_W_NVFP4:
      if (expert) return LX_W_NVFP4;
      if (ends_with_part(key, "moe.latent_up")) return LX_W_BF16;
      return LX_W_FP8;
    case LX_W_BF16X:
      return LX_W_BF16X;
    default:
      return LX_W_BF16;
  }
}

// The published NVFP4 checkpoint of each model family, by its Hugging Face name: NVFP4 loads from it, since
// round-to-nearest conversion is refused. A family with none is said to have none published.
struct Nvfp4Checkpoint {
  std::string_view family;
  std::string_view repo;
};
constexpr Nvfp4Checkpoint kNvfp4[] = {
    {"praxis", "Lernex/Metis-1.6-Praxis-NVFP4"},
    {"logos", "Lernex/Metis-1.6-Logos-NVFP4"},
    {"metis-1.7", "Lernex/Metis-1.7-Logos-Research-Preview-NVFP4"},
};

std::string nvfp4_repo(const MetisConfig& config) {
  for (const Nvfp4Checkpoint& g : kNvfp4)
    if (config.family == g.family) return std::string(g.repo);
  return {};
}

// Where NVFP4 of this model loads from, as a command, or that none is published.
std::string nvfp4_source(const MetisConfig& config) {
  const std::string repo = nvfp4_repo(config);
  if (!repo.empty()) return "NVFP4 loads from its own checkpoint: dromos run " + repo;
  const std::string who = config.family.empty() ? std::string("this model") : config.family;
  return "No NVFP4 checkpoint of " + who + " is published yet.";
}

// The refusal of a conversion to NVFP4 from a folder that is not NVFP4 (ModelWeights::load).
std::string nvfp4_refusal(lx_wtype stored, const MetisConfig& config) {
  return std::string("NVFP4 from ") + (stored == LX_W_FP8 ? "an FP8" : "a BF16") +
         " checkpoint is refused: round-to-nearest conversion fails its KL. " + nvfp4_source(config);
}

// The format a folder holds, from its tensors: see ModelWeights::stored_format.
lx_wtype stored_format_of(const SafetensorsSet& set) {
  bool fp8 = false;
  for (const auto& [name, t] : set.tensors()) {
    // Metis-1.7's expert stacks have no ".weight" suffix
    if (t.dtype == DType::U8 && (ends_with_part(name, "weight") || contains(name, "local_experts."))) return LX_W_NVFP4;
    if (t.dtype == DType::F8_E4M3) fp8 = true;
  }
  return fp8 ? LX_W_FP8 : LX_W_BF16;
}

}  // namespace

lx_wtype projection_format(lx_wtype target, std::string_view projection) { return recipe(target, projection); }
lx_wtype projection_format17(lx_wtype target, std::string_view projection) { return recipe17(target, projection); }

std::string nvfp4_unavailable(lx_wtype stored, const MetisConfig& config) { return nvfp4_refusal(stored, config); }

std::string nvfp4_checkpoint(const MetisConfig& config) { return nvfp4_repo(config); }

// One projection of the folder: its tensors, the format the file holds it in, and the format it loads in.
struct Projection {
  std::string key;                     // "layers.4.mixer.qkv", "moe" stacks included; "embedding" for the head
  const TensorInfo* data = nullptr;    // .weight
  const TensorInfo* scale = nullptr;   // .weight_scale (quantized folders)
  const TensorInfo* global = nullptr;  // .weight_scale_2 (NVFP4: [E] per expert, or a scalar)
  lx_wtype src = LX_W_BF16;
  lx_wtype dst = LX_W_BF16;
  int64_t E = 1, N = 0, K = 0;  // a stack of E [N, K] matrices (E = 1 for a plain matrix)
  bool stack = false;
};

// Builds a ModelWeights from a folder. Friend of ModelWeights, so the loader can fill its members.
struct CheckpointBuilder {
  const SafetensorsSet& set;
  const MetisConfig& config;
  lx_wtype target;
  lx_wtype stored;
  ModelWeights& out;
  bool skip_experts = false;  // LoadOptions::skip_experts

  size_t live = 0, peak = 0;
  DeviceBuffer scratch_bf16, scratch_data, scratch_scale;
  // Every projection's buffers but the lossless encodings (whose size the data decides) live in one arena
  // (DeviceArena): a buffer of its own per tensor held up to 2 MiB more than its bytes, 164 MB over Metis-1.7 FP8's 345
  // tensors, which a plan of the bytes never saw.
  DeviceArena arena;

  CheckpointBuilder(const SafetensorsSet& s, const MetisConfig& c, lx_wtype t, lx_wtype st, ModelWeights& o)
      : set(s), config(c), target(t), stored(st), out(o) {}

  void grow(size_t bytes) {
    live += bytes;
    peak = std::max(peak, live);
  }

  DeviceBuffer device(size_t bytes) {
    grow(bytes);
    return DeviceBuffer(bytes);
  }

  // `bytes` of the arena (open_arena sized it for every take of the load).
  void* take(size_t bytes) {
    void* p = arena.take(bytes);
    if (!p) throw std::logic_error("the weights' arena is smaller than the projections it holds");
    return p;
  }

  // What as_is or convert takes from the arena for `p`: its data, its scales and an NVFP4 stack's globals. The lossless
  // target takes nothing from it (convert_lossless).
  static size_t arena_bytes(const Projection& p) {
    if (p.dst == LX_W_BF16X) return 0;
    const bool globals = p.dst == LX_W_NVFP4 && p.stack;
    const auto piece = DeviceArena::piece;
    if (p.dst == p.src)
      return piece(p.data->bytes) + (p.scale ? piece(p.scale->bytes) : 0) +
             (globals ? piece(static_cast<size_t>(p.E) * 4) : 0);
    const size_t rows = static_cast<size_t>(p.E * p.N), scale = scale_row_bytes(p.dst, p.K);
    return piece(rows * row_bytes(p.dst, p.K)) + (scale ? piece(rows * scale) : 0) +
           (globals ? piece(static_cast<size_t>(p.E) * 4) : 0);
  }

  void open_arena(size_t bytes) {
    if (bytes == 0) return;
    DeviceBuffer b = device(bytes);
    arena.open(b.data(), bytes);
    out.buffers_.push_back(std::move(b));
  }

  void close_arena() const {
    if (arena.used() != arena.size) throw std::logic_error("the weights' arena holds more than its projections took");
  }

  // The scale and global tensors of a quantized projection, against the layouts of "Weight formats"
  // (kernels.h): FP8 has one f32 scale per row; NVFP4 has one e4m3 block scale per 16 inputs of each row
  // (so K % 16 == 0) and one f32 global per expert (one for a matrix). A folder that does not match fails
  // here, at load, rather than in a kernel.
  static void check_layout(const std::string& name, const Projection& p) {
    if (p.src == LX_W_BF16) return;
    const int64_t rows = p.E * p.N;
    if (p.src == LX_W_FP8) {
      if (p.scale->dtype != DType::F32 || p.scale->numel() != rows)
        throw std::runtime_error("FP8 projection " + name + " needs one f32 scale per row (" + std::to_string(rows) +
                                 " values)");
      return;
    }
    if (p.K % 16 != 0)
      throw std::runtime_error("NVFP4 projection " + name + " has K = " + std::to_string(p.K) +
                               ", not a multiple of 16");
    if (p.scale->dtype != DType::F8_E4M3 || p.scale->numel() != rows * (p.K / 16))
      throw std::runtime_error("NVFP4 projection " + name + " needs one e4m3 block scale per 16 inputs (" +
                               std::to_string(rows * (p.K / 16)) + " values)");
    if (!p.global) throw std::runtime_error("projection " + name + " has no weight_scale_2");
    const int64_t globals_wanted = p.stack ? p.E : 1;
    if (p.global->dtype != DType::F32 || p.global->numel() != globals_wanted)
      throw std::runtime_error("NVFP4 projection " + name + " needs one f32 global per expert (" +
                               std::to_string(globals_wanted) + " values)");
  }

  // Collects the projections of the folder, with their shapes checked against the config.
  std::vector<Projection> projections() const {
    std::vector<Projection> list;
    for (const auto& [name, t] : set.tensors()) {
      std::string key;
      if (config.metis17) {
        if (skipped17(name) || is_scale_name(name)) continue;
        // the stacks and q_up have no ".weight"
        key = ends_with_part(name, "weight") && name.size() > 7 ? name.substr(0, name.size() - 7) : name;
        if (!is_projection_key17(key)) continue;
      } else if (name == "embedding.weight") {
        key = "embedding";
      } else if (ends_with_part(name, "weight") && name.size() > 7) {
        key = name.substr(0, name.size() - 7);
      } else {
        continue;
      }
      if (!config.metis17 && (contains(name, "ngram") || name == "lm_head.weight" || !is_projection_key(key))) continue;
      Projection p;
      p.key = key;
      p.data = &t;
      p.scale = set.find(key + ".weight_scale");
      p.global = set.find(key + ".weight_scale_2");
      p.src = format_of(t.dtype);
      if (t.shape.size() == 3 && config.metis17 && mixer17(key, "q_up")) {
        p.N = t.shape[0] * t.shape[1];  // [heads, head_dim, rank]: one matrix of heads * head_dim rows
      } else if (t.shape.size() == 3) {
        p.stack = true;
        p.E = t.shape[0];
        p.N = t.shape[1];
      } else if (t.shape.size() == 2) {
        p.N = t.shape[0];
      } else {
        throw std::runtime_error("projection " + name + " has rank " + std::to_string(t.shape.size()));
      }
      p.K = p.src == LX_W_NVFP4 ? 2 * t.shape.back() : t.shape.back();
      if (p.src != LX_W_BF16 && !p.scale)
        throw std::runtime_error("projection " + name + " is quantized but has no weight_scale");
      check_layout(name, p);
      p.dst = target == stored ? p.src : (config.metis17 ? recipe17(target, key) : recipe(target, key));
      list.push_back(std::move(p));
    }
    return list;
  }

  void check_shapes(const std::vector<Projection>& list) const {
    const MetisConfig& c = config;
    for (const Projection& p : list) {
      if (p.key == "embedding" && (p.N != c.vocab_size || p.K != c.hidden_size))
        throw std::runtime_error("embedding is [" + std::to_string(p.N) + ", " + std::to_string(p.K) +
                                 "], the config says [" + std::to_string(c.vocab_size) + ", " +
                                 std::to_string(c.hidden_size) + "]");
      if (ends_with_part(p.key, "local_experts.gate_up") &&
          (p.E != c.n_routed_experts || p.N != 2 * c.expert_intermediate_size || p.K != c.latent_dim))
        throw std::runtime_error("expert gate_up in " + p.key + " does not match the config");
      if (ends_with_part(p.key, "local_experts.down") &&
          (p.E != c.n_routed_experts || p.N != c.latent_dim || p.K != c.expert_intermediate_size))
        throw std::runtime_error("expert down in " + p.key + " does not match the config");
    }
  }

  // The float values of a global scale (NVFP4): one per expert, or one scalar.
  std::vector<float> globals(const Projection& p) const {
    const size_t n = static_cast<size_t>(p.stack ? p.E : 1);
    std::vector<float> g(n, 1.0f);
    if (p.src == LX_W_NVFP4) {
      if (p.global->bytes < n * sizeof(float)) throw std::runtime_error("short weight_scale_2 for " + p.key);
      std::memcpy(g.data(), p.global->data, n * sizeof(float));
    }
    return g;
  }

  // Copies a host range into a device buffer.
  static void upload(void* dst, const void* src, size_t bytes, const std::string& what) {
    if (bytes) {
      check(lx_rt_copy(dst, src, static_cast<int64_t>(bytes), LX_COPY_H2D, nullptr), "uploading " + what);
      check(lx_rt_stream_sync(nullptr), "uploading " + what);
    }
  }

  // Expert e of a projection (or the whole matrix for a plain one), as bf16 at `dst` on the device.
  void to_bf16(const Projection& p, int64_t e, void* dst, float global) {
    const int64_t N = p.N, K = p.K;
    if (p.src == LX_W_BF16) {
      const auto* src = static_cast<const std::byte*>(p.data->data) + e * N * K * 2;
      upload(dst, src, static_cast<size_t>(N * K * 2), p.key);
      return;
    }
    const size_t data_bytes = static_cast<size_t>(N) * row_bytes(p.src, K);
    const size_t scale_bytes = static_cast<size_t>(N) * scale_row_bytes(p.src, K);
    upload(scratch_data.data(), static_cast<const std::byte*>(p.data->data) + e * static_cast<int64_t>(data_bytes),
           data_bytes, p.key);
    upload(scratch_scale.data(), static_cast<const std::byte*>(p.scale->data) + e * static_cast<int64_t>(scale_bytes),
           scale_bytes, p.key + ".weight_scale");
    lx_weight w{};
    w.type = p.src;
    w.data = scratch_data.data();
    w.scale = scratch_scale.data();
    w.global = global;
    check_lx(lx_dequantize_weight(&w, dst, N, static_cast<int>(K), nullptr), "dequantizing " + p.key);
  }

  // The scratch every conversion needs: one expert's bf16 values, and one expert's quantized bytes when
  // the file holds them quantized. Sized once, for the largest expert (or matrix) of the folder.
  void size_scratch(const std::vector<Projection>& list) {
    size_t bf16 = 0, data = 0, scale = 0;
    // The lossless target encodes a stack whole, so its scratch holds the largest stack; the others go an
    // expert at a time.
    for (const Projection& p : list) {
      // A projection held as the file stores it is copied as it is; only a conversion, and the gather table a
      // quantized 1.6 folder dequantizes, go through the scratch. Metis-1.7 FP8 loads as stored, so it takes none
      // (it took 403 MB for its head, beside the weights, until the load was done).
      if (p.dst == p.src && !(p.key == "embedding" && p.src != LX_W_BF16)) continue;
      if (p.key != "embedding")
        bf16 = std::max<size_t>(bf16, static_cast<size_t>(target == LX_W_BF16X ? p.E : 1) * p.N * p.K * 2);
      if (p.src == LX_W_BF16) continue;
      data = std::max(data, static_cast<size_t>(p.N) * row_bytes(p.src, p.K));
      scale = std::max(scale, static_cast<size_t>(p.N) * scale_row_bytes(p.src, p.K));
    }
    scratch_bf16 = device(bf16);
    scratch_data = device(data);
    scratch_scale = device(scale);
  }

  // Holds a projection in the format it is stored in: the file's bytes, copied.
  lx_weight as_is(const Projection& p) {
    const std::vector<float> g = globals(p);
    void* data = take(p.data->bytes);
    upload(data, p.data->data, p.data->bytes, p.key);
    lx_weight w{};
    w.type = p.src;
    w.data = data;
    if (p.scale) {
      void* s = take(p.scale->bytes);
      upload(s, p.scale->data, p.scale->bytes, p.key + ".weight_scale");
      w.scale = s;
    }
    w.global = g[0];
    if (p.src == LX_W_NVFP4 && p.stack) w.expert_global = upload_globals(g);
    return w;
  }

  // The per-expert globals on the device (NVFP4 stacks), in the arena.
  const float* upload_globals(const std::vector<float>& g) {
    void* d = take(g.size() * sizeof(float));
    upload(d, g.data(), g.size() * sizeof(float), "expert globals");
    return static_cast<const float*>(d);
  }

  // Converts a projection to its target format, one expert at a time. `bf16_source` (a device matrix)
  // replaces the file's bf16 values when they are already on the device, as the tied head's are.
  // The lossless target (LX_W_BF16X). A stack is one encoding of E * N rows: its rows come first and the
  // overflow records of every row follow them in one area (bf16x.cu), so the whole stack's bf16 values go
  // to the scratch first, and one lx_bf16x_encode writes it. The scratch holds the largest stack.
  lx_weight convert_lossless(const Projection& p, const void* bf16_source) {
    const int64_t rows = p.E * p.N;
    void* bf16 = const_cast<void*>(bf16_source);
    if (!bf16) {
      const std::vector<float> g = globals(p);
      for (int64_t e = 0; e < p.E; ++e) {
        auto* at = static_cast<std::byte*>(scratch_bf16.data()) + static_cast<size_t>(e * p.N * p.K) * 2;
        to_bf16(p, e, at, g[static_cast<size_t>(e)]);
      }
      bf16 = scratch_bf16.data();
    }
    const int64_t need = lx_bf16x_bytes(bf16, rows, static_cast<int>(p.K), nullptr);
    if (need < 0) throw std::runtime_error("lossless size of " + p.key + " failed");
    DeviceBuffer data = device(static_cast<size_t>(need));
    check_lx(lx_bf16x_encode(bf16, rows, static_cast<int>(p.K), data.data(), need, nullptr), "encoding " + p.key);
    lx_weight w{};
    w.type = LX_W_BF16X;
    w.data = data.data();
    w.global = 1.0f;
    out.buffers_.push_back(std::move(data));
    return w;
  }

  lx_weight convert(const Projection& p, const void* bf16_source) {
    if (p.dst == LX_W_BF16X) return convert_lossless(p, bf16_source);
    const size_t per_row = row_bytes(p.dst, p.K), per_scale = scale_row_bytes(p.dst, p.K);
    auto* d = static_cast<std::byte*>(take(static_cast<size_t>(p.E * p.N) * per_row));
    auto* s = per_scale ? static_cast<std::byte*>(take(static_cast<size_t>(p.E * p.N) * per_scale)) : nullptr;
    const std::vector<float> src_globals = globals(p);
    std::vector<float> dst_globals(static_cast<size_t>(p.E), 1.0f);
    for (int64_t e = 0; e < p.E; ++e) {
      const void* bf16 = bf16_source;
      if (!bf16) {
        to_bf16(p, e, scratch_bf16.data(), src_globals[static_cast<size_t>(e)]);
        bf16 = scratch_bf16.data();
      }
      if (p.dst == LX_W_BF16) {
        check(lx_rt_copy(d + e * p.N * per_row, bf16, static_cast<int64_t>(p.N * p.K * 2), LX_COPY_D2D, nullptr),
              "copying " + p.key);
        check(lx_rt_stream_sync(nullptr), "copying " + p.key);
        continue;
      }
      lx_weight q{};
      q.type = p.dst;
      q.data = d + e * p.N * static_cast<int64_t>(per_row);
      q.scale = per_scale ? s + e * p.N * static_cast<int64_t>(per_scale) : nullptr;
      q.global = 1.0f;
      check_lx(lx_quantize_weight(bf16, &q, p.N, static_cast<int>(p.K), nullptr), "quantizing " + p.key);
      dst_globals[static_cast<size_t>(e)] = q.global;
    }
    lx_weight w{};
    w.type = p.dst;
    w.data = d;
    w.scale = s;
    w.global = dst_globals[0];
    if (p.dst == LX_W_NVFP4 && p.stack) w.expert_global = upload_globals(dst_globals);
    return w;
  }

  // The plain tensors (BF16 and F32, not projections), uploaded in one buffer, plus the gather table.
  // The plain tensors (BF16 and F32, not projections), in name order. Metis-1.7's routers are F32 in its folders and
  // the model multiplies them in bf16 (the reference casts them), so they are held as bf16, rounded here: the f32
  // tensors stayed on the device unread beside the model's bf16 copies of them (95 MB in each format).
  struct PlainTensor {
    const TensorInfo* t = nullptr;
    bool to_bf16 = false;
    size_t bytes() const { return to_bf16 ? t->bytes / 2 : t->bytes; }
  };
  std::vector<PlainTensor> plain_tensors() const {
    std::vector<PlainTensor> plain;
    for (const auto& [name, t] : set.tensors()) {
      if (config.metis17) {
        if (skipped17(name) || is_scale_name(name)) continue;
        if (t.dtype != DType::BF16 && t.dtype != DType::F32) continue;
        const std::string key = ends_with_part(name, "weight") && name.size() > 7 ? name.substr(0, name.size() - 7) : name;
        if (is_projection_key17(key)) continue;
        const bool router = ends_with_part(name, "moe.router.weight") || ends_with_part(name, "moe.pass_router.weight");
        plain.push_back(PlainTensor{&t, router && t.dtype == DType::F32});
        continue;
      }
      if (is_scale_name(name) || contains(name, "ngram") || name == "lm_head.weight") continue;
      if (t.dtype != DType::BF16 && t.dtype != DType::F32) continue;
      // Projections are held by their own buffers, except the BF16 gather table.
      if (name != "embedding.weight" && ends_with_part(name, "weight") && name.size() > 7 &&
          is_projection_key(name.substr(0, name.size() - 7)))
        continue;
      plain.push_back(PlainTensor{&t, false});
    }
    return plain;
  }

  // The plain tensors, uploaded in one buffer, plus the gather table.
  size_t plain_bytes() const {
    size_t total = 0;
    for (const PlainTensor& p : plain_tensors()) total += align256(p.bytes());
    return total;
  }

  // Round to the nearest bf16, ties to even, as __float2bfloat16_rn does on the device (which made the model's bf16
  // router copies until the load held them so): the same bits, a NaN the canonical 0x7fff.
  static uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return 0x7fffu;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  }

  void load_plain() {
    const std::vector<PlainTensor> plain = plain_tensors();
    size_t total = 0;
    for (const PlainTensor& p : plain) total += align256(p.bytes());
    DeviceBuffer buffer = device(total);
    auto* base = static_cast<std::byte*>(buffer.data());
    size_t offset = 0;
    std::vector<uint16_t> rounded;
    for (const PlainTensor& p : plain) {
      const TensorInfo* t = p.t;
      if (p.to_bf16) {
        const size_t n = t->bytes / 4;
        rounded.resize(n);
        const auto* src = static_cast<const std::byte*>(t->data);  // the file's bytes: no alignment is promised
        for (size_t i = 0; i < n; ++i) {
          float f;
          std::memcpy(&f, src + 4 * i, 4);
          rounded[i] = bf16_rne(f);
        }
        upload(base + offset, rounded.data(), n * 2, t->name);
      } else {
        upload(base + offset, t->data, t->bytes, t->name);
      }
      WeightView v;
      v.data = base + offset;
      v.dtype = t->dtype == DType::BF16 || p.to_bf16 ? LX_BF16 : LX_F32;
      v.shape = t->shape;
      out.plain_.emplace(t->name, std::move(v));
      offset += align256(p.bytes());
    }
    out.buffers_.push_back(std::move(buffer));
  }

  // Metis-1.7: every projection, the untied head among them, goes through the recipe; the gather table
  // (embed_tokens.weight) is a plain BF16 tensor.
  void run17() {
    std::vector<Projection> list = projections();
    check_shapes(list);
    std::sort(list.begin(), list.end(), [](const Projection& a, const Projection& b) { return a.key < b.key; });
    std::vector<Projection> held;
    for (const Projection& p : list)
      if (!(skip_experts && is_expert(p.key))) held.push_back(p);
    load_plain();
    const auto table = out.plain_.find("embed_tokens.weight");
    if (table == out.plain_.end() || table->second.dtype != LX_BF16)
      throw std::runtime_error("the folder has no BF16 embed_tokens.weight");
    size_scratch(held);
    size_t arena_total = 0;
    for (const Projection& p : held) arena_total += arena_bytes(p);
    open_arena(arena_total);
    for (const Projection& p : list) {
      out.shapes_.emplace(p.key, ModelWeights::Shape{p.E, p.N, p.K, p.stack});
      out.formats_.emplace(p.key, p.dst);
      if (skip_experts && is_expert(p.key)) continue;
      out.projections_.emplace(p.key, p.dst == p.src ? as_is(p) : convert(p, nullptr));
    }
    close_arena();
    if (!out.projections_.count("lm_head")) throw std::runtime_error("the folder has no lm_head.weight");
    out.peak_bytes_ = peak;
  }

  void run() {
    if (config.metis17) {
      run17();
      return;
    }
    std::vector<Projection> list = projections();
    check_shapes(list);
    // Name order, so the device layout does not depend on hash order. Taken before any pointer into it.
    std::sort(list.begin(), list.end(), [](const Projection& a, const Projection& b) { return a.key < b.key; });
    const Projection* head = nullptr;
    for (const Projection& p : list)
      if (p.key == "embedding") head = &p;
    if (!head) throw std::runtime_error("the folder has no embedding.weight");

    // What the device holds: every projection, or every one but the expert stacks when they are skipped. The
    // scratch is sized for those uploads alone.
    std::vector<Projection> held;
    for (const Projection& p : list)
      if (!(skip_experts && is_expert(p.key))) held.push_back(p);

    load_plain();
    size_scratch(held);
    // The gather table is BF16 on the device whatever the folder holds; the tied head comes from it.
    const void* gather = nullptr;
    if (head->src == LX_W_BF16) {
      gather = out.plain_.at("embedding.weight").data;
    } else {
      // A quantized folder: the table is the dequantized embedding, held in its own buffer.
      DeviceBuffer table = device(static_cast<size_t>(head->N * head->K * 2));
      to_bf16(*head, 0, table.data(), globals(*head)[0]);
      gather = table.data();
      out.plain_.emplace("embedding.weight", WeightView{table.data(), LX_BF16, {head->N, head->K}});
      out.buffers_.push_back(std::move(table));
    }

    // The arena: every held projection, and the tied head unless it reads the gather table.
    size_t arena_total = head->dst == LX_W_BF16 ? 0 : arena_bytes(*head);
    for (const Projection& p : held)
      if (p.key != "embedding") arena_total += arena_bytes(p);
    open_arena(arena_total);
    for (const Projection& p : list) {
      if (p.key == "embedding") continue;
      out.shapes_.emplace(p.key, ModelWeights::Shape{p.E, p.N, p.K, p.stack});
      out.formats_.emplace(p.key, p.dst);
      if (skip_experts && is_expert(p.key)) continue;  // its shape and format are kept; its bytes are not
      out.projections_.emplace(p.key, p.dst == p.src ? as_is(p) : convert(p, nullptr));
    }

    // The tied head: its format from the recipe (or the folder's own, when the target is the folder's).
    lx_weight h{};
    if (head->dst == LX_W_BF16) {
      h.type = LX_W_BF16;
      h.data = gather;
      h.global = 1.0f;
    } else if (head->dst == head->src) {
      h = as_is(*head);
    } else {
      // Converted from the gather table, which is already on the device as bf16.
      h = convert(*head, gather);
    }
    close_arena();
    out.projections_.emplace("lm_head", h);
    out.shapes_.emplace("lm_head", ModelWeights::Shape{1, head->N, head->K, false});
    out.formats_.emplace("lm_head", h.type);
    out.peak_bytes_ = peak;
  }
};

ModelWeights ModelWeights::load(const std::filesystem::path& dir, const MetisConfig& config,
                                const LoadOptions& options) {
  const SafetensorsSet set = SafetensorsSet::open(dir);
  const lx_wtype stored = stored_format_of(set);
  // Round-to-nearest to NVFP4 fails its KL, so a folder that is not NVFP4 is refused before any device work.
  if (options.target == LX_W_NVFP4 && stored != LX_W_NVFP4) throw std::runtime_error(nvfp4_refusal(stored, config));
  ModelWeights out;
  out.format_ = options.target;
  CheckpointBuilder builder(set, config, options.target, stored, out);
  builder.skip_experts = options.skip_experts;
  builder.run();
  return out;
}

lx_wtype ModelWeights::stored_format(const std::filesystem::path& dir) {
  return stored_format_of(SafetensorsSet::open(dir));
}

std::map<std::string, lx_wtype> ModelWeights::held_formats(const std::filesystem::path& dir, const MetisConfig& config,
                                                           lx_wtype target) {
  const SafetensorsSet set = SafetensorsSet::open(dir);
  ModelWeights unused;
  const CheckpointBuilder builder(set, config, target, stored_format_of(set), unused);
  std::map<std::string, lx_wtype> held;
  for (const Projection& p : builder.projections()) held[p.key] = p.dst;
  return held;
}

ModelWeights::Layout ModelWeights::layout(const std::filesystem::path& dir, const MetisConfig& config, lx_wtype target,
                                          bool skip_experts) {
  if (!config.metis17) throw std::logic_error("ModelWeights::layout reads Metis-1.7 folders");
  const SafetensorsSet set = SafetensorsSet::open(dir);
  ModelWeights unused;
  CheckpointBuilder builder(set, config, target, stored_format_of(set), unused);
  builder.skip_experts = skip_experts;
  Layout l;
  l.allocations.push_back(builder.plain_bytes());
  size_t arena = 0;
  for (const Projection& p : builder.projections()) {
    l.held[p.key] = p.dst;
    if (skip_experts && is_expert(p.key)) continue;
    if (p.dst == LX_W_BF16X)  // convert_lossless: a buffer of its own
      l.allocations.push_back(static_cast<size_t>(p.E * p.N) * static_cast<size_t>(lx_bf16x_row_bytes(static_cast<int>(p.K))));
    arena += CheckpointBuilder::arena_bytes(p);
  }
  if (arena) l.allocations.push_back(arena);
  return l;
}

const lx_weight* ModelWeights::projection(const std::string& name) const {
  const auto it = projections_.find(projection_key(name));
  return it == projections_.end() ? nullptr : &it->second;
}

std::vector<std::string> ModelWeights::projection_names() const {
  std::vector<std::string> names;
  names.reserve(projections_.size());
  for (const auto& entry : projections_) names.push_back(entry.first);
  return names;
}

ModelWeights::Shape ModelWeights::projection_shape(const std::string& name) const {
  const auto it = shapes_.find(projection_key(name));
  if (it == shapes_.end()) throw std::runtime_error("no projection " + name);
  return it->second;
}

lx_weight ModelWeights::projection_expert(const std::string& name, int64_t e) const {
  const lx_weight* w = projection(name);
  if (!w) {
    if (formats_.count(projection_key(name)))
      throw std::runtime_error(name + " is not on the device: skip_experts left it to the offload runtime");
    throw std::runtime_error("no projection " + name);
  }
  const Shape s = projection_shape(name);
  if (e < 0 || e >= s.E) throw std::runtime_error("expert " + std::to_string(e) + " is out of range for " + name);
  lx_weight v = *w;
  v.data = static_cast<const std::byte*>(w->data) + static_cast<size_t>(e * s.N) * row_bytes(w->type, s.K);
  if (w->scale)
    v.scale = static_cast<const std::byte*>(w->scale) + static_cast<size_t>(e * s.N) * scale_row_bytes(w->type, s.K);
  v.expert_global = nullptr;
  if (w->expert_global) {
    float g = 1.0f;
    const std::string what = "reading the expert global of " + name;
    check(lx_rt_copy(&g, w->expert_global + e, static_cast<int64_t>(sizeof(float)), LX_COPY_D2H, nullptr), what);
    check(lx_rt_stream_sync(nullptr), what);
    v.global = g;
  }
  return v;
}

std::pair<size_t, size_t> ModelWeights::expert_bytes(const std::string& name) const {
  // From the target format and the shape, so a skipped stack reports the same sizes a loaded one does.
  const std::string key = projection_key(name);
  const auto format = formats_.find(key);
  if (format == formats_.end()) throw std::runtime_error("no projection " + name);
  const Shape s = shapes_.at(key);
  const size_t data = static_cast<size_t>(s.N) * row_bytes(format->second, s.K);
  const size_t scale = static_cast<size_t>(s.N) * scale_row_bytes(format->second, s.K);
  return {data, scale};
}

WeightView ModelWeights::find(const std::string& name) const {
  const auto it = plain_.find(name);
  return it == plain_.end() ? WeightView{} : it->second;
}

size_t ModelWeights::device_bytes() const noexcept {
  size_t total = 0;
  for (const DeviceBuffer& b : buffers_) total += b.size();
  return total;
}

}  // namespace lx
