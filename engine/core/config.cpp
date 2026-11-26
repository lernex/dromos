#include "core/config.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace lx {
namespace {

using json = nlohmann::json;

// A field the engine cannot run without. The message names the file and the field.
template <typename T>
T required(const json& j, const char* key, const std::string& where) {
  const auto it = j.find(key);
  if (it == j.end()) throw std::runtime_error(where + ": missing field \"" + key + "\"");
  try {
    return it->get<T>();
  } catch (const json::exception&) {
    throw std::runtime_error(where + ": field \"" + key + "\" has the wrong type (" + it->type_name() + ")");
  }
}

// A field that may be absent or null; absent gives `fallback`.
template <typename T>
T optional_field(const json& j, const char* key, T fallback, const std::string& where) {
  const auto it = j.find(key);
  if (it == j.end() || it->is_null()) return fallback;
  try {
    return it->get<T>();
  } catch (const json::exception&) {
    throw std::runtime_error(where + ": field \"" + key + "\" has the wrong type (" + it->type_name() + ")");
  }
}

// A special-token id that the checkpoint may leave null (bos_token_id is null in Praxis).
std::optional<int> optional_token(const json& j, const char* key, const std::string& where) {
  const auto it = j.find(key);
  if (it == j.end() || it->is_null()) return std::nullopt;
  return optional_field<int>(j, key, 0, where);
}

void require(bool ok, const std::string& where, const std::string& message) {
  if (!ok) throw std::runtime_error(where + ": " + message);
}

std::vector<int> int_or_list(const json& j, const char* key, const std::string& where) {
  const auto it = j.find(key);
  if (it == j.end()) throw std::runtime_error(where + ": missing field \"" + key + "\"");
  try {
    if (it->is_array()) return it->get<std::vector<int>>();
    return {it->get<int>()};
  } catch (const json::exception&) {
    throw std::runtime_error(where + ": field \"" + key + "\" must be an integer or a list of integers");
  }
}

// Metis-1.7's config.json (docs/METIS17.md). The shared fields land where 1.6 keeps them, so the plan and the CLI read
// one set of names; the rest goes to c.m17.
MetisConfig parse_metis17(const json& j, const std::string& where) {
  MetisConfig c;
  c.metis17 = true;
  Metis17Spec& m = c.m17;
  c.model_type = "metis17";
  c.vocab_size = required<int>(j, "vocab_size", where);
  c.hidden_size = required<int>(j, "hidden_size", where);
  c.num_hidden_layers = required<int>(j, "num_hidden_layers", where);
  const auto kinds = required<std::vector<std::string>>(j, "layer_types", where);
  require(static_cast<int>(kinds.size()) == c.num_hidden_layers, where, "layer_types needs one entry per layer");
  for (size_t i = 0; i < kinds.size(); ++i) {
    const std::string& k = kinds[i];
    if (k == "mamba3") {
      m.layer_kinds.push_back(Metis17Spec::kMamba3);
    } else if (k == "hca" || k == "csa") {
      m.layer_kinds.push_back(k == "hca" ? Metis17Spec::kHca : Metis17Spec::kCsa);
      c.attention_layer_indices.push_back(static_cast<int>(i));
    } else {
      throw std::runtime_error(where + ": layer_types entry \"" + k + "\" is not mamba3, hca or csa");
    }
  }
  c.num_passes = required<int>(j, "num_passes", where);
  c.max_passes = optional_field<int>(j, "max_passes", c.num_passes, where);
  c.rms_norm_eps = required<float>(j, "rms_norm_eps", where);
  c.tie_word_embeddings = required<bool>(j, "tie_word_embeddings", where);
  c.max_position_embeddings = optional_field<int>(j, "max_position_embeddings", 0, where);
  c.bos_token_id = optional_token(j, "bos_token_id", where);
  c.pad_token_id = optional_token(j, "pad_token_id", where);
  c.eos_token_ids = int_or_list(j, "eos_token_id", where);
  c.family = optional_field<std::string>(j, "family", "metis-1.7", where);
  c.torch_dtype = optional_field<std::string>(j, "torch_dtype", "", where);

  c.mamba_expand = m.mamba_expand = required<int>(j, "mamba_expand", where);
  c.mamba_d_state = m.mamba_d_state = required<int>(j, "mamba_d_state", where);
  c.mamba_head_dim = m.mamba_head_dim = required<int>(j, "mamba_head_dim", where);
  c.mamba_n_groups = m.mamba_n_groups = required<int>(j, "mamba_n_groups", where);
  c.mamba_chunk_size = m.mamba_chunk_size = optional_field<int>(j, "mamba_chunk_size", 64, where);
  c.mamba_norm_eps = m.mamba_norm_eps = required<float>(j, "mamba_norm_eps", where);
  m.mamba_rope_fraction = required<float>(j, "mamba_rope_fraction", where);

  c.num_attention_heads = required<int>(j, "num_attention_heads", where);
  c.num_key_value_heads = required<int>(j, "num_key_value_heads", where);
  c.head_dim = required<int>(j, "head_dim", where);
  m.attention_query_rank = required<int>(j, "attention_query_rank", where);
  m.attention_output_groups = required<int>(j, "attention_output_groups", where);
  m.attention_group_rank = required<int>(j, "attention_group_rank", where);
  m.attention_rope_dims = required<int>(j, "attention_rope_dims", where);
  m.rope_theta = required<float>(j, "rope_theta", where);
  m.rope_base_context = required<int>(j, "rope_base_context", where);
  m.attention_window = required<int>(j, "attention_window", where);
  m.hca_ratio = required<int>(j, "hca_ratio", where);
  m.csa_ratio = required<int>(j, "csa_ratio", where);
  m.csa_top_k = required<int>(j, "csa_top_k", where);
  m.csa_select_stride = required<int>(j, "csa_select_stride", where);
  m.csa_compressed_horizon = required<int>(j, "csa_compressed_horizon", where);
  m.indexer_heads = required<int>(j, "indexer_heads", where);
  m.indexer_head_dim = required<int>(j, "indexer_head_dim", where);

  c.n_streams = required<int>(j, "n_streams", where);
  c.mhc_sinkhorn_iterations = m.mhc_sinkhorn_iterations = required<int>(j, "mhc_sinkhorn_iterations", where);
  m.residual_scale = required<float>(j, "residual_scale", where);
  m.loom_highway = required<bool>(j, "loom_highway", where);
  require(optional_field<bool>(j, "mhc_dynamic", true, where), where, "Metis-1.7 needs mhc_dynamic true");

  c.latent_dim = required<int>(j, "latent_dim", where);
  c.n_routed_experts = required<int>(j, "n_routed_experts", where);
  c.num_experts_per_tok = required<int>(j, "num_experts_per_tok", where);
  m.expert_slots = required<int>(j, "expert_slots", where);
  c.min_routed_k = 0;
  c.max_routed_k = m.expert_slots;
  c.expert_intermediate_size = required<int>(j, "expert_intermediate_size", where);
  c.shared_expert_intermediate_size = required<int>(j, "shared_expert_intermediate_size", where);

  const auto ng = j.find("ngram_memory");
  require(ng != j.end() && ng->is_object(), where, "missing object \"ngram_memory\"");
  const std::string nw = where + " (ngram_memory)";
  m.ngram_file = optional_field<std::string>(*ng, "file", "ngram_memory.safetensors", nw);
  m.ngram_canonical_ids = optional_field<std::string>(*ng, "canonical_ids", "NGRAM_CANONICAL_IDS.uint32", nw);
  m.ngram_orders = required<std::vector<int>>(*ng, "orders", nw);
  m.ngram_tables_per_order = required<int>(*ng, "tables_per_order", nw);
  m.ngram_rows_per_table = required<int64_t>(*ng, "rows_per_table", nw);
  m.ngram_value_dim = required<int>(*ng, "value_dim", nw);
  for (const auto& v : required<std::vector<uint64_t>>(*ng, "hash_seeds", nw))
    m.ngram_hash_seeds.push_back(static_cast<uint32_t>(v));
  m.ngram_hash_multiplier = static_cast<uint32_t>(required<uint64_t>(*ng, "hash_multiplier", nw));
  m.ngram_injection_layers = required<std::vector<int>>(*ng, "injection_layers", nw);
  m.ngram_trits_per_byte = optional_field<int>(*ng, "trits_per_byte", 5, nw);
  require(optional_field<std::string>(*ng, "format", "ternary", nw) == "ternary", nw, "only the ternary table loads");

  for (const int v : {c.vocab_size, c.hidden_size, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads,
                      c.head_dim, c.mamba_d_state, c.mamba_expand, c.mamba_head_dim, c.mamba_n_groups, c.n_streams,
                      c.latent_dim, c.n_routed_experts, c.num_experts_per_tok, c.expert_intermediate_size,
                      c.shared_expert_intermediate_size, c.num_passes, m.attention_query_rank,
                      m.attention_output_groups, m.attention_group_rank, m.attention_window, m.hca_ratio, m.csa_ratio,
                      m.csa_top_k, m.csa_select_stride, m.indexer_heads, m.indexer_head_dim, m.expert_slots,
                      m.ngram_tables_per_order, m.ngram_value_dim, m.ngram_trits_per_byte})
    require(v > 0, where, "every size must be positive");
  require(m.ngram_rows_per_table > 0, where, "ngram_memory.rows_per_table must be positive");
  require(c.num_key_value_heads == 1, where, "Metis-1.7 attention has one kv head");
  require(c.num_attention_heads % m.attention_output_groups == 0, where,
          "num_attention_heads must be a multiple of attention_output_groups");
  require(m.attention_rope_dims % 2 == 0 && m.attention_rope_dims <= c.head_dim, where,
          "attention_rope_dims must be even and at most head_dim");
  require(c.mamba_n_groups == 1, where, "Metis-1.7's Mamba-3 runs one B/C group");
  require(c.mamba_intermediate() % c.mamba_head_dim == 0, where,
          "hidden_size * mamba_expand must be a multiple of mamba_head_dim");
  require(m.expert_slots >= c.num_experts_per_tok && m.expert_slots <= 16, where,
          "need num_experts_per_tok <= expert_slots <= 16");
  require(m.attention_window % m.csa_select_stride == 0 && m.attention_window % m.csa_ratio == 0 &&
              m.attention_window % 4 == 0,
          where, "attention_window must be a multiple of csa_select_stride and csa_ratio");
  require(static_cast<int>(m.ngram_hash_seeds.size()) == m.ngram_tables_per_order, where,
          "ngram_memory.hash_seeds needs one seed per table of an order");
  require(!m.ngram_orders.empty(), where, "ngram_memory.orders is empty");
  for (const int o : m.ngram_orders) require(o >= 1 && o <= 8, where, "an n-gram order must be 1 to 8");
  for (const int l : m.ngram_injection_layers)
    require(l >= 0 && l < c.num_hidden_layers, where, "an n-gram injection layer is outside the layer range");
  require(c.max_passes >= c.num_passes && c.num_passes >= 1, where, "need 1 <= num_passes <= max_passes");
  require(!c.eos_token_ids.empty(), where, "eos_token_id must name at least one token");
  return c;
}

}  // namespace

int Metis17Spec::ngram_history() const noexcept {
  int h = 0;
  for (const int o : ngram_orders) h = std::max(h, o - 1);
  return h;
}

bool MetisConfig::is_attention(int layer) const noexcept {
  return std::find(attention_layer_indices.begin(), attention_layer_indices.end(), layer) !=
         attention_layer_indices.end();
}

MetisConfig parse_config(std::string_view json_text, const std::string& where) {
  json j;
  try {
    j = json::parse(json_text);
  } catch (const json::exception& e) {
    throw std::runtime_error(where + ": not valid JSON (" + e.what() + ")");
  }
  require(j.is_object(), where, "the top level must be a JSON object");
  if (j.value("model_type", std::string()) == "metis17") return parse_metis17(j, where);

  MetisConfig c;
  c.vocab_size = required<int>(j, "vocab_size", where);
  c.hidden_size = required<int>(j, "hidden_size", where);
  c.num_hidden_layers = required<int>(j, "num_hidden_layers", where);
  c.attention_layer_indices = required<std::vector<int>>(j, "attention_layer_indices", where);
  c.num_attention_heads = required<int>(j, "num_attention_heads", where);
  c.num_key_value_heads = required<int>(j, "num_key_value_heads", where);
  c.head_dim = required<int>(j, "head_dim", where);
  c.attention_pass_lora_rank = required<int>(j, "attention_pass_lora_rank", where);

  c.mamba_d_state = required<int>(j, "mamba_d_state", where);
  c.mamba_d_conv = required<int>(j, "mamba_d_conv", where);
  c.mamba_expand = required<int>(j, "mamba_expand", where);
  c.mamba_head_dim = required<int>(j, "mamba_head_dim", where);
  c.mamba_n_groups = required<int>(j, "mamba_n_groups", where);
  c.mamba_chunk_size = required<int>(j, "mamba_chunk_size", where);
  c.mamba_norm_eps = required<float>(j, "mamba_norm_eps", where);

  c.n_streams = required<int>(j, "n_streams", where);
  c.mhc_pass_embedding_dim = required<int>(j, "mhc_pass_embedding_dim", where);
  c.mhc_sinkhorn_iterations = required<int>(j, "mhc_sinkhorn_iterations", where);

  c.latent_dim = required<int>(j, "latent_dim", where);
  c.n_routed_experts = required<int>(j, "n_routed_experts", where);
  c.num_experts_per_tok = required<int>(j, "num_experts_per_tok", where);
  c.min_routed_k = required<int>(j, "min_routed_k", where);
  c.max_routed_k = required<int>(j, "max_routed_k", where);
  c.expert_intermediate_size = required<int>(j, "expert_intermediate_size", where);
  c.shared_expert_intermediate_size = required<int>(j, "shared_expert_intermediate_size", where);
  c.route_feature_dim = required<int>(j, "route_feature_dim", where);

  c.memory_dim = required<int>(j, "memory_dim", where);
  c.num_passes = required<int>(j, "num_passes", where);
  c.max_passes = required<int>(j, "max_passes", where);
  c.continuation_logit_limit = required<float>(j, "continuation_logit_limit", where);

  c.rms_norm_eps = required<float>(j, "rms_norm_eps", where);
  c.tie_word_embeddings = required<bool>(j, "tie_word_embeddings", where);
  c.max_position_embeddings = optional_field<int>(j, "max_position_embeddings", 0, where);
  c.bos_token_id = optional_token(j, "bos_token_id", where);
  c.pad_token_id = optional_token(j, "pad_token_id", where);
  c.eos_token_ids = int_or_list(j, "eos_token_id", where);
  c.family = optional_field<std::string>(j, "family", "", where);
  c.model_type = optional_field<std::string>(j, "model_type", "", where);
  c.torch_dtype = optional_field<std::string>(j, "torch_dtype", "", where);

  // Checks that a wrong config would otherwise turn into a bad shape deep inside a kernel.
  for (const int v : {c.vocab_size, c.hidden_size, c.num_hidden_layers, c.num_attention_heads,
                      c.num_key_value_heads, c.head_dim, c.mamba_d_state, c.mamba_d_conv, c.mamba_expand,
                      c.mamba_head_dim, c.mamba_n_groups, c.n_streams, c.latent_dim, c.n_routed_experts,
                      c.num_experts_per_tok, c.expert_intermediate_size, c.memory_dim, c.num_passes})
    require(v > 0, where, "every size must be positive");
  require(c.num_attention_heads % c.num_key_value_heads == 0, where,
          "num_attention_heads must be a multiple of num_key_value_heads");
  require(c.mamba_intermediate() % c.mamba_head_dim == 0, where,
          "hidden_size * mamba_expand must be a multiple of mamba_head_dim");
  require(c.mamba_heads() % c.mamba_n_groups == 0, where,
          "the Mamba heads must divide evenly into mamba_n_groups");
  require(c.num_experts_per_tok <= c.n_routed_experts, where,
          "num_experts_per_tok cannot exceed n_routed_experts");
  require(c.min_routed_k >= 1 && c.min_routed_k <= c.max_routed_k, where,
          "need 1 <= min_routed_k <= max_routed_k");
  require(c.max_passes >= c.num_passes && c.num_passes >= 1, where, "need 1 <= num_passes <= max_passes");
  require(!c.eos_token_ids.empty(), where, "eos_token_id must name at least one token");
  for (const int layer : c.attention_layer_indices)
    require(layer >= 0 && layer < c.num_hidden_layers, where,
            "attention_layer_indices entry " + std::to_string(layer) + " is outside the layer range");
  return c;
}

void require_metis17_files(const std::string& model_dir, const MetisConfig& c) {
  if (!c.metis17) return;
  const std::filesystem::path dir(model_dir);
  const std::string tables = c.m17.ngram_file.empty() ? "ngram_memory.safetensors" : c.m17.ngram_file;
  const std::string ids = c.m17.ngram_canonical_ids.empty() ? "NGRAM_CANONICAL_IDS.uint32" : c.m17.ngram_canonical_ids;
  std::string missing;
  for (const std::string& f : {tables, ids})
    if (!std::filesystem::exists(dir / f)) missing += (missing.empty() ? "" : " and ") + f;
  if (!missing.empty())
    throw std::runtime_error(model_dir + " is an incomplete Metis-1.7 folder: it has no " + missing +
                             ", which hold the n-gram memory the model reads at every token. Download the model "
                             "again (dromos pull fetches every file it needs).");
}

MetisConfig load_config(const std::string& model_dir) {
  const std::filesystem::path path = std::filesystem::path(model_dir) / "config.json";
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  std::ostringstream text;
  text << in.rdbuf();
  MetisConfig c = parse_config(text.str(), path.string());
  require_metis17_files(model_dir, c);
  return c;
}

}  // namespace lx
