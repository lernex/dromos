// The Metis config.json, typed. Read once at load; everything after it works from these fields.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lx {

// Metis-1.7 (model_type "metis17"), docs/METIS17.md. Every layer runs a Mamba-3 SISO mixer or a compressed attention
// mixer (HCA: one key per 128 tokens; CSA: one per 4, top-k selected by an indexer past the base context), each pass
// with its own mixers and hyper-connections; the latent MoE (320 experts, top-8 in pass 0, up to 16 slots with null
// slots in pass 1) is shared by the passes. A 16-table ternary n-gram memory feeds two layers from host memory.
struct Metis17Spec {
  enum Kind : int { kMamba3 = 0, kHca = 1, kCsa = 2 };
  std::vector<int> layer_kinds;  // one Kind per layer

  // Mamba-3 SISO
  int mamba_expand = 0, mamba_d_state = 0, mamba_head_dim = 0, mamba_n_groups = 0, mamba_chunk_size = 0;
  float mamba_rope_fraction = 0;
  float mamba_norm_eps = 0;  // the B/C norms and the gate norm

  // Compressed attention (HCA and CSA): MQA, one kv head that is both key and value, a low-rank query, an output
  // in groups of heads, partial RoPE on the trailing rope_dims of each head
  int attention_query_rank = 0, attention_output_groups = 0, attention_group_rank = 0, attention_rope_dims = 0;
  float rope_theta = 0;
  int rope_base_context = 0;  // YaRN from here on
  int attention_window = 0;   // the sliding window of exact keys
  int hca_ratio = 0, csa_ratio = 0;
  int csa_top_k = 0, csa_select_stride = 0;
  int csa_compressed_horizon = 0;  // within the base context, CSA sees this many blocks ending at its window's end
  int indexer_heads = 0, indexer_head_dim = 0;

  // Hyper-connections (token-dynamic), the residual scale of every write, and the cross-pass highway
  int mhc_sinkhorn_iterations = 0;
  float residual_scale = 0;
  bool loom_highway = false;

  // Latent MoE
  int expert_slots = 0;  // the slots of pass 1, where a slot may be null

  // N-gram memory
  std::string ngram_file, ngram_canonical_ids;
  std::vector<int> ngram_orders;
  int ngram_tables_per_order = 0;
  int64_t ngram_rows_per_table = 0;
  int ngram_value_dim = 0;
  std::vector<uint32_t> ngram_hash_seeds;  // one per table of an order
  uint32_t ngram_hash_multiplier = 0;      // table h of an order multiplies by this + 2 h
  std::vector<int> ngram_injection_layers;
  int ngram_trits_per_byte = 0;

  int ngram_tables() const noexcept { return static_cast<int>(ngram_orders.size()) * ngram_tables_per_order; }
  int ngram_width() const noexcept { return ngram_tables() * ngram_value_dim; }
  int ngram_history() const noexcept;  // the canonical ids before a token its keys read (max order - 1)
};

struct MetisConfig {
  // Trunk
  int vocab_size = 0;
  int hidden_size = 0;
  int num_hidden_layers = 0;
  std::vector<int> attention_layer_indices;  // the layers that are GQA attention; the rest are Mamba-2

  // Attention (no positional encoding; a LoRA per pass on the QKV projection)
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  int attention_pass_lora_rank = 0;

  // Mamba-2
  int mamba_d_state = 0;
  int mamba_d_conv = 0;
  int mamba_expand = 0;     // intermediate = hidden_size * mamba_expand
  int mamba_head_dim = 0;
  int mamba_n_groups = 0;
  int mamba_chunk_size = 0;
  float mamba_norm_eps = 0;

  // Hyper-connections: S residual streams mixed by Sinkhorn-balanced matrices
  int n_streams = 0;
  int mhc_pass_embedding_dim = 0;
  int mhc_sinkhorn_iterations = 0;

  // Latent mixture of experts
  int latent_dim = 0;
  int n_routed_experts = 0;
  int num_experts_per_tok = 0;
  int min_routed_k = 0;
  int max_routed_k = 0;
  int expert_intermediate_size = 0;
  int shared_expert_intermediate_size = 0;
  int route_feature_dim = 0;

  // Depth memory and the continuation head
  int memory_dim = 0;
  int num_passes = 0;
  int max_passes = 0;
  float continuation_logit_limit = 0;

  // Norms, embeddings and generation
  float rms_norm_eps = 0;
  bool tie_word_embeddings = false;
  int max_position_embeddings = 0;  // informational: the model has no positional encoding
  std::optional<int> bos_token_id;
  std::optional<int> pad_token_id;
  std::vector<int> eos_token_ids;  // config.json allows one id or a list
  std::string family;
  std::string model_type;
  std::string torch_dtype;

  // Metis-1.7: set for model_type "metis17", whose config.json has none of the 1.6 fields above but the shared ones
  // (vocab_size, hidden_size, num_hidden_layers, attention_layer_indices, num_attention_heads, num_key_value_heads,
  // head_dim, n_streams, latent_dim, n_routed_experts, num_experts_per_tok, expert_intermediate_size,
  // shared_expert_intermediate_size, num_passes, max_passes, rms_norm_eps, tie_word_embeddings and the tokens).
  bool metis17 = false;
  Metis17Spec m17;

  // Derived
  int mamba_intermediate() const noexcept { return hidden_size * mamba_expand; }
  int mamba_heads() const noexcept { return mamba_intermediate() / mamba_head_dim; }
  bool is_attention(int layer) const noexcept;
};

// Reads MODEL_DIR/config.json. Throws std::runtime_error naming the file and the field on any
// missing, mistyped or inconsistent value.
MetisConfig load_config(const std::string& model_dir);

// A Metis-1.7 folder must hold its n-gram tables and canonical ids beside the weights: throws naming the missing files
// and saying to download again. load_config checks it, so an incomplete folder is refused before anything loads.
void require_metis17_files(const std::string& model_dir, const MetisConfig& config);

// The same from JSON text; `where` names the source in error messages.
MetisConfig parse_config(std::string_view json_text, const std::string& where);

}  // namespace lx
