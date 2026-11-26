// A Metis-1.7 folder without its n-gram files is refused when its config is read, naming what is missing.
#include <filesystem>
#include <fstream>
#include <string>

#include "core/config.h"
#include "doctest.h"

namespace {

namespace fs = std::filesystem;

// A Metis-1.7 config.json (docs/METIS17.md), cut to 8 layers and 64 experts.
const char* kConfig = R"({
  "architectures": ["Metis17ForCausalLM"], "model_type": "metis17", "vocab_size": 131072, "hidden_size": 1536,
  "num_hidden_layers": 8, "layer_types": ["mamba3", "mamba3", "mamba3", "hca", "mamba3", "mamba3", "mamba3", "csa"],
  "num_passes": 2, "rms_norm_eps": 1e-06, "tie_word_embeddings": false, "max_position_embeddings": 1048576,
  "bos_token_id": null, "pad_token_id": 1, "eos_token_id": [11, 0],
  "mamba_expand": 2, "mamba_d_state": 128, "mamba_head_dim": 64, "mamba_n_groups": 1, "mamba_rope_fraction": 0.5,
  "mamba_chunk_size": 64, "mamba_norm_eps": 1e-05, "num_attention_heads": 16, "num_key_value_heads": 1, "head_dim": 256,
  "attention_query_rank": 512, "attention_output_groups": 4, "attention_group_rank": 512, "attention_rope_dims": 64,
  "rope_theta": 100000.0, "rope_base_context": 4096, "attention_window": 128, "hca_ratio": 128, "csa_ratio": 4,
  "csa_top_k": 512, "csa_select_stride": 16, "csa_compressed_horizon": 128, "indexer_heads": 16, "indexer_head_dim": 64,
  "n_streams": 4, "mhc_sinkhorn_iterations": 20, "mhc_dynamic": true, "residual_scale": 0.5, "loom_highway": true,
  "latent_dim": 512, "n_routed_experts": 64, "num_experts_per_tok": 8, "expert_slots": 16,
  "expert_intermediate_size": 896, "shared_expert_intermediate_size": 1280,
  "ngram_memory": {"file": "ngram_memory.safetensors", "canonical_ids": "NGRAM_CANONICAL_IDS.uint32",
    "format": "ternary", "orders": [2, 3], "tables_per_order": 8, "rows_per_table": 4095, "value_dim": 64,
    "hash_seeds": [2654435761, 2246822519, 3266489917, 668265263, 374761393, 3550635117, 4251991749, 3043081225],
    "hash_multiplier": 1000003, "injection_layers": [2, 6], "trits_per_byte": 5}
})";

std::string refusal(const fs::path& dir) {
  try {
    lx::load_config(dir.string());
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST_CASE("a Metis-1.7 folder without its n-gram files is refused, naming them") {
  const fs::path dir = fs::temp_directory_path() / "lx_metis17_folder_test";
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << kConfig;
  const std::string both = refusal(dir);
  CHECK(both.find("ngram_memory.safetensors and NGRAM_CANONICAL_IDS.uint32") != std::string::npos);
  CHECK(both.find("Download the model again") != std::string::npos);
  std::ofstream(dir / "NGRAM_CANONICAL_IDS.uint32") << "x";
  const std::string one = refusal(dir);
  CHECK(one.find("no ngram_memory.safetensors,") != std::string::npos);
  std::ofstream(dir / "ngram_memory.safetensors") << "x";
  CHECK(refusal(dir).empty());
  fs::remove_all(dir);
}
