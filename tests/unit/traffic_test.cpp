// The decode traffic's expert union: the measured union where a run measured the stream count, the uniform-routing
// expectation everywhere else, and the modelled expectation always (what the model counts from the config).
#include "model/traffic.h"

#include <map>
#include <string>

#include "doctest.h"

using namespace lx;

namespace {

// One routed expert item in layer 3 of a four-layer model: two passes, 1000 bytes per expert, Logos's 192 experts, top 4.
DecodeTraffic one_expert_item() {
  DecodeTraffic t;
  t.context = 0;
  t.top_k = 4;
  t.experts = 192;
  TrafficItem e;
  e.name = "routed experts gate_up";
  e.group = "moe";
  e.layer = 3;
  e.scope = Scope::Expert;
  e.count = 2;
  e.data = 1000;
  t.items.push_back(e);
  return t;
}

}  // namespace

TEST_CASE("the expert union is the uniform expectation until a run measures the stream count") {
  const DecodeTraffic t = one_expert_item();
  const TrafficItem& e = t.items.front();
  CHECK(t.expected_experts(1) == doctest::Approx(4.0));
  CHECK(t.step_bytes(32) == doctest::Approx(2 * t.expected_experts(32) * 1000));
  CHECK(t.item_bytes(e, 32) == doctest::Approx(2 * t.expected_experts(32) * 1000));
}

TEST_CASE("a measured union replaces the expectation at its stream count, layer by layer") {
  DecodeTraffic t = one_expert_item();
  const TrafficItem& e = t.items.front();
  const double uniform32 = t.expected_experts(32);
  t.measured[32] = std::vector<double>{0, 0, 0, 40};  // layer 3 touched 40 experts over its passes and steps
  CHECK(t.experts_read(e, 32) == doctest::Approx(40.0));
  CHECK(t.step_bytes(32) == doctest::Approx(2 * 40 * 1000));
  CHECK(t.item_bytes(e, 32) == doctest::Approx(2 * 40 * 1000));
  // the modelled count is the uniform expectation, whatever was measured
  CHECK(t.step_bytes(32, true) == doctest::Approx(2 * uniform32 * 1000));
  CHECK(t.experts_read(e, 32, true) == doctest::Approx(uniform32));
  // another stream count has no measurement and reads the expectation
  CHECK(t.step_bytes(8) == doctest::Approx(2 * t.expected_experts(8) * 1000));
}

namespace {

// Metis-1.7's published config (docs/METIS17.md): 24 layers, an HCA layer and a CSA layer every eight from 3 and 7,
// two passes, 320 experts with top 8.
const MetisConfig& metis17() {
  static const MetisConfig c = parse_config(R"({
    "model_type": "metis17", "vocab_size": 131072, "hidden_size": 1536, "num_hidden_layers": 24,
    "layer_types": ["mamba3", "mamba3", "mamba3", "hca", "mamba3", "mamba3", "mamba3", "csa",
                    "mamba3", "mamba3", "mamba3", "hca", "mamba3", "mamba3", "mamba3", "csa",
                    "mamba3", "mamba3", "mamba3", "hca", "mamba3", "mamba3", "mamba3", "csa"],
    "num_passes": 2, "max_passes": 2, "rms_norm_eps": 1e-06, "tie_word_embeddings": false,
    "max_position_embeddings": 1048576, "pad_token_id": 1, "eos_token_id": [11, 0],
    "mamba_expand": 2, "mamba_d_state": 128, "mamba_head_dim": 64, "mamba_n_groups": 1, "mamba_rope_fraction": 0.5,
    "mamba_chunk_size": 64, "mamba_norm_eps": 1e-05, "num_attention_heads": 16, "num_key_value_heads": 1,
    "head_dim": 256, "attention_query_rank": 512, "attention_output_groups": 4, "attention_group_rank": 512,
    "attention_rope_dims": 64, "rope_theta": 100000.0, "rope_base_context": 4096, "attention_window": 128,
    "hca_ratio": 128, "csa_ratio": 4, "csa_top_k": 512, "csa_select_stride": 16, "csa_compressed_horizon": 128,
    "indexer_heads": 16, "indexer_head_dim": 64, "n_streams": 4, "mhc_sinkhorn_iterations": 20, "mhc_dynamic": true,
    "residual_scale": 0.5, "loom_highway": true, "latent_dim": 512, "n_routed_experts": 320,
    "num_experts_per_tok": 8, "expert_slots": 16, "expert_intermediate_size": 896,
    "shared_expert_intermediate_size": 1280,
    "ngram_memory": {"orders": [2, 3], "tables_per_order": 8, "rows_per_table": 48828125, "value_dim": 64,
                     "hash_seeds": [2654435761, 2246822519, 3266489917, 668265263, 374761393, 3550635117,
                                    4251991749, 3043081225],
                     "hash_multiplier": 1000003, "injection_layers": [2, 6], "trits_per_byte": 5}})",
                                            "metis17 test config");
  return c;
}

double named(const DecodeTraffic& t, const std::string& name, int streams) {
  double b = 0;
  for (const TrafficItem& it : t.items)
    if (it.name == name) b += t.item_bytes(it, streams);
  return b;
}

}  // namespace

TEST_CASE("Metis-1.7's count reads each pass's Mamba-3 state per stream and its own projections") {
  const DecodeTraffic t = config_decode_traffic(metis17(), LX_W_FP8, false, 512);
  // 18 Mamba-3 layers, two passes: 48 heads of angles (32), state (64 x 128), B (128) and x (64), f32, read and written
  const double state = 18.0 * 2 * 2 * 4 * 48 * (32 + 64 * 128 + 128 + 64);
  CHECK(named(t, "Mamba-3 state", 1) == doctest::Approx(state));
  CHECK(named(t, "Mamba-3 state", 32) == doctest::Approx(32 * state));
  // the routers are bf16 copies in every format, one a pass; FP8 holds the zx projection in FP8
  for (const TrafficItem& it : t.items) {
    if (it.name == "router (bf16)") CHECK(it.format == LX_W_BF16);
    if (it.name == "Mamba-3 zx_proj") CHECK(it.format == LX_W_FP8);
  }
  CHECK(named(t, "router (bf16)", 1) == doctest::Approx(24.0 * 2 * 321 * 1536 * 2));
  // the expert stacks read top 8 a pass at one stream: 16 picks of gate_up [1792, 512] and down [512, 896] a layer
  CHECK(named(t, "routed experts gate_up", 1) == doctest::Approx(24.0 * 16 * (1792.0 * 512 + 4 * 1792)));
  // CSA's indexer query is read only past the base context
  CHECK(named(t, "CSA indexer_q_proj", 1) == 0);
  CHECK(named(config_decode_traffic(metis17(), LX_W_FP8, false, 8192), "CSA indexer_q_proj", 1) > 0);
  // about 1.9 GB a token in FP8 at one stream, nearly all of it the weights
  CHECK(t.bytes_per_token() > 1.5e9);
  CHECK(t.bytes_per_token() < 3.0e9);
}

TEST_CASE("a folder's own formats replace the recipe's in the config's count") {
  // The NVFP4 folder holds the attention layers' out_proj in FP8, where the recipe has it BF16.
  const DecodeTraffic recipe = config_decode_traffic(metis17(), LX_W_NVFP4, false, 512);
  std::map<std::string, lx_wtype> held;
  for (const int l : {3, 7, 11, 15, 19, 23})
    for (const char* mixer : {"mixer", "pass_mixer"}) held["layers." + std::to_string(l) + "." + mixer + ".out_proj"] = LX_W_FP8;
  const DecodeTraffic folder = config_decode_traffic(metis17(), LX_W_NVFP4, false, 512, nullptr, &held);
  CHECK(named(recipe, "attention out_proj", 1) == doctest::Approx(12.0 * 1536 * 2048 * 2));
  CHECK(named(folder, "attention out_proj", 1) == doctest::Approx(12.0 * (1536 * 2048 + 4 * 1536)));
  // every other projection keeps the recipe's format
  CHECK(named(folder, "Mamba-3 out_proj", 1) == doctest::Approx(named(recipe, "Mamba-3 out_proj", 1)));
  CHECK(folder.bytes_per_token() - recipe.bytes_per_token() ==
        doctest::Approx(named(folder, "attention out_proj", 1) - named(recipe, "attention out_proj", 1)));
}
