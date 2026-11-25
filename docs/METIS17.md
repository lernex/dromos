# Metis-1.7 in Dromos

Metis-1.7 is a different model from 1.6, not a new checkpoint of it. This page is the contract between a release
folder and the engine: the files Dromos reads, the `config.json` it expects, and the tensor names it maps. A folder
that follows it loads with `dromos run DIR`; nothing in it may name the trainer's internal codenames.

## The folder

| File | Needed | What it is |
|---|---|---|
| `config.json` | yes | the schema below (`model_type` `metis17`) |
| `model.safetensors` (or `model-*.safetensors` + `model.safetensors.index.json`) | yes | the neural weights |
| `ngram_memory.safetensors` | yes | the ternary n-gram tables (format below) |
| `NGRAM_CANONICAL_IDS.uint32` | yes | 131072 little-endian uint32: the canonical id of every token id |
| `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `special_tokens_map.json`, `chat_template.jinja` | yes for chat | metis-chat/v2 |
| `README.md`, `LICENSE` | no | |

`dromos pull` downloads exactly these names (engine/core/hub.cpp, `needed_file`): `config.json`,
`generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`,
`chat_template.jinja`, `added_tokens.json`, `model.safetensors.index.json`, `LICENSE`, `README.md`, every
`model*.safetensors`, `ngram_memory.safetensors` and `NGRAM_CANONICAL_IDS.uint32`. The canonical-id manifest
(`NGRAM_CANONICAL_IDS.json`) is not read.

## config.json

Flat, as Hugging Face configs are, with the n-gram memory as one nested object. Every field below is required unless
it says otherwise. `tools/m17_config.py MANIFEST.yaml config.json` writes it from the training manifest.

```json
{
  "architectures": ["Metis17ForCausalLM"],
  "model_type": "metis17",
  "family": "metis-1.7",
  "torch_dtype": "bfloat16",
  "vocab_size": 131072,
  "hidden_size": 1536,
  "num_hidden_layers": 24,
  "layer_types": ["mamba3", "mamba3", "mamba3", "hca", "mamba3", "mamba3", "mamba3", "csa", "... 24 entries"],
  "num_passes": 2,
  "max_passes": 2,
  "rms_norm_eps": 1e-6,
  "tie_word_embeddings": false,
  "max_position_embeddings": 1048576,
  "bos_token_id": null,
  "pad_token_id": 1,
  "eos_token_id": [11, 0],

  "mamba_expand": 2,
  "mamba_d_state": 128,
  "mamba_head_dim": 64,
  "mamba_n_groups": 1,
  "mamba_rope_fraction": 0.5,
  "mamba_chunk_size": 64,
  "mamba_norm_eps": 1e-5,

  "num_attention_heads": 16,
  "num_key_value_heads": 1,
  "head_dim": 256,
  "attention_query_rank": 512,
  "attention_output_groups": 4,
  "attention_group_rank": 512,
  "attention_rope_dims": 64,
  "rope_theta": 100000.0,
  "rope_base_context": 4096,
  "attention_window": 128,
  "hca_ratio": 128,
  "csa_ratio": 4,
  "csa_top_k": 512,
  "csa_select_stride": 16,
  "csa_compressed_horizon": 128,
  "indexer_heads": 16,
  "indexer_head_dim": 64,

  "n_streams": 4,
  "mhc_sinkhorn_iterations": 20,
  "mhc_dynamic": true,
  "residual_scale": 0.5,
  "loom_highway": true,

  "latent_dim": 512,
  "n_routed_experts": 320,
  "num_experts_per_tok": 8,
  "expert_slots": 16,
  "expert_intermediate_size": 896,
  "shared_expert_intermediate_size": 1280,

  "ngram_memory": {
    "file": "ngram_memory.safetensors",
    "canonical_ids": "NGRAM_CANONICAL_IDS.uint32",
    "format": "ternary",
    "orders": [2, 3],
    "tables_per_order": 8,
    "rows_per_table": 48828125,
    "value_dim": 64,
    "hash_seeds": [2654435761, 2246822519, 3266489917, 668265263, 374761393, 3550635117, 4251991749, 3043081225],
    "hash_multiplier": 1000003,
    "injection_layers": [2, 6],
    "trits_per_byte": 5
  }
}
```

Optional: `max_passes` (defaults to `num_passes`), `max_position_embeddings`, `family`, `torch_dtype`,
`mamba_chunk_size` (64), `mhc_dynamic` (must be true), and in `ngram_memory` `file`, `canonical_ids`, `format`
(must be `ternary`) and `trits_per_byte` (5).

## What the fields mean

- **Layers.** `layer_types[i]` is the mixer of layer i in both passes: `mamba3` (Mamba-3 SISO), `hca` (one
  compressed key per `hca_ratio` tokens) or `csa` (one per `csa_ratio`, two overlapping pooling series). Every layer
  has a second set of mixer weights for the second pass (`pass_mixer`) and its own four hyper-connections
  (`mixer_connection`, `moe_connection`, `pass_mixer_connection`, `pass_moe_connection`); the MoE weights are shared
  by both passes except the router (`router` in pass 0, `pass_router` in pass 1).
- **Attention.** Multi-query with one 256-wide kv vector that is both key and value; queries through a
  `attention_query_rank` bottleneck; partial RoPE (`rope_theta`, rotate-halves) on the trailing `attention_rope_dims`
  of each head, YaRN past `rope_base_context`; a sliding window of `attention_window` exact keys plus the compressed
  keys plus a learned sink logit per head, all in one softmax. Within `rope_base_context`, a CSA query sees the
  `csa_compressed_horizon` compressed blocks that end at its window's end; past it, the `csa_top_k` blocks an indexer
  (`indexer_heads` x `indexer_head_dim`) picks for each group of `csa_select_stride` tokens.
- **Hyper-connections.** `n_streams` residual streams; each connection computes per token a Sinkhorn-balanced
  stream mix (`mhc_sinkhorn_iterations`), read weights and write weights from the RMS-normalized streams. Every write
  scales its update by `residual_scale`.
- **Cross-pass highway** (`loom_highway`). Pass 1's layer i adds tanh(`loom_highway_gate[i, 0]`) times pass 0's
  streams after layer i; the final state adds tanh(`loom_highway_gate[23, 1]`) times pass 0's mean output.
- **MoE.** Routed experts run on a `latent_dim` latent. Pass 0 takes the top `num_experts_per_tok` of
  `n_routed_experts` (sigmoid scores plus `selection_bias`); pass 1 takes `expert_slots` slots by sigmoid plus
  `pass_selection_bias`, and a slot whose margin over the null logit (router output `n_routed_experts`) is at most
  `null_bias[1]` is null: it computes nothing and its share of the gate mass goes to no expert.
- **N-gram memory.** For each order o in `orders` and table h < `tables_per_order`, a token's row is
  `key = seed_h mod R; for each of the o canonical ids ending at the token, oldest first: key = (key * (hash_multiplier +
  2h) + id + 1) mod R` with R = `rows_per_table`; positions with fewer than o - 1 earlier tokens read zeros. The 16 rows
  (64 values each) are concatenated, projected by `ngram_memory.w_k` and `w_v`, and gated into the mixer input of each
  layer in `injection_layers`, in both passes.

## ngram_memory.safetensors

For each table `o{order}_h{h}` (orders as above, h from 0): `ngram_memory.tables.o2_h0.embedding.weight.trits`, U8
`[rows * value_dim / trits_per_byte]`, and `...weight.scales`, BF16 `[rows, 1]`. Value j of row r is trit t at stream
position p = r * value_dim + j: byte p / 5, digit p mod 5 (powers 1, 3, 9, 27, 81), and the value is (t - 1) times the
row's scale.

Dromos never puts this file on the GPU. It is memory-mapped read-only, rows are decoded on the CPU for exactly the
tokens a step needs, and only the 2 KB of decoded values per token cross to the device. See "Where the n-gram
memory lives" below.

## Tensor names (model.safetensors)

Dromos reads these; anything else in the file (a vision tower, a drafter) is ignored.

| Tensor | Shape | Notes |
|---|---|---|
| `embed_tokens.weight` | [V, D] | gather table |
| `lm_head.weight` | [V, D] | untied head |
| `final_norm.weight` | [2, D] | one gain per pass, the last pass's is used |
| `loom_highway_gate` | [L, 2, D] | |
| `layers.N.{mixer_norm,moe_norm}.weight` | [2, D] | per pass |
| `layers.N.{mixer,moe,pass_mixer,pass_moe}_connection.{controller.weight,controller.bias,base_logits,gate_scalars}` | [24, 4D], [24], [24], [3] | |
| `layers.N.{mixer,pass_mixer}.{zx_proj,dt_proj,out_proj}.weight`, `B_bias`, `C_bias`, `D`, `dt_bias`, `{B,C,gate}_norm.weight` | | Mamba-3 layers |
| `layers.N.{mixer,pass_mixer}.{q_down,window_kv,compress_proj,out_proj}.weight`, `q_up`, `out_group`, `q_norm`, `q_head_norm`, `kv_norm`, `compress_pos_bias`, `sink` | | HCA and CSA layers |
| `layers.N.{mixer,pass_mixer}.{indexer_kv_proj,indexer_q_proj,indexer_head_weights}.weight`, `indexer_norm.weight`, `indexer_pos_bias` | | CSA layers |
| `layers.N.moe.{router,pass_router}.weight` | [E + 1, D] F32 | the last row is the null logit |
| `layers.N.moe.{selection_bias,pass_selection_bias}`, `null_bias` | [E], [2] F32 | |
| `layers.N.moe.{latent_down,latent_up}.weight`, `latent_norm.weight` | | |
| `layers.N.moe.shared_expert.{gate_up,down}.weight` | [2Is, D], [D, Is] | |
| `layers.N.moe.local_experts.{gate_up,down}` | [E, 2I, Lat], [E, Lat, I] | |
| `ngram_memory.{w_k,w_v}.weight`, `ngram_memory.{query_norms,key_norms}` | [D, 1024], [2, D] | |

Quantized folders keep these names and add the 1.6 conventions: an FP8 projection is `F8_E4M3` with an F32
`weight_scale` per row; an NVFP4 one is packed `U8` with an `F8_E4M3` `weight_scale` per 16 inputs and an F32
`weight_scale_2` (one per expert for a stack).
