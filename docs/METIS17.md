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

## Past the base context

This is the contract the engine and `tools/m17_ref.py` follow beyond `rope_base_context` (4,096) positions, read from
the reference's cached path, the one its generation runs (a prompt prefilled in chunks, then one token per step).
Where the reference decides for a whole batch (its longest row), the engine decides per sequence: the reference at
batch one.

**A step's end sets the rope.** A step feeds a sequence the positions [start, end). The rotary tables are those of
a sequence `len` long: inverse frequencies inv_i = rope_theta^(-2i/64) for i < 32 and their ramps
ramp_i = clamp((4096 / (2 pi / inv_i) - 1) / 31, 0, 1); within 4,096 plain RoPE, past it (YaRN) s = len / 4096,
f_i = (1 - ramp_i) inv_i / s + ramp_i inv_i, and cos and sin scaled by 1 + 0.1 ln s. In a step, the queries and
the window keys take len = end (the cache keeps the window keys unroped, so every step ropes them again); the
compressed blocks of both kinds and CSA's index keys take len = ceil(end / ratio), at their block number. So CSA's
blocks stretch past 16,384 tokens and HCA's only past 524,288, and a step's result past 4,096 depends on where
the steps end: a prompt prefilled in chunks of 1,024 and the same prompt in chunks of 2,048 differ there (the
reference's own rollout prefills 2,048 at a time). Compare an engine with a reference made in the same chunks.

**Which blocks a query sees.** HCA: every block b < p / 128. CSA in a step that ends within 4,096 positions: the
horizon, p / 4 > b >= 32 (p / 128 + 1) - `csa_compressed_horizon` (128). CSA in a step that ends past it, every
token of the step whatever its own position: tokens go in selection groups of `csa_select_stride` (16) positions,
and the group of p starts at e = 16 (p / 16), its entry. The group sees the blocks complete before e, b < e / 4 (a
block that completes inside the group waits for the next group; the window covers those tokens). When there are
at most `csa_top_k` (512) of them, all of them; otherwise the 512 the indexer scores highest for the entry, a tie
going to the later block (scores are sums of ReLUs, so blocks the indexer has no use for tie at exactly 0, and
those ties fill most selections' tail). The window and the selected blocks may overlap; both are attended.
Every token of a group in a step shares the group's choice, and a group whose tokens span two steps (always, in
decode) is chosen again in each, with that step's rope: the reference reuses a choice only within the base context.

**The indexer.** For the entry token, with x the mixer's input and q_lat its normalized query latent:
`iq = indexer_q_proj(q_lat)` (16 heads of 64, bf16) and `w = softplus(indexer_head_weights(x))` (16, from the bf16
logits). Each query head is roped over all 64 of its dims at e (pairs i, i + 32, the attention's frequencies) with
len = end, cos and sin rounded to bf16, the result rounded to bf16. The index key of block b pools the
`indexer_kv_proj` rows as the compressed keys pool theirs (two series of 4 positions, the second 2 earlier with zero
rows before position 0; in each 128-column half the score is the first 64 columns plus `indexer_pos_bias`, the value
the next 64), takes the mean of the two series, RMS-normalizes it with `indexer_norm`, and is roped over all 64 dims
at b with len = ceil(end / 4) in bf16 arithmetic (cos, sin, every product and every sum rounded to bf16).

    score(b) = sum over heads h of relu((iq_h . k_b) * w_h / 8)

**What a slot keeps.** The blocks' and index keys' pooled values, unroped (the rope changes with every end), and the
indexer query row of the slot's last group entry, since the next step's first tokens may still belong to that group.
That is 160 bytes a position per CSA layer and pass (a 256-wide block key and a 64-wide index key per 4 positions,
bf16) and 4 per HCA layer and pass (one 256-wide block per 128); for the 24 layers and two passes of Metis-1.7, 984
bytes a position (the plan rounds HCA's up and counts 990), 32 MB for 32,768 tokens, plus 25 KB a slot for the six
entry rows (1,040 floats each).

## ngram_memory.safetensors

For each table `o{order}_h{h}` (orders as above, h from 0): `ngram_memory.tables.o2_h0.embedding.weight.trits`, U8
`[rows * value_dim / trits_per_byte]`, and `...weight.scales`, BF16 `[rows, 1]`. Value j of row r is trit t at stream
position p = r * value_dim + j: byte p / 5, digit p mod 5 (powers 1, 3, 9, 27, 81), and the value is (t - 1) times the
row's scale.

Dromos never puts this file on the GPU. It is memory-mapped read-only, rows are decoded on the CPU for exactly the
tokens a step needs, and only the 2 KB of decoded values per token cross to the device. See "Where the n-gram
memory lives" below.

## Tensor names (model.safetensors)

Dromos reads these; anything else in the file (a drafter) is ignored.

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
| `layers.N.moe.{router,pass_router}.weight` | [E + 1, D] F32 | the last row is the null logit; held in bf16 (the reference multiplies in bf16) |
| `layers.N.moe.{selection_bias,pass_selection_bias}`, `null_bias` | [E], [2] F32 | |
| `layers.N.moe.{latent_down,latent_up}.weight`, `latent_norm.weight` | | |
| `layers.N.moe.shared_expert.{gate_up,down}.weight` | [2Is, D], [D, Is] | |
| `layers.N.moe.local_experts.{gate_up,down}` | [E, 2I, Lat], [E, Lat, I] | |
| `ngram_memory.{w_k,w_v}.weight`, `ngram_memory.{query_norms,key_norms}` | [D, 1024], [2, D] | |
| `layers.N.moe.{vision_selection_bias,pass_vision_selection_bias}` | [E] F32 | optional: the routing bias of image rows (see "Images") |
| `vision_tower.embeddings.{patch_embedding.weight,patch_embedding.bias,position_embedding.weight}` | [1152, 768], [1152], [256, 1152] | optional, BF16: the tower |
| `vision_tower.encoder.layers.N.{layer_norm1,layer_norm2}.{weight,bias}`, `self_attn.{q,k,v,out}_proj.{weight,bias}`, `mlp.{fc1,fc2}.{weight,bias}` | | 27 layers, BF16 |
| `vision_tower.post_layernorm.{weight,bias}`, `vision_projector.{fc1,fc2}.{weight,bias}` | [1152], [1536, 4608], [1536, 1536] | BF16 |

Quantized folders keep these names and add the 1.6 conventions: an FP8 projection is `F8_E4M3` with an F32
`weight_scale` per row; an NVFP4 one is packed `U8` with an `F8_E4M3` `weight_scale` per 16 inputs and an F32
`weight_scale_2` (one per expert for a stack).

## Where the n-gram memory lives

On every backend the tables stay where the file is: memory-mapped read-only on the host (`MADV_RANDOM`), never copied
into device memory and never wrapped in a GPU buffer (on Metal, outside the working set). The CPU decodes exactly the
rows a step needs into a small staging buffer (`max_tokens` x 1024 bf16, 1 MB at a 512-token step), and only that
buffer reaches the device, where `ngram_memory.w_k` and `w_v` project it.

- **CUDA.** A step runs in two launches. The first is the embedding and pass 0's layers before the first injection
  layer (0 and 1). While the GPU runs it, the host computes every token's 16 rows, asks the kernel for all of their
  pages at once (`MADV_WILLNEED`), decodes them, and copies the buffer across. The second launch is everything after.
  Decode starts the next token's gather as soon as the token is sampled, so it overlaps layers 0 and 1.
- **CPU.** The same gather, on the same threads as the model; "the device" is host memory.
- **Metal.** As on CUDA: the staging buffer is the only n-gram data the GPU sees, and the mapped file stays out of
  Metal's working set.
- **Cold disks.** The gather advises the kernel of every page a step touches before it reads any of them, so a cold
  SSD sees one batch of reads in flight rather than one fault at a time. On Linux the advice is `MADV_WILLNEED`, which
  queues the reads and returns. macOS serves `MADV_WILLNEED` by reading the range inside the call, one page after
  another, so there the advice is `fcntl(F_RDADVISE)` on a descriptor of the file, which queues the reads into the
  same unified buffer cache the mapping reads. A 65,536-row direct-mapped cache keeps the decoded rows that decode
  keeps reading.
- **Threads.** A step with 64 or more rows to read (four tokens' worth) splits them over up to 8 threads besides the
  caller, by cache line: a thread owns the lines its rows fall in, so every gather, decode or prefill, reads and fills
  the cache without a lock, and each thread advises the kernel of its rows before it decodes any. Until 0.2.0 a step
  of more than 16 tokens took a prefill path instead: every row's advice on the calling thread first, then the decode
  in chunks of 16 tokens past the cache.
- **Read-ahead.** While the device runs a prompt's step, the engine hands the model the prompt's next chunk
  (`Model::read_ahead`), and a thread of the n-gram memory advises the kernel of that chunk's pages, so a long cold
  prompt reads its rows behind the step before instead of in front of its own. Decode has nothing to read ahead: the
  next token's rows depend on the token being sampled.

`dromos ngram MODEL_DIR [PROMPTS_JSON] [TOKENS]` measures the gather on a machine (cold by dropping the file's pages:
`posix_fadvise` on Linux, `msync(MS_INVALIDATE)` on macOS, neither needing privileges). These are on the RTX 5070 Ti
server (Patriot P400L NVMe, DRAM-less), with random token ids, which is the worst case: real text repeats its n-grams.

| state | decode, one token (p50 / mean / p99) | prefill, per token in a 512-token gather |
|---|---|---|
| cold NVMe (page cache dropped) | 422 us / 1.6 ms / 8.2 ms | 514 us |
| warm RAM (page cache) | 31 us / 33 us / 51 us | 15 us |
| decoded-row cache | 17 us / 17 us / 19 us | |

Warm, the gather costs less than the layers it hides behind (a decode step at one stream is about 3.8 ms; layers 0
and 1 take about 0.25 ms). Cold, a decode token can wait on the disk, and a long cold prefill is bounded by the
drive's random reads.

A decode step of many streams gathers one token of each. Warm, on the same server, over the prompts' text (`dromos
ngram MODEL_DIR prompts.json`), mean per step:

| streams | 8 | 16 | 24 | 32 | 64 |
|---|---|---|---|---|---|
| before 0.2.0 | 83 us | 174 us | 396 us | 547 us | 864 us |
| split by cache line (0.2.0) | 53 us | 82 us | 114 us | 156 us | 292 us |

Layers 0 and 1 take about 0.9 ms at 24 streams, so the gather stays behind them; in Metis-1.7 FP8's decode at 24
streams it went from 0.53 ms to 0.19 ms (p50). A 512-token prefill gather went from 5.5 ms to 0.55 ms warm.

On a 16 GB M5 MacBook Air (internal SSD, 16 KB pages), where the weights leave the tables little page cache, so most
rows are read cold, the same measurement before and after the read advice moved to `F_RDADVISE`:

| state | decode, one token (p50 / mean / p99) | prefill, per token in a 512-token gather |
|---|---|---|
| cold SSD, `MADV_WILLNEED` (before) | 2.2 ms / 2.3 ms / 4.4 ms | 1,950 us |
| cold SSD, `F_RDADVISE` | 0.25 ms / 0.25 ms / 0.35 ms | 138 us |
| cold SSD, the step read ahead 250 ms before | | 34 us |
| warm RAM (page cache) | 41 us / 41 us / 55 us | 25 us |
| decoded-row cache | 21 us / 22 us / 27 us | |

A cold prefill step of 512 tokens reads about 16,000 pages, and at 138 us a token it takes about 70 ms against the
second the M5 spends on the step's layers, which read-ahead hides as well.

`dromos doctor`, `dromos bench` and the plan print where the tables live (`n-gram memory: 11.6 GB memory-mapped on the
host (16 tables), decoded on the CPU, 1024 values a token to the GPU`). A folder without `ngram_memory.safetensors`
or `NGRAM_CANONICAL_IDS.uint32` is refused when its config is read, naming the missing file.

## Formats

Every format follows Metis-1.6's conventions. These are the measured top-20 KL against the native BF16 references
(think / tools / prose), on the RTX 5070 Ti. "Split 0" is the whole prompt in one prefill. "Split 8" prefills 8
tokens and decodes the rest. The noise floor of a faithful BF16 port is think 0.005-0.011, tools 0.09-0.11 and
prose 0.006-0.007.

| weights | split 0 | split 8 |
|---|---|---|
| BF16, experts offloaded (24.6 GB on a 16 GB card) | 0.0068 / 0.097 / 0.0072 | 0.0099 / 0.095 / 0.0049 |
| FP8 folder (GPTQ; head BF16) | 0.0089 / 0.102 / 0.0063 | 0.0080 / 0.119 / 0.0066 |
| NVFP4 folder (GPTQ experts, FP8 dense; head FP8) | 0.0120 / 0.163 / 0.0166 | 0.0116 / 0.156 / 0.0149 |
| INT8, round-to-nearest at load | 0.0080 / 0.123 / 0.0097 | 0.0083 / 0.156 / 0.0100 |
| FP8, round-to-nearest at load (`--weights fp8` on the BF16 file) | 0.033 / 0.22 / 0.030 | 0.027 / 0.25 / 0.034 |

The FP8 and NVFP4 folders load as stored: every tensor keeps the format the folder holds it in. Converting the BF16
file to FP8 at load works but costs about four times the folder's KL, so use the FP8 folder. NVFP4 is never made
from a BF16 file at load.

The mHC Sinkhorn runs `mhc_sinkhorn_iterations` sweeps: 20, which is what every post-training stage ran. The
architecture manifest's 8 is not what the weights were trained with.

## Memory

The plan counts what a resident run allocates before anything is loaded, allocation by allocation, each in the
driver's 2 MiB pages (`runtime/plan.cpp`, `Memory17`):

- **The load:** one buffer for the plain tensors and one arena for the projections, in the formats the folder holds
  (`ModelWeights::layout`, from the headers). The FP8 folder keeps its latent, shared-expert and Mamba-3 out_proj
  products in BF16, where FP8's recipe has FP8, so a count of the recipe was 1 GB short there.
- **The model:** one arena for every buffer its constructor makes (`Metis17Model::footprint` walks the same list): the
  BF16X decode copies by unit, each slot's state and cache, and a step's scratch.
- **The engine:** each slot's sampling rows, the masks and the prompt's scratch.

`tests/unit/memory_test.cpp` loads both folders, builds the model a plan gives them, and checks the device memory each
takes against the plan's count to the page. What nothing allocates by name (the CUDA context aside, which the free
figure already excludes) is what the plan's reserve holds back: the lazily loaded kernels, the captured decode graphs
and the cuBLASLt workspace, about 0.2 GB at 32 streams.

The routers are F32 in the folders and the load rounds them to bf16, the precision the model multiplies them in: 47 MB
on the device, where the file's F32 tensors and the model's bf16 copies of them held 142 MB.

When the sequences asked for do not fit beside every BF16X copy, copies go first, the one that saves the fewest decode
bytes per byte it holds first (the LM head's, read once a step, before the MoE's dense products, read by both passes),
and the notes name them. A copy serves only the decode steps that run as GEMVs (8 tokens, 12 in FP8 and 16 in NVFP4
for the products small enough), so at 24 streams and more leaving copies out costs no speed at that count. When the
count does not fit even without copies, the plan holds what fits and says how many were asked for and the context they
would fit at. On the RTX 5070 Ti, the FP8 folder holds 32 sequences of 8,192 tokens (0.30 GB of its 1.0 GB of copies
kept), and the NVFP4 folder 64 of them with every copy.

## Images

The Logos Research Preview reads images: a SigLIP2 so400m NaFlex tower (27 layers, 1152 wide, no pooling head) and a
projector into the LLM's width, both BF16 in every published folder, plus a routing bias per MoE for image rows.
A folder without `vision_tower.*` runs text only.

**An image becomes tokens** as post-training's image observations made them (`engine/model/image.h`):

1. Decoded (PNG, JPEG, GIF's first frame, BMP, TGA and PNM through stb_image; a still WEBP through libwebp), the
   EXIF orientation applied (JPEG), and any alpha composited over white.
2. Resized, when it is larger than the budget (1,048,576 pixels, 1,024 tokens; `max_pixels`), by
   `sqrt(budget / (w h))`, each side rounded half to even to whole 32 px cells. Then PIL's bicubic, bit for bit.
3. Cut into tiles of at most 512 x 512 px, and each tile into 16 x 16 px patches scaled to [-1, 1]. Each tile gets the
   16 x 16 position table resized to its grid (bilinear with antialias, as `F.interpolate` does it).
4. Run through the tower, tile by tile (attention stays within a tile), then the projector. The projector folds each
   32 px cell's four patches into one row (2 x 2 pixel-unshuffle), then fc1 4608 -> 1536, exact GELU, fc2.

So an image of w x h px (after the resize) is `(w / 32) (h / 32)` tokens: 64 for 256 x 256, 256 for 512 x 512,
and 1,024 for 1024 x 1024 or anything larger.

A PNG's patches match the training code's to the bit (alpha, palette and gray images included). A JPEG decodes a
little differently: stb_image is not libjpeg, and its pixels differ by a level or two. WEBP is decoded by libwebp,
the library PIL decodes it with, loaded when the first WEBP arrives: the system's (`libwebp.so.7`, Homebrew's
`libwebp.7.dylib`, `libwebp.dll`), or the file `LX_LIBWEBP` names. Without it a WEBP image is refused with that
reason. RealWorldQA's lossless WEBP images, and lossy and alpha ones, give PIL's patches to the bit.

**The prompt.** A user message with images renders its images first, then its text with surrounding whitespace
stripped (`str.strip()`), as post-training laid such a message out. Each image is
`<|vision_start|>`, one `<|image_pad|>` per token, `<|vision_end|>`. Prefill puts the projector's rows in place of
the pads' embeddings. In every MoE an image row routes with `vision_selection_bias` (`pass_vision_selection_bias` in
the second pass) in place of the text bias. Any n-gram whose window holds an image token reads a zero row, since the
n-gram tables index text. Message text may not hold the three image tokens itself.

**The engine.** A sequence's images are encoded when it is admitted, every admitted sequence's tiles through the tower
together (4,096 patches at a time), so images from several requests share every product. The prefix cache keys a
prompt by its tokens with each image's pads standing for a digest of its pixels: the same image hits, another image
of the same size misses. The residual stream runs in float32 (`LX_VISION_RESIDUAL=bf16` keeps it in bf16 as
training's forward did; float32 lands closer to a float32 reference and as close to the bf16 one).

**Memory.** The plan gives the tower what is left after the sequences and the decode copies: 0.96 GB resident (weights
and the workspace for 4,096 patches). On a discrete GPU without that room, the tower streams: its layers stay in
pinned host memory and come across one ahead of the layer that runs, so the device holds 0.19 GB. The FP8 folder on
a 16 GB card runs this way, at the same speed for a large image (the copies hide behind the products) and about
13 ms slower for a small one. When even that does not fit and the sequence count was not given, the plan takes up to
a quarter of the sequences to make room. Otherwise images are off and `dromos doctor` says why. With experts
offloaded the streamed tower's room comes out of the expert cache. `--no-vision` (run, serve, bench, doctor) leaves
the tower out.

**Serving.** `dromos serve` takes OpenAI `image_url` parts (and `input_image`) in user messages, as `data:` URLs
(base64) or `http(s)` URLs, up to 16 per request (`--max-images N`); `--no-image-urls` reads `data:` URLs only.
`dromos run MODEL --image PATH` attaches a file to the first message, and `/image PATH` attaches one to the next.

**A reply that ends inside its reasoning.** Asked about an image with thinking on, the model often writes its answer
inside its reasoning and then samples the end of turn, with no `<|think_end|>` before it. That reply is reasoning with
no content: nothing for a client that shows the content, and a wrong answer to a benchmark that scores it. The engine
takes the first end of turn sampled while the reasoning is open as `<|think_end|>` instead
(`engine/runtime/think_close.h`), once a reply. The model reads its closed reasoning, writes the answer and ends the
turn itself; a second end of turn ends the reply, so a reply is never held open. The choice then says
`"reasoning_closed_by_engine": true` (a stream's last chunk does), `/health` counts them under `reasoning`, and
`"close_reasoning": false` on a request leaves the reply as the model wrote it. The rule covers the tokenizer's
end-of-turn ids only: a request's own stop ids and stop strings end the reply wherever they fall. A reply under a
grammar (a required tool call, `response_format`) never needs it, because its mask rules the end of turn out until the
reasoning is closed. The written token reports the log-probability of the end of turn it stands for, and
`top_logprobs` shows that end of turn first.

**Checks.** `tools/m17_vision_check.py` compares the tower's output (`dromos vision MODEL IMAGE... --out DIR`) with the
training code's tower. `tools/m17_vision_logits.py` scores the first token of image prompts (`dromos vision MODEL
--cases CASES.json --top TOP.json`) against the native model's logits, or one backend against another with
`--against`. `tools/m17_vision_eval.py` runs RealWorldQA through a server.

**Measured** on the RTX 5070 Ti (CUDA) and an M5 (Metal):

- The tower against the training code's, on PNGs of ten shapes: the patches are identical, and the embeddings differ
  by 0.03 to 0.07 (relative) from a float32 run of the training tower. Its own bf16 run differs from that float32 run
  by 0.06 to 0.18. Metal's embeddings are as close as CUDA's.
- The first token against the native model's forward (the BF16 folder, top-20 KL, the text checks' measure).
  - Five prompts at four aspect ratios, one with two images: NVFP4 0.030, FP8 0.020, BF16 (experts offloaded) 0.021,
    top-1 agreeing 5 of 5 in each.
  - Eight RealWorldQA photos in direct mode, where the first token is the answer: NVFP4 0.047 (6 of 8), FP8 0.025
    (7 of 8). The two NVFP4 flips are between answers the reference itself puts within 0.25 and 0.75 nats.
- Metal against CUDA, on 8-layer cuts of the folders with the tower (`tools/m17_truncate.py --vision`), on the same
  five prompts: BF16 0.0068, FP8 0.0081, NVFP4 0.0047.
- Prefill with one image, NVFP4 (FP8), the time to the first token. The tower's time alone is in brackets, and
  beside it a text prompt of the same length:

| image | tokens | prefill | text prompt |
|---|---|---|---|
| 256 x 256 | 64 | 32.8 ms (38.4) [3.9 ms] | 24.3 ms (29.8) |
| 512 x 512 | 256 | 58.3 ms (65.1) [13.1 ms] | 40.2 ms (47.1) |
| 768 x 768 | 576 | 115.2 ms (125.6) [28.0 ms] | 82.0 ms (93.7) |
| 1024 x 1024 and larger | 1,024 | 186.1 ms (199.7) [50.9 ms] | 128.5 ms (145.7) |

  FP8's tower streams on this card and costs the same as NVFP4's resident one at 1,024 tokens. The tower runs at
  75 to 81 TFLOPS in BF16 for a large image. On the M5 a 1,024-token image takes the tower about 0.6 s. Its attention
  is a third of that.
- RealWorldQA in think mode, greedy, at most 4,096 tokens a reply, scored on the reply's content
  (`tools/m17_vision_eval.py`), all 765 questions, one request at a time (`--concurrency 1`):

| | as the model writes it (`"close_reasoning": false`) | with the engine's rule |
|---|---|---|
| NVFP4 | 44.44% (340 right; 86 replies ended inside their reasoning) | 51.11% (391 right) |
| FP8 | 44.44% (340 right; 95 replies ended inside their reasoning) | 50.33% (385 right) |

  The rule closed 86 NVFP4 replies and 95 FP8 ones, the same questions that ended inside their reasoning without
  it. Every one went on to an answer, a letter or a word (2 more tokens at the median, 7 at most), and none ended
  again at once: 51 of the NVFP4 answers and 45 of the FP8 ones were right, and no reply that was right became wrong.
  The replies the rule never touched (679 and 670) are the same in both runs, word for word.
  - Open questions about an image ("What is this?", "Describe this image." and two more, over 80 of the photos, at
    most 1,024 tokens, NVFP4): left to itself the model ended 79 of the 80 replies inside its reasoning. With the
    rule all 79 went on to an answer. 58 of those answers are the reasoning again (at least 80% the same text), which
    makes these replies about twice as long: 7,484 tokens for the 80 as the model writes them, 13,763 with the rule.
    The rest are shorter or reworded, down to one sentence.
  - Text questions (40, NVFP4): the model closed its own reasoning in all 40, and every reply is the same with the
    rule and without it.
  - Several requests at once do not reproduce these figures run to run: a batched step's arithmetic depends on what
    shares it (README, `--batch-invariant`), and which replies end inside their reasoning changes with it. Four
    requests at a time, two runs gave different text for 163 of the 670 replies the rule never touched, and 101 of
    them changed between right and wrong (40 one way, 61 the other). The 0.3.0 figures this section gave came from
    runs with many requests at once and no rule: NVFP4 41.7%, FP8 42.75% over all 765, and 47 of the first 100
    (vLLM 52 and SGLang 45 through the same client; Dromos and vLLM gave the same reply to 59 of them, and each was
    right where the other was wrong about as often, 13 and 18).
  - Direct mode, 200 questions at the folder's direct sampling: NVFP4 46.5% (the paper reports 44.84).

  The paper's think score, 54.90, comes from its own harness with uncapped thinking.
- Text decode is unchanged (`dromos bench`, the builds before and after taking turns): NVFP4 266.9 / 945.5 / 1239.1 /
  1396.9 tokens a second at 1 / 8 / 24 / 32 streams, against 266.9 / 945.7 / 1238.6 / 1395.9 before (medians of three
  rounds). FP8 231.6 / 761.0 / 1046.8 / 1170.2, against 231.5 / 761.1 / 1046.4 / 1170.2 (the second round of two; the
  first warmed the card).
