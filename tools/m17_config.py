#!/usr/bin/env python3
"""Writes a Metis-1.7 config.json (docs/METIS17.md) from the training manifest a native checkpoint ships with.

    python3 tools/m17_config.py MANIFEST.yaml OUT/config.json [--sinkhorn N]

The manifest's names are the trainer's; config.json uses the ones Dromos reads, with nothing else in it. Run it once
per release folder; the folder then needs no manifest. Needs PyYAML.

--sinkhorn is the number of Sinkhorn sweeps the hyper-connections run. Post-training has run 20 since 2026-11-02 while
the manifest still says 8, so a post-trained checkpoint (the Preview) takes the default, 20; pass the manifest's value
only for a checkpoint that never went through post-training.
"""

import argparse
import json

import yaml


def build(m: dict, sinkhorn: int = 20) -> dict:
    pattern = list(m["layer_pattern"])
    ng = m["ngram_memory"]
    rows = int(ng["rows_per_table"])
    return {
        "architectures": ["Metis17ForCausalLM"],
        "model_type": "metis17",
        "family": "metis-1.7",
        "torch_dtype": "bfloat16",
        "vocab_size": int(m["vocab_size"]),
        "hidden_size": int(m["d_model"]),
        "num_hidden_layers": int(m["n_layers"]),
        "layer_types": pattern,
        "num_passes": int(m.get("max_passes", 2)),
        "max_passes": int(m.get("max_passes", 2)),
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": bool(m.get("tie_embeddings", False)),
        "max_position_embeddings": int(m.get("final_context_length", 1048576)),
        "bos_token_id": None,
        "pad_token_id": 1,
        # <|end|> closes every turn of metis-chat/v2; <|endoftext|> ends a document.
        "eos_token_id": [11, 0],
        "mamba_expand": int(m["mamba_expand"]),
        "mamba_d_state": int(m["mamba_d_state"]),
        "mamba_head_dim": int(m["mamba_head_dim"]),
        "mamba_n_groups": int(m["mamba_ngroups"]),
        "mamba_rope_fraction": float(m["mamba_rope_fraction"]),
        "mamba_chunk_size": int(m.get("mamba_chunk_size", 64)),
        "mamba_norm_eps": 1e-5,
        "num_attention_heads": int(m["n_heads"]),
        "num_key_value_heads": int(m["n_kv_heads"]),
        "head_dim": int(m["head_dim"]),
        "attention_query_rank": int(m["attn_query_rank"]),
        "attention_output_groups": int(m["attn_output_groups"]),
        "attention_group_rank": int(m["attn_group_rank"]),
        "attention_rope_dims": int(m["attn_rope_dims"]),
        "rope_theta": 100000.0,
        "rope_base_context": 4096,
        "attention_window": int(m["attn_window"]),
        "hca_ratio": int(m["hca_ratio"]),
        "csa_ratio": int(m["csa_ratio"]),
        "csa_top_k": int(m["csa_top_k"]),
        "csa_select_stride": 16,
        "csa_compressed_horizon": 128,
        "indexer_heads": int(m["indexer_heads"]),
        "indexer_head_dim": int(m["indexer_head_dim"]),
        "n_streams": int(m["n_streams"]),
        "mhc_sinkhorn_iterations": int(sinkhorn),
        "mhc_dynamic": bool(m.get("mhc_dynamic", True)),
        "residual_scale": 0.5 if m.get("loom_highway", False) else 1.0,
        "loom_highway": bool(m.get("loom_highway", False)),
        "latent_dim": int(m["latent_dim"]),
        "n_routed_experts": int(m["n_routed_experts"]),
        "num_experts_per_tok": int(round(float(m["target_mean_routed_k"]))),
        "expert_slots": int(m["expert_slots"]),
        "expert_intermediate_size": int(m["expert_intermediate_dim"]),
        "shared_expert_intermediate_size": int(m["shared_expert_intermediate_dim"]),
        "ngram_memory": {
            "file": "ngram_memory.safetensors",
            "canonical_ids": "NGRAM_CANONICAL_IDS.uint32",
            "format": "ternary",
            "orders": [int(o) for o in ng["orders"]],
            "tables_per_order": int(ng["tables_per_order"]),
            "rows_per_table": rows,
            "value_dim": int(ng["value_dim"]),
            "hash_seeds": [int(s) for s in ng["hash_seeds"]],
            "hash_multiplier": 1000003,
            "injection_layers": [int(i) for i in ng["injection_layers"]],
            "trits_per_byte": 5,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--sinkhorn", type=int, default=20)
    a = ap.parse_args()
    with open(a.manifest) as f:
        manifest = yaml.safe_load(f)
    with open(a.out, "w") as f:
        json.dump(build(manifest, a.sinkhorn), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
