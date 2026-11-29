#!/usr/bin/env python3
"""A small Metis-1.7 folder cut from a full one, for checking a backend against another on real weights.

    tools/m17_truncate.py SRC_DIR OUT_DIR [--layers 8] [--experts 64] [--vocab 32768] [--ngram-rows 4095] [--vision]

Keeps the first `layers` layers (8 covers every kind: Mamba-3, HCA at 3, CSA at 7, and both n-gram sites), the first
`experts` routed experts of each layer (the routers keep their null row), the first `vocab` rows of the gather table
and the head, and the first `ngram-rows` rows of every n-gram table (the hash then runs modulo that many rows). Every
tensor keeps its stored format, so an NVFP4 or FP8 folder gives a small NVFP4 or FP8 folder. The result is a
different model from the full one (fewer layers and experts), so it is only for comparing backends with each other.
With --vision the vision tower and projector (vision_tower.*, vision_projector.*) are kept whole, for checking image
prompts; without it they are left out.

Standard library only: tensors are sliced as raw bytes along their first dimension.
"""

import argparse
import json
import mmap
import os
import shutil
import struct
import sys

SKIP = ("drafter.", "vision_")
EXPERT_VECTORS = ("selection_bias", "pass_selection_bias", "vision_selection_bias", "pass_vision_selection_bias")


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


class Source:
    """The tensors of a folder (one model.safetensors, or shards named by model.safetensors.index.json)."""

    def __init__(self, folder, single="model.safetensors"):
        index = os.path.join(folder, single + ".index.json")
        shards = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else [single]
        self.tensors = {}
        self.maps = []
        for shard in shards:
            path = os.path.join(folder, shard)
            header, base = read_header(path)
            f = open(path, "rb")
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self.maps.append((f, m))
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                begin, end = info["data_offsets"]
                self.tensors[name] = (info["dtype"], info["shape"], m, base + begin, base + end)

    def rows(self, name, picks):
        """The bytes of rows `picks` (indices along the first dimension) of a tensor, with its new shape."""
        dtype, shape, m, begin, end = self.tensors[name]
        row = (end - begin) // shape[0]
        data = b"".join(m[begin + r * row : begin + (r + 1) * row] for r in picks)
        return dtype, [len(picks)] + shape[1:], data

    def whole(self, name):
        dtype, shape, m, begin, end = self.tensors[name]
        return dtype, shape, m[begin:end]


def write(path, tensors):
    header, offset = {}, 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for _, _, data in tensors.values():
            f.write(data)


def layer_of(name):
    if not name.startswith("layers."):
        return None
    return int(name.split(".")[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--ngram-rows", type=int, default=4095)
    ap.add_argument("--vision", action="store_true", help="keep the vision tower and projector")
    a = ap.parse_args()

    config = json.load(open(os.path.join(a.src, "config.json")))
    if config.get("model_type") != "metis17":
        sys.exit("not a Metis-1.7 folder (config.json model_type is not metis17)")
    L, E, V = a.layers, a.experts, a.vocab
    E0 = config["n_routed_experts"]
    ng = config["ngram_memory"]
    value_dim, per_byte = ng["value_dim"], ng.get("trits_per_byte", 5)
    R = a.ngram_rows
    if (R * value_dim) % per_byte:
        sys.exit("--ngram-rows times the value width must be a multiple of %d" % per_byte)
    if not 0 < L <= config["num_hidden_layers"] or not 0 < E <= E0 or not 0 < V <= config["vocab_size"]:
        sys.exit("the cut must be smaller than the model")
    if E < config["expert_slots"]:
        sys.exit("keep at least expert_slots (%d) experts" % config["expert_slots"])
    os.makedirs(a.out, exist_ok=True)

    src = Source(a.src)
    out = {}
    for name in sorted(src.tensors):
        if name.startswith(SKIP) and not (a.vision and name.startswith("vision_")):
            continue
        layer = layer_of(name)
        if layer is not None and layer >= L:
            continue
        dtype, shape = src.tensors[name][0], src.tensors[name][1]
        if name in ("embed_tokens.weight", "lm_head.weight", "lm_head.weight_scale"):
            out[name] = src.rows(name, range(V))
        elif name == "loom_highway_gate":
            out[name] = src.rows(name, range(L))
        elif name.endswith(("moe.router.weight", "moe.pass_router.weight")):
            out[name] = src.rows(name, list(range(E)) + [shape[0] - 1])  # the null logit's row stays last
        elif name.split(".")[-1] in EXPERT_VECTORS or ".local_experts." in name:
            out[name] = src.rows(name, range(E))
        else:
            out[name] = src.whole(name)
    write(os.path.join(a.out, "model.safetensors"), out)

    ngram = Source(a.src, ng.get("file", "ngram_memory.safetensors"))
    tables = {}
    for name in sorted(ngram.tensors):
        if name.endswith(".trits"):
            dtype, shape, m, begin, end = ngram.tensors[name]
            tables[name] = (dtype, [R * value_dim // per_byte], m[begin : begin + R * value_dim // per_byte])
        elif name.endswith(".scales"):
            tables[name] = ngram.rows(name, range(R))
        else:
            tables[name] = ngram.whole(name)
    write(os.path.join(a.out, ng.get("file", "ngram_memory.safetensors")), tables)

    ids = ng.get("canonical_ids", "NGRAM_CANONICAL_IDS.uint32")
    with open(os.path.join(a.src, ids), "rb") as f:
        canonical = f.read(4 * V)
    with open(os.path.join(a.out, ids), "wb") as f:
        f.write(canonical)

    config["num_hidden_layers"] = L
    config["layer_types"] = config["layer_types"][:L]
    config["n_routed_experts"] = E
    config["vocab_size"] = V
    ng["rows_per_table"] = R
    ng["injection_layers"] = [i for i in ng["injection_layers"] if i < L]
    json.dump(config, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    for extra in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "chat_template.jinja"):
        if os.path.exists(os.path.join(a.src, extra)):
            shutil.copy(os.path.join(a.src, extra), os.path.join(a.out, extra))
    size = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out))
    print("%s: %d layers, %d experts, vocab %d, %d n-gram rows a table, %.2f GB" % (a.out, L, E, V, R, size / 1e9))


if __name__ == "__main__":
    main()
