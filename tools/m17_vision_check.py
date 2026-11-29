#!/usr/bin/env python3
"""Check Dromos's image preparation and vision tower against the training code's.

    dromos vision MODEL_DIR IMAGE... --out DUMP
    tools/m17_vision_check.py --ref-src REF/src --model MODEL_DIR --dump DUMP [--device cuda] [--json OUT]

REF/src is the training code's source tree, imported read-only (no bytecode is written into it). For every image of
DUMP/index.json the image is prepared by the post-training image observation (PIL: EXIF turn, alpha over white, the
32 px cell budget, bicubic resize, tiles of 512, patches), and its patches are compared with the ones Dromos wrote
(bf16, in the tower's token order). Then the training code's tower and projector, loaded from the checkpoint's
vision_tower.* and vision_projector.* tensors, encode the image twice: in bf16 on the device, as training and
serving ran it, and in float32, the floor. Dromos's embeddings are compared with both, beside the bf16 run's own
distance from float32.

Needs torch, numpy, safetensors and PIL. Prints a table; --json writes the numbers.
"""

import argparse
import glob
import importlib
import json
import os
import sys

sys.dont_write_bytecode = True  # the reference tree is read-only


def load_reference(ref_src):
    """The reference's tower and projector classes, its pixel unshuffle, and its image observation class."""
    sys.path.insert(0, os.path.abspath(ref_src))
    tower_mod = None
    for path in sorted(glob.glob(os.path.join(ref_src, "metis_training", "*vision*.py"))):
        text = open(path, encoding="utf-8").read()
        if "def pixel_unshuffle_2x2" in text and "def patchify_tiles" in text:
            tower_mod = importlib.import_module("metis_training." + os.path.basename(path)[:-3])
            break
    if tower_mod is None:
        sys.exit("no vision tower module under %s/metis_training" % ref_src)
    tower_cls = next(getattr(tower_mod, n) for n in dir(tower_mod) if n.endswith("VisionTower"))
    proj_cls = next(getattr(tower_mod, n) for n in dir(tower_mod) if n.endswith("VisionProjector"))
    template = importlib.import_module("metis_posttrain.chat_template")
    return tower_mod, tower_cls, proj_cls, template.ImageObservation


def checkpoint_tensors(model_dir, prefixes):
    from safetensors import safe_open

    index = os.path.join(model_dir, "model.safetensors.index.json")
    files = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
    out = {}
    for f in files:
        with safe_open(os.path.join(model_dir, f), "pt") as st:
            for k in st.keys():
                for p in prefixes:
                    if k.startswith(p):
                        out[(p, k[len(p):])] = st.get_tensor(k)
    return out


def token_order(gh, gw):
    order = []
    for cy in range(gh // 2):
        for cx in range(gw // 2):
            for dy in range(2):
                for dx in range(2):
                    order.append((2 * cy + dy) * gw + 2 * cx + dx)
    return order


def stats(a, b):
    import torch

    a, b = a.double().flatten(), b.double().flatten()
    d = (a - b).abs()
    return {
        "max_abs": d.max().item(),
        "mean_abs": d.mean().item(),
        "rel_l2": ((a - b).norm() / b.norm()).item(),
        "cosine_min_row": None,
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
    }


def row_cosine_min(a, b):
    import torch

    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1).min().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-src", required=True)
    ap.add_argument("--model", required=True, help="a Metis-1.7 folder with the vision tensors")
    ap.add_argument("--dump", required=True, help="the --out folder of dromos vision")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json")
    a = ap.parse_args()

    import numpy as np
    import torch

    tower_mod, tower_cls, proj_cls, observation = load_reference(a.ref_src)
    weights = checkpoint_tensors(a.model, ("vision_tower.", "vision_projector."))
    width = weights[("vision_projector.", "fc2.weight")].shape[0]

    def build(dtype, device):
        tower, proj = tower_cls(), proj_cls(llm_dim=width)
        tower.load_state_dict({k: v for (p, k), v in weights.items() if p == "vision_tower."}, strict=True)
        proj.load_state_dict({k: v for (p, k), v in weights.items() if p == "vision_projector."}, strict=True)
        return tower.to(device=device, dtype=dtype).eval(), proj.to(device=device, dtype=dtype).eval()

    bf16 = build(torch.bfloat16, a.device)
    f32 = build(torch.float32, a.device)
    index = json.load(open(os.path.join(a.dump, "index.json")))
    rows = []
    for item in index:
        obs = observation.from_bytes(open(item["path"], "rb").read())
        grids = [tuple(int(v) for v in g) for g in obs.grids]
        assert (obs.width, obs.height) == tuple(item["size"]), (item["name"], obs.width, obs.height, item["size"])
        assert grids == [tuple(g) for g in item["tiles"]], (item["name"], grids, item["tiles"])
        ref_patches = torch.from_numpy(np.ascontiguousarray(obs.patches))
        # Dromos's patches are bf16 in token order, tile by tile.
        raw = np.fromfile(os.path.join(a.dump, item["name"] + ".patches.bin"), dtype=np.uint16).astype(np.uint32) << 16
        ours_patches = torch.from_numpy(raw.view(np.float32).reshape(-1, 768).copy())
        order, base = [], 0
        for gh, gw in grids:
            order += [base + i for i in token_order(gh, gw)]
            base += gh * gw
        ref_tok = ref_patches[order].to(torch.bfloat16).float()
        patch_exact = (ref_tok == ours_patches).all(dim=1).float().mean().item()
        patch_max = (ref_tok - ours_patches).abs().max().item()

        with torch.no_grad():
            outs = {}
            for name, (tower, proj) in (("bf16", bf16), ("f32", f32)):
                dt = next(tower.parameters()).dtype
                feats = tower(ref_patches.to(a.device, dt), grids)
                outs[name] = proj(feats, grids).float().cpu()
        emb = np.fromfile(os.path.join(a.dump, item["name"] + ".embeds.bin"), dtype=np.uint16).astype(np.uint32) << 16
        ours = torch.from_numpy(emb.view(np.float32).reshape(-1, width).copy())
        assert ours.shape == outs["bf16"].shape, (ours.shape, outs["bf16"].shape)
        row = {
            "name": item["name"],
            "size": item["size"],
            "tokens": item["tokens"],
            "tiles": len(grids),
            "patches_exact": patch_exact,
            "patches_max_abs": patch_max,
            "dromos_vs_bf16": stats(ours, outs["bf16"]),
            "dromos_vs_f32": stats(ours, outs["f32"]),
            "bf16_vs_f32": stats(outs["bf16"], outs["f32"]),
        }
        row["dromos_vs_bf16"]["cosine_min_row"] = row_cosine_min(ours, outs["bf16"])
        row["dromos_vs_f32"]["cosine_min_row"] = row_cosine_min(ours, outs["f32"])
        row["bf16_vs_f32"]["cosine_min_row"] = row_cosine_min(outs["bf16"], outs["f32"])
        rows.append(row)

    print("%-18s %9s %6s %8s | %-31s | %-31s | %-31s" % ("image", "size", "tokens", "patches", "dromos vs ref bf16",
                                                        "dromos vs ref f32", "ref bf16 vs ref f32"))
    print("%-18s %9s %6s %8s | %-31s | %-31s | %-31s" % ("", "", "", "exact", *(["rel_l2   min row cos  max_abs"] * 3)))
    for r in rows:
        cells = []
        for k in ("dromos_vs_bf16", "dromos_vs_f32", "bf16_vs_f32"):
            s = r[k]
            cells.append("%.5f  %.6f   %7.4f" % (s["rel_l2"], s["cosine_min_row"], s["max_abs"]))
        print("%-18s %9s %6d %7.2f%% | %s | %s | %s" % (r["name"][:18], "%dx%d" % tuple(r["size"]), r["tokens"],
                                                         100 * r["patches_exact"], *cells))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
