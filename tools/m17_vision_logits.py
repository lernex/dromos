#!/usr/bin/env python3
"""Score Dromos's first token on image prompts against reference logits.

    dromos vision MODEL_DIR --cases CASES.json --top TOP.json [--weights F]
    tools/m17_vision_logits.py TOP.json REF_DIR [--floor FLOOR_TOP.json]
    tools/m17_vision_logits.py TOP.json --against OTHER_TOP.json

TOP.json is what dromos vision --cases writes: per case, its first token's 20 most likely tokens and their
log-probabilities. REF_DIR holds NAME.logits.npy, the reference's float32 logits of the token after each case's prompt
(the native model's forward on the same ids and images). Reported per case: the top-20 KL(reference || Dromos), both
renormalized on Dromos's top 20 as the Metis-1.7 text references measure it, whether the most likely tokens agree, and
the reference's log-probability mass Dromos's top 20 cover. With --floor, a second TOP.json (another format, or
another backend) is scored beside it. With --against, two TOP.json files (one model on two backends) are compared
with each other: the KL of the second's top 20 against the first's, over the tokens both hold, and whether the most
likely tokens agree.
"""

import argparse
import json
import math
import os

import numpy as np


def log_softmax(x):
    m = x.max()
    return x - (m + math.log(np.exp(x - m).sum()))


def score(case, ref_logits):
    ids = np.array([t[0] for t in case["top"]], dtype=np.int64)
    ours = np.array([t[1] for t in case["top"]], dtype=np.float64)
    lr = log_softmax(ref_logits.astype(np.float64))
    r = lr[ids]
    covered = float(np.exp(r).sum())
    ours = ours - np.log(np.exp(ours).sum())
    r = r - np.log(np.exp(r).sum())
    kl = float((np.exp(r) * (r - ours)).sum())
    ref_top = int(np.argmax(ref_logits))
    return {"top20_kl": kl, "top1_agree": int(ids[0]) == ref_top, "ref_top": ref_top, "ours_top": int(ids[0]),
            "ref_mass_in_top20": covered}


def against(a_path, b_path):
    a, b = json.load(open(a_path)), {c["name"]: c for c in json.load(open(b_path))}
    print("%-26s %9s %7s  %5s" % ("case", "top20 KL", "shared", "top1"))
    kls = []
    for c in a:
        o = b[c["name"]]
        pa = {t[0]: t[1] for t in c["top"]}
        pb = {t[0]: t[1] for t in o["top"]}
        common = [t for t in pa if t in pb]
        ra = np.array([pa[t] for t in common], dtype=np.float64)
        rb = np.array([pb[t] for t in common], dtype=np.float64)
        ra -= np.log(np.exp(ra).sum())
        rb -= np.log(np.exp(rb).sum())
        kl = float((np.exp(ra) * (ra - rb)).sum())
        kls.append(kl)
        print("%-26s %9.5f %4d/20  %5s" % (c["name"][:26], kl, len(common), "yes" if c["top"][0][0] == o["top"][0][0] else "NO"))
    print("mean top-20 KL %.5f" % (sum(kls) / len(kls)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("top")
    ap.add_argument("ref_dir", nargs="?")
    ap.add_argument("--against", help="another TOP.json of the same model, to compare with")
    ap.add_argument("--floor", help="another TOP.json to score beside it")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.against:
        against(a.top, a.against)
        return
    runs = [("dromos", json.load(open(a.top)))]
    if a.floor:
        runs.append(("floor", json.load(open(a.floor))))
    rows = []
    for label, cases in runs:
        for c in cases:
            ref = np.load(os.path.join(a.ref_dir, c["name"] + ".logits.npy"))
            s = score(c, ref)
            s.update({"run": label, "name": c["name"], "prompt_tokens": c["prompt_tokens"], "image_tokens": c["image_tokens"],
                      "prefill_ms": float(np.median(c["prefill_ms"]))})
            rows.append(s)
    print("%-6s %-26s %6s %6s  %9s  %5s  %6s %6s  %8s" % ("run", "case", "tokens", "image", "top20 KL", "top1", "ref", "ours",
                                                           "ref mass"))
    for r in rows:
        print("%-6s %-26s %6d %6d  %9.5f  %5s  %6d %6d  %8.4f" % (r["run"], r["name"][:26], r["prompt_tokens"],
                                                                 r["image_tokens"], r["top20_kl"],
                                                                 "yes" if r["top1_agree"] else "NO", r["ref_top"],
                                                                 r["ours_top"], r["ref_mass_in_top20"]))
    for label, _ in runs:
        sel = [r for r in rows if r["run"] == label]
        print("%s: mean top-20 KL %.5f, top-1 agreement %d/%d" % (label, sum(r["top20_kl"] for r in sel) / len(sel),
                                                                  sum(r["top1_agree"] for r in sel), len(sel)))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
