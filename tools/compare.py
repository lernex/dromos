"""Compare engine logits with the FP32 reference logits of the native runtime.

    python tools/compare.py REFS_DIR ENGINE_DIR

REFS_DIR holds prompts.json ({name: token ids}) and native_logits.pt ({name: [T, V]}).
ENGINE_DIR holds NAME.f32 for each prompt: raw little-endian float32 logits, [T, V].
A long-context set also has rows.json ({name: [[a, b], ...]}, half-open position ranges): the references and the
engine (dromos eval --rows) then hold only those positions' rows, in order, and each range is reported on its own.
Reports, per prompt, the mean top-20 KL (reference || engine, both renormalized on the
engine's top 20, the metric every Metis port reports) and how often the top token agrees.
"""

import json
import pathlib
import sys

import torch


def topk_kl(engine_logits, ref_logits, k=20):
    lp = torch.log_softmax(engine_logits.float(), -1)
    lr = torch.log_softmax(ref_logits.float(), -1)
    top = lp.topk(k, dim=-1).indices
    v = lp.gather(-1, top)
    r = lr.gather(-1, top)
    v = v - torch.logsumexp(v, -1, keepdim=True)
    r = r - torch.logsumexp(r, -1, keepdim=True)
    return (r.exp() * (r - v)).sum(-1)


def main():
    refs, engine = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    prompts = json.loads((refs / "prompts.json").read_text())
    native = torch.load(refs / "native_logits.pt")
    rows_file = refs / "rows.json"
    rows = json.loads(rows_file.read_text()) if rows_file.exists() else {}
    for name, ids in prompts.items():
        path = engine / f"{name}.f32"
        if not path.exists():
            print(f"{name}: missing {path}")
            continue
        ref = native[name].float()
        ranges = rows.get(name, [[0, len(ids)]])
        got = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.float32).view(ref.shape[0], -1)
        at = 0
        for lo, hi in ranges:
            n = min(hi, len(ids)) - lo
            g, r = got[at : at + n], ref[at : at + n]
            at += n
            kl = topk_kl(g, r)
            agree = (g.argmax(-1) == r.argmax(-1)).float().mean()
            where = f"tokens {len(ids):4d}" if len(ranges) == 1 and lo == 0 and n == len(ids) else f"rows {lo}-{hi}"
            print(f"{name:20s} {where}  KL {kl.mean():.4g}  max {kl.max():.3g}  top agree {agree:.1%}")


if __name__ == "__main__":
    main()
