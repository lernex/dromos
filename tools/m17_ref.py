#!/usr/bin/env python3
"""A plain PyTorch Metis-1.7 forward in float32: the engine's per-layer oracle (docs/METIS17.md).

It follows the reference's cached path (the one generation runs): a step feeds new tokens to per-sequence state
(Mamba-3 states, attention windows and compressed blocks, the CSA index, the n-gram history), so a prompt can go in
whole, in chunks, or a token at a time. Within the base context (4096 tokens) every way gives the same logits up to
float rounding; past it a step's end sets the rope (YaRN) and CSA selects its blocks with the indexer for each step
(docs/METIS17.md, "Past the base context"), so a long prompt is compared in the chunks its reference used. Weights
are read from a release folder (config.json, model.safetensors, ngram_memory.safetensors,
NGRAM_CANONICAL_IDS.uint32); the dense ones are held in float32 on the device, the expert stacks are read one layer
at a time.

    python tools/m17_ref.py MODEL_DIR --ids 1,2,3 [--device cuda] [--steps 1] [--dump out.pt]
    python tools/m17_ref.py MODEL_DIR --refs SET_DIR --steps 1024 [--split N]   (SET_DIR may hold rows.json)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope_tail(x: torch.Tensor, pos: torch.Tensor, rope_dims: int, theta: float, length: int = 0,
              base: int = 4096) -> torch.Tensor:
    """Rotate-halves RoPE on the trailing rope_dims of x [..., T, H, D] at positions pos [T], with the tables of a
    series `length` long: YaRN's frequencies and magnitude past `base`, plain RoPE within it."""
    half = rope_dims // 2
    inv = 1.0 / (theta ** (torch.arange(0, rope_dims, 2, device=x.device, dtype=torch.float32) / rope_dims))
    mscale = 1.0
    if length > base:
        scale = length / base
        ramp = ((base / (2 * math.pi / inv)) - 1.0).div(31.0).clamp(0.0, 1.0)
        inv = (1.0 - ramp) * (inv / scale) + ramp * inv
        mscale = 0.1 * math.log(scale) + 1.0
    ang = pos.to(torch.float32)[:, None] * inv[None, :]  # [T, half]
    cos, sin = ang.cos()[:, None, :] * mscale, ang.sin()[:, None, :] * mscale
    d = x.shape[-1]
    body, tail = x[..., : d - rope_dims], x[..., d - rope_dims :]
    x1, x2 = tail[..., :half], tail[..., half:]
    return torch.cat((body, x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


@dataclass
class MambaState:
    angle: torch.Tensor  # [H, R]
    ssm: torch.Tensor  # [H, P, N]
    k: torch.Tensor  # [H, N] rotated K of the previous token
    v: torch.Tensor  # [H, P]


@dataclass
class AttnState:
    keys: list = field(default_factory=list)  # normalized, unroped window keys [D] of every position so far
    comp_raw: list = field(default_factory=list)  # compress_proj rows of every position
    blocks: list = field(default_factory=list)  # pooled, normalized, unroped block keys
    idx_raw: list = field(default_factory=list)  # CSA: indexer_kv_proj rows of every position
    index: list = field(default_factory=list)  # CSA: pooled, normalized, unroped index keys of every block
    entries: dict = field(default_factory=dict)  # CSA: position -> (indexer query [16, 64], head weights [16])


class Metis17Ref:
    def __init__(self, model_dir: str, device: str = "cuda") -> None:
        self.dir = model_dir
        self.dev = torch.device(device)
        with open(os.path.join(model_dir, "config.json")) as f:
            self.c = json.load(f)
        c = self.c
        self.D = c["hidden_size"]
        self.L = c["num_hidden_layers"]
        self.kinds = c["layer_types"]
        self.S = c["n_streams"]
        self.passes = c["num_passes"]
        self.sinkhorn = int(c["mhc_sinkhorn_iterations"])
        self.H = c["hidden_size"] * c["mamba_expand"] // c["mamba_head_dim"]
        self.P = c["mamba_head_dim"]
        self.N = c["mamba_d_state"]
        self.R = int(c["mamba_d_state"] * c["mamba_rope_fraction"]) // 2
        self.E = c["n_routed_experts"]
        self.k0 = c["num_experts_per_tok"]
        self.slots = c["expert_slots"]
        self.Lat = c["latent_dim"]
        self.I = c["expert_intermediate_size"]
        self.st = safe_open(os.path.join(model_dir, "model.safetensors"), framework="pt", device="cpu")
        self.names = set(self.st.keys())
        self.w: dict[str, torch.Tensor] = {}
        for n in self.names:
            if n.startswith(("vision_", "drafter.")) or ".local_experts." in n:
                continue
            self.w[n] = self.st.get_tensor(n).to(self.dev, torch.float32)
        ng = c["ngram_memory"]
        self.ng = ng
        self.tables = []
        path = os.path.join(model_dir, ng.get("file", "ngram_memory.safetensors"))
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(n))
        mm = np.memmap(path, dtype=np.uint8, mode="r")

        def raw(name):
            a, b = hdr[name]["data_offsets"]
            return mm[8 + n + a : 8 + n + b]

        for o in ng["orders"]:
            for h in range(ng["tables_per_order"]):
                base = f"ngram_memory.tables.o{o}_h{h}.embedding.weight"
                self.tables.append((o, h, raw(base + ".trits"), raw(base + ".scales").view(np.uint16)))
        ids = np.fromfile(os.path.join(model_dir, ng.get("canonical_ids", "NGRAM_CANONICAL_IDS.uint32")), dtype="<u4")
        self.canon = torch.from_numpy(ids.astype(np.int64))
        self.experts_cache: tuple = (-1, None)
        self.reset()

    # ---- state ----
    def reset(self) -> None:
        self.pos = 0
        self.hist: list[int] = []  # canonical ids so far
        self.mamba: dict[tuple[int, int], MambaState] = {}
        self.attn: dict[tuple[int, int], AttnState] = {}
        for l, k in enumerate(self.kinds):
            for p in range(self.passes):
                if k == "mamba3":
                    z = lambda *s: torch.zeros(*s, device=self.dev)
                    self.mamba[(l, p)] = MambaState(z(self.H, self.R), z(self.H, self.P, self.N), z(self.H, self.N), z(self.H, self.P))
                else:
                    self.attn[(l, p)] = AttnState()

    def p(self, name: str) -> torch.Tensor:
        return self.w[name]

    def experts(self, l: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer l's expert stacks in BF16 on the device, read again for every use (they do not all fit)."""
        if self.experts_cache[0] != l:
            self.experts_cache = (-1, None)
            gu = self.st.get_tensor(f"layers.{l}.moe.local_experts.gate_up").to(self.dev)
            dn = self.st.get_tensor(f"layers.{l}.moe.local_experts.down").to(self.dev)
            self.experts_cache = (l, (gu, dn))
        return self.experts_cache[1]

    # ---- n-gram memory ----
    def ngram_rows(self, cids: list[int], start: int) -> torch.Tensor:
        """[T, 16 * 64] decoded rows for the new tokens (positions start ..), from the history and cids."""
        ng = self.ng
        R = int(ng["rows_per_table"])
        vd = int(ng["value_dim"])
        allc = self.hist + cids
        T = len(cids)
        out = torch.zeros(T, len(self.tables) * vd)
        for ti, (o, h, trits, scales) in enumerate(self.tables):
            seed = int(ng["hash_seeds"][h]) % R
            mult = int(ng["hash_multiplier"]) + 2 * h
            for t in range(T):
                pos = start + t
                if pos < o - 1:
                    continue
                key = seed
                for off in reversed(range(o)):
                    key = (key * mult + allc[pos - off] + 1) % R
                p0 = key * vd
                b0, b1 = p0 // 5, (p0 + vd - 1) // 5 + 1
                raw = trits[b0:b1].astype(np.int64)
                digits = ((raw[:, None] // np.array([1, 3, 9, 27, 81])) % 3).reshape(-1)
                tr = digits[p0 - b0 * 5 : p0 - b0 * 5 + vd]
                sc = float(np.array([int(scales[key]) << 16], dtype=np.uint32).view(np.float32)[0])
                out[t, ti * vd : (ti + 1) * vd] = (torch.from_numpy(tr.astype(np.float32)) - 1.0) * sc
        return out.to(self.dev)

    # ---- hyper-connections ----
    def coeffs(self, streams: torch.Tensor, prefix: str):
        T = streams.shape[0]
        x = streams.reshape(T, -1)
        rinv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        proj = (x @ self.p(prefix + ".controller.weight").t()) * rinv
        a = self.p(prefix + ".gate_scalars")
        n = self.S
        scale = torch.cat([a[0].expand(n * n), a[1].expand(n), a[2].expand(n)])
        raw = self.p(prefix + ".base_logits") + self.p(prefix + ".controller.bias") + scale * proj
        log_m = raw[:, : n * n].reshape(T, n, n) + 2.0 * torch.eye(n, device=self.dev)
        for _ in range(self.sinkhorn):
            log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
            log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
        read = torch.softmax(raw[:, n * n : n * n + n], -1)
        write = torch.softmax(raw[:, n * n + n :], -1)
        return torch.exp(log_m), read, write

    def read(self, streams, prefix, norm_w):
        M, r, w = self.coeffs(streams, prefix)
        mixed = torch.einsum("toi,tid->tod", M, streams)
        src = torch.einsum("ti,tid->td", r, streams)
        return rms(src, norm_w, 1e-6), mixed, w

    # ---- mixers ----
    def mamba3(self, x: torch.Tensor, pre: str, st: MambaState) -> torch.Tensor:
        H, P, N, R = self.H, self.P, self.N, self.R
        T = x.shape[0]
        zx = x @ self.p(pre + ".zx_proj.weight").t()
        z, xv = zx[:, : H * P], zx[:, H * P :]
        ctrl = x @ self.p(pre + ".dt_proj.weight").t()
        B, C = ctrl[:, :N], ctrl[:, N : 2 * N]
        dd_dt, dd_a = ctrl[:, 2 * N : 2 * N + H], ctrl[:, 2 * N + H : 2 * N + 2 * H]
        trap, ang = ctrl[:, 2 * N + 2 * H : 2 * N + 3 * H], ctrl[:, 2 * N + 3 * H : 2 * N + 3 * H + R]
        eps = float(self.c["mamba_norm_eps"])
        Bn = rms(B, self.p(pre + ".B_norm.weight"), eps)
        Cn = rms(C, self.p(pre + ".C_norm.weight"), eps)
        dt = F.softplus(dd_dt + self.p(pre + ".dt_bias"), threshold=20.0)
        neg, pos = dd_a.clamp_max(0.0), dd_a.clamp_min(0.0)
        a = -(pos + 1.0 / (1.0 - neg)).clamp_min(1e-4)
        adt = a * dt
        sig = torch.sigmoid(trap)
        q = Cn[:, None, :] + self.p(pre + ".C_bias")[None]  # [T, H, N]
        k = Bn[:, None, :] + self.p(pre + ".B_bias")[None]
        v = xv.reshape(T, H, P)
        Dp = self.p(pre + ".D")
        ys = []
        for t in range(T):
            th = st.angle + torch.tanh(ang[t])[None, :] * math.pi * dt[t][:, None]
            th = th - 2 * math.pi * torch.floor(th / (2 * math.pi))
            st.angle = th
            c, s = torch.cos(th), torch.sin(th)

            def rot(u):
                u0, u1 = u[:, 0 : 2 * R : 2], u[:, 1 : 2 * R : 2]
                r = torch.stack((u0 * c - u1 * s, u0 * s + u1 * c), dim=-1).reshape(H, 2 * R)
                return torch.cat((r, u[:, 2 * R :]), dim=-1)

            qr, kr = rot(q[t]), rot(k[t])
            alpha = torch.exp(adt[t])[:, None, None]
            beta = (torch.exp(adt[t]) * dt[t] * (1 - sig[t]))[:, None, None]
            gamma = (sig[t] * dt[t])[:, None, None]
            st.ssm = alpha * st.ssm + beta * st.v[:, :, None] * st.k[:, None, :] + gamma * v[t][:, :, None] * kr[:, None, :]
            st.k, st.v = kr, v[t]
            ys.append(torch.einsum("hpn,hn->hp", st.ssm, qr) + Dp[:, None] * v[t])
        y = torch.stack(ys).reshape(T, H, P)
        yn = rms(y, None, eps).reshape(T, H * P) * self.p(pre + ".gate_norm.weight")
        g = yn * F.silu(z)
        return g @ self.p(pre + ".out_proj.weight").t()

    def attention(self, x: torch.Tensor, pre: str, kind: str, st: AttnState) -> torch.Tensor:
        c = self.c
        T = x.shape[0]
        NH, Dh, rd, theta = c["num_attention_heads"], c["head_dim"], c["attention_rope_dims"], c["rope_theta"]
        W = c["attention_window"]
        ratio = c["hca_ratio"] if kind == "hca" else c["csa_ratio"]
        start = self.pos
        end = start + T  # the step's end: it sets the rope (docs/METIS17.md, "Past the base context")
        base = c["rope_base_context"]
        pos = torch.arange(start, end, device=self.dev)
        q_lat = rms(x @ self.p(pre + ".q_down.weight").t(), self.p(pre + ".q_norm.weight"), 1e-6)
        q = (q_lat @ self.p(pre + ".q_up").reshape(NH * Dh, -1).t()).reshape(T, NH, Dh)
        q = rope_tail(rms(q, self.p(pre + ".q_head_norm.weight"), 1e-6), pos, rd, theta, end, base)
        kv = rms(x @ self.p(pre + ".window_kv.weight").t(), self.p(pre + ".kv_norm.weight"), 1e-6)
        comp = x @ self.p(pre + ".compress_proj.weight").t()
        stride, top_k = c["csa_select_stride"], c["csa_top_k"]
        if kind == "csa":
            ix = x @ self.p(pre + ".indexer_kv_proj.weight").t()
            iq = (q_lat @ self.p(pre + ".indexer_q_proj.weight").t()).reshape(T, c["indexer_heads"], -1)
            iw = F.softplus(x @ self.p(pre + ".indexer_head_weights.weight").t())
        for t in range(T):
            st.keys.append(kv[t])
            st.comp_raw.append(comp[t])
            if kind == "csa":
                st.idx_raw.append(ix[t])
                if (start + t) % stride == 0:
                    st.entries[start + t] = (iq[t], iw[t])
        # complete the blocks every position now closes
        pb = self.p(pre + ".compress_pos_bias")
        n_pos = start + T
        while (len(st.blocks) + 1) * ratio <= n_pos:
            b = len(st.blocks)
            if kind == "hca":
                rows = torch.stack(st.comp_raw[b * ratio : (b + 1) * ratio]).reshape(ratio, 2, Dh)
                wts = torch.softmax(rows[:, 0] + pb[:ratio], dim=0)
                pooled = (wts * rows[:, 1]).sum(0)
            else:
                def series(raw, lo, s_idx, d, bias):
                    rr = []
                    for i in range(lo, lo + ratio):
                        rr.append(raw[i][s_idx * 2 * d : (s_idx + 1) * 2 * d] if i >= 0 else torch.zeros(2 * d, device=self.dev))
                    rr = torch.stack(rr).reshape(ratio, 2, d)
                    wts = torch.softmax(rr[:, 0] + bias[s_idx, :ratio], dim=0)
                    return (wts * rr[:, 1]).sum(0)
                pooled = 0.5 * (series(st.comp_raw, b * ratio, 0, Dh, pb) + series(st.comp_raw, b * ratio - ratio // 2, 1, Dh, pb))
                ib = self.p(pre + ".indexer_pos_bias")
                di = ib.shape[-1]
                ipool = 0.5 * (series(st.idx_raw, b * ratio, 0, di, ib) + series(st.idx_raw, b * ratio - ratio // 2, 1, di, ib))
                st.index.append(rms(ipool, self.p(pre + ".indexer_norm.weight"), 1e-6))
            st.blocks.append(rms(pooled, self.p(pre + ".kv_norm.weight"), 1e-6))
        keys = rope_tail(torch.stack(st.keys)[:, None, :], torch.arange(n_pos, device=self.dev), rd, theta, end, base)[:, 0]
        nb = len(st.blocks)
        blk_len = -(-end // ratio)
        blocks = (
            rope_tail(torch.stack(st.blocks)[:, None, :], torch.arange(nb, device=self.dev), rd, theta, blk_len, base)[:, 0]
            if nb
            else torch.zeros(0, Dh, device=self.dev)
        )
        select = kind == "csa" and end > base
        if select and nb:
            di = st.index[0].shape[-1]
            # the index keys roped over all their dims at their block, the step's tables for its blocks
            ikeys = rope_tail(torch.stack(st.index)[:, None, :], torch.arange(nb, device=self.dev), di, theta, blk_len, base)[:, 0]
        chosen: dict[int, torch.Tensor] = {}

        def selection(e: int) -> torch.Tensor:
            """The blocks the group whose first position is e attends in this step."""
            if e not in chosen:
                n = min(e // ratio, nb)
                if n <= top_k:
                    chosen[e] = torch.arange(n, device=self.dev)
                else:
                    iqe, iwe = st.entries[e]
                    qe = rope_tail(iqe[None], torch.tensor([e], device=self.dev), iqe.shape[-1], theta, end, base)[0]
                    sc = (torch.relu((qe @ ikeys[:n].t()) * (iwe[:, None] / math.sqrt(iqe.shape[-1])))).sum(0)
                    # the highest scores, a tie to the later block: a stable sort of the blocks taken newest first
                    newest_first = torch.sort(sc.flip(0), descending=True, stable=True).indices[:top_k]
                    chosen[e] = torch.sort(n - 1 - newest_first).values
            return chosen[e]
        sink = self.p(pre + ".sink")
        scale = Dh ** -0.5
        outs = []
        horizon = c["csa_compressed_horizon"]
        for t in range(T):
            p_ = start + t
            lo = max(0, p_ - W + 1)
            kw = keys[lo : p_ + 1]
            b_hi = p_ // ratio
            b_lo = 0
            if select:
                kb = blocks[selection(p_ // stride * stride)]
            else:
                if kind == "csa":
                    b_lo = max(0, ((p_ // W) + 1) * (W // ratio) - horizon)
                kb = blocks[b_lo:b_hi]
            kk = torch.cat((kw, kb), 0)  # keys are the values too
            s = (q[t] @ kk.t()) * scale  # [NH, n]
            s = torch.cat((s, sink[:, None]), -1)
            pr = torch.softmax(s, -1)[:, :-1]
            outs.append(pr @ kk)
        att = torch.stack(outs)  # [T, NH, Dh]
        og = self.p(pre + ".out_group")  # [G, rank, (NH / G) * Dh]
        G = og.shape[0]
        grouped = torch.einsum("tgk,grk->tgr", att.reshape(T, G, -1), og).reshape(T, -1)
        return grouped @ self.p(pre + ".out_proj.weight").t()

    # ---- MoE ----
    def moe(self, x: torch.Tensor, l: int, pss: int) -> torch.Tensor:
        pre = f"layers.{l}.moe"
        E = self.E
        router = self.p(pre + (".pass_router.weight" if pss > 0 else ".router.weight"))
        logits = x @ router.t()
        sig = torch.sigmoid(logits[:, :E])
        if pss == 0:
            biased = sig + self.p(pre + ".selection_bias")
            sel = torch.topk(biased, self.k0, dim=-1).indices
            chosen = sig.gather(1, sel)
            gates = chosen / chosen.sum(-1, keepdim=True).clamp_min(1e-9)
        else:
            biased = sig + self.p(pre + ".pass_selection_bias")
            top = torch.topk(biased, self.slots, dim=-1)
            sel = top.indices
            null_sig = torch.sigmoid(logits[:, E])
            real = (top.values - null_sig[:, None]) > self.p(pre + ".null_bias")[pss]
            chosen = sig.gather(1, sel) * real
            mass = chosen.sum(-1) + (self.slots - real.sum(-1)) * null_sig
            gates = chosen / mass.clamp_min(1e-9)[:, None]
        latent = rms(x @ self.p(pre + ".latent_down.weight").t(), self.p(pre + ".latent_norm.weight"), 1e-6)
        gu, dn = self.experts(l)
        routed = torch.zeros(x.shape[0], self.Lat, device=self.dev)
        flat_e = sel.reshape(-1)
        flat_g = gates.reshape(-1)
        flat_t = torch.arange(x.shape[0], device=self.dev).repeat_interleave(sel.shape[1])
        live = flat_g != 0
        flat_e, flat_g, flat_t = flat_e[live], flat_g[live], flat_t[live]
        for e in torch.unique(flat_e).tolist():
            m = flat_e == e
            t = flat_t[m]
            h = latent[t] @ gu[e].float().t()
            a = F.silu(h[:, : self.I]) * h[:, self.I :]
            routed.index_add_(0, t, flat_g[m, None] * (a @ dn[e].float().t()))
        out = routed @ self.p(pre + ".latent_up.weight").t()
        sg = x @ self.p(pre + ".shared_expert.gate_up.weight").t()
        Is = sg.shape[1] // 2
        out = out + (F.silu(sg[:, :Is]) * sg[:, Is:]) @ self.p(pre + ".shared_expert.down.weight").t()
        return out, sel, gates

    # ---- a step ----
    @torch.no_grad()
    def step(self, ids: list[int], dump: dict | None = None) -> torch.Tensor:
        c = self.c
        T = len(ids)
        cids = [int(self.canon[i]) for i in ids]
        rows = self.ngram_rows(cids, self.pos)
        wkv = torch.cat((self.p("ngram_memory.w_k.weight"), self.p("ngram_memory.w_v.weight")), 0)
        kv = rows @ wkv.t()
        ng_k, ng_v = kv[:, : self.D], kv[:, self.D :]
        inj = list(self.ng["injection_layers"])
        emb = self.p("embed_tokens.weight")[torch.tensor(ids, device=self.dev)]
        streams = emb[:, None, :].expand(T, self.S, self.D).clone()
        p0_states = []
        p0_exit = None
        rs = float(c["residual_scale"])
        for pss in range(self.passes):
            for l in range(self.L):
                L = f"layers.{l}"
                if pss > 0 and c["loom_highway"]:
                    streams = streams + torch.tanh(self.p("loom_highway_gate")[l, 0]) * p0_states[l]
                mc = f"{L}.pass_mixer_connection" if pss > 0 else f"{L}.mixer_connection"
                h, mixed, w = self.read(streams, mc, self.p(f"{L}.mixer_norm.weight")[pss])
                if l in inj:
                    site = inj.index(l)
                    qn = rms(h, self.p("ngram_memory.query_norms")[site], 1e-6)
                    kn = rms(ng_k, self.p("ngram_memory.key_norms")[site], 1e-6)
                    alpha = torch.sigmoid((qn * kn).sum(-1, keepdim=True) / math.sqrt(self.D))
                    h = h + alpha * ng_v
                mod = f"{L}.pass_mixer" if pss > 0 else f"{L}.mixer"
                if self.kinds[l] == "mamba3":
                    out = self.mamba3(h, mod, self.mamba[(l, pss)])
                else:
                    out = self.attention(h, mod, self.kinds[l], self.attn[(l, pss)])
                streams = mixed + rs * w[:, :, None] * out[:, None, :]
                oc = f"{L}.pass_moe_connection" if pss > 0 else f"{L}.moe_connection"
                h2, mixed2, w2 = self.read(streams, oc, self.p(f"{L}.moe_norm.weight")[pss])
                mo, sel, gates = self.moe(h2, l, pss)
                streams = mixed2 + rs * w2[:, :, None] * mo[:, None, :]
                if dump is not None:
                    dump[(pss, l)] = {"mix_in": h.cpu(), "mix_out": out.cpu(), "moe_in": h2.cpu(), "moe_out": mo.cpu(),
                                      "sel": sel.cpu(), "gates": gates.cpu(), "streams": streams.cpu()}
                if pss == 0:
                    p0_states.append(streams)
            if pss == 0:
                p0_exit = streams.mean(1)
        final = streams.mean(1)
        if self.passes > 1 and c["loom_highway"]:
            final = final + torch.tanh(self.p("loom_highway_gate")[self.L - 1, 1]) * p0_exit
        hidden = rms(final, self.p("final_norm.weight")[self.passes - 1], 1e-6)
        logits = hidden @ self.p("lm_head.weight").t()
        self.pos += T
        self.hist += cids
        return logits


def topk_kl(test: torch.Tensor, ref: torch.Tensor, k: int = 20) -> torch.Tensor:
    """KL(ref || test) over the test's top-k tokens, both renormalized there: the measure the 1.7 refs use."""
    lp = torch.log_softmax(test.float(), -1)
    lr = torch.log_softmax(ref.float(), -1)
    top = lp.topk(k, dim=-1).indices
    v, r = lp.gather(-1, top), lr.gather(-1, top)
    v = v - torch.logsumexp(v, -1, keepdim=True)
    r = r - torch.logsumexp(r, -1, keepdim=True)
    return (r.exp() * (r - v)).sum(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--ids", help="comma-separated token ids, or @file.json with a list")
    ap.add_argument("--refs", help="a refs folder (prompts.json, native_logits.pt): score every prompt against it")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=0, help="feed the prompt in steps of this many tokens (0: whole)")
    ap.add_argument("--split", type=int, default=0, help="from this position on, one token per step")
    ap.add_argument("--greedy", type=int, default=0, help="then decode this many tokens greedily")
    ap.add_argument("--out", help="save the logits of every prompt position (and the dump) to this .pt")
    ap.add_argument("--dump", action="store_true", help="keep every layer's activations in --out")
    a = ap.parse_args()
    m = Metis17Ref(a.model_dir, a.device)

    def run(ids, dump=None, keep=None):
        """Logits of every position (or of the positions in `keep`, in order)."""
        m.reset()
        split = a.split if 0 < a.split < len(ids) else len(ids)
        step = a.steps if a.steps > 0 else split
        chunks = [(i, min(i + step, split)) for i in range(0, split, step)] + [(i, i + 1) for i in range(split, len(ids))]
        out = []
        for lo, hi in chunks:
            lg = m.step(ids[lo:hi], dump)
            out += [lg[t - lo].cpu() for t in range(lo, hi) if keep is None or t in keep]
        if keep is not None:
            order = sorted(keep)
            out = [out[order.index(t)] for t in keep]
        return torch.stack(out)

    if a.refs:
        with open(os.path.join(a.refs, "prompts.json")) as f:
            prompts = json.load(f)
        native = torch.load(os.path.join(a.refs, "native_logits.pt"))
        rows_path = os.path.join(a.refs, "rows.json")
        rows = json.load(open(rows_path)) if os.path.exists(rows_path) else {}
        saved = {}
        for name, ids in prompts.items():
            keep = [t for lo, hi in rows[name] for t in range(lo, hi)] if name in rows else None
            got = run(ids, keep=keep)
            saved[name] = got
            want = native[name].float()
            at = 0
            for lo, hi in rows.get(name, [[0, len(ids)]]):
                g, w = got[at : at + hi - lo], want[at : at + hi - lo]
                at += hi - lo
                kl = topk_kl(g, w)
                agree = (g.argmax(-1) == w.argmax(-1)).float().mean()
                print(f"{name} [{lo}, {hi}): top20 KL mean {kl.mean():.6f} max {kl.max():.4f}, top-1 agree {agree:.4f}",
                      flush=True)
        if a.out:
            torch.save(saved, a.out)
        return
    ids = a.ids
    if ids.startswith("@"):
        with open(ids[1:]) as f:
            ids = json.load(f)
    else:
        ids = [int(t) for t in ids.split(",")]
    dump = {} if a.dump else None
    logits = run(ids, dump).to(m.dev)
    out = {"ids": ids, "logits": logits.cpu()}
    gen = []
    nxt = int(logits[-1].argmax())
    for _ in range(a.greedy):
        gen.append(nxt)
        nxt = int(m.step([nxt])[-1].argmax())
    if a.greedy:
        out["greedy"] = gen
        print("greedy", gen)
    if dump is not None:
        out["dump"] = dump
    if a.out:
        torch.save(out, a.out)
    print("last-row top5", torch.topk(logits[-1], 5))


if __name__ == "__main__":
    main()
