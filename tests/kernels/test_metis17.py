"""Metis-1.7's kernels (engine/cuda/metis17.cu, kernels.h "Metis-1.7") against plain PyTorch written from the model's
reference semantics (tools/m17_ref.py), and the routed-expert kernels' null slots."""

import ctypes
import math

import pytest
import torch
import torch.nn.functional as F

from conftest import DEVICE, close

F32, BF16 = 0, 1


class Step(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("tok_seq", "tok_pos", "cu", "slots", "start", "has_state")]


class Mamba(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("dt_bias", "B_norm", "C_norm", "B_bias", "C_bias", "D", "gate_w")]


class Cache(ctypes.Structure):
    _fields_ = [
        ("window", ctypes.c_void_p),
        ("raw", ctypes.c_void_p),
        ("blocks", ctypes.c_void_p),
        ("index", ctypes.c_void_p),
        ("ring", ctypes.c_int),
        ("raw_width", ctypes.c_int),
        ("cap", ctypes.c_int),
        ("ratio", ctypes.c_int),
        ("pos_bias", ctypes.c_void_p),
        ("kv_norm", ctypes.c_void_p),
        ("idx_bias", ctypes.c_void_p),
        ("idx_norm", ctypes.c_void_p),
    ]


def ptr(t):
    return None if t is None else t.data_ptr()


class StepMeta:
    """The step's metadata on the device, for sequences given as (slot, start, length)."""

    def __init__(self, seqs):
        tok_seq, tok_pos, cu = [], [], [0]
        for i, (slot, start, n) in enumerate(seqs):
            tok_seq += [i] * n
            tok_pos += list(range(start, start + n))
            cu.append(cu[-1] + n)
        i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=DEVICE)
        self.t = dict(
            tok_seq=i32(tok_seq), tok_pos=i32(tok_pos), cu=i32(cu), slots=i32([s for s, _, _ in seqs]),
            start=i32([st for _, st, _ in seqs]), has_state=i32([int(st > 0) for _, st, _ in seqs]),
        )
        self.s = Step(**{k: ptr(v) for k, v in self.t.items()})
        self.T = cu[-1]
        self.n = len(seqs)


def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


# ---- hyper-connections -------------------------------------------------------------------------


def mhc_reference(streams, proj, base, alpha, iters, norm_w, eps, scale):
    T = streams.shape[0]
    x = streams.double().reshape(T, -1)
    rinv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    a = alpha.double()
    sc = torch.cat([a[0].expand(16), a[1].expand(4), a[2].expand(4)])
    raw = base.double() + sc * rinv * proj.double()
    log_m = raw[:, :16].reshape(T, 4, 4) + 2.0 * torch.eye(4, device=streams.device, dtype=torch.float64)
    for _ in range(iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    M = torch.exp(log_m)
    read = torch.softmax(raw[:, 16:20], -1)
    write = torch.softmax(raw[:, 20:24], -1)
    mixed = torch.einsum("toi,tid->tod", M, streams.double())
    src = torch.einsum("ti,tid->td", read, streams.double())
    return mixed, rms(src, norm_w.double(), eps), scale * write


@pytest.mark.parametrize("T,D,iters", [(1, 1536, 20), (7, 1536, 20), (300, 1536, 8), (3, 256, 20)])
def test_mhc_read(lx, T, D, iters):
    g = torch.Generator(DEVICE).manual_seed(T)
    streams = torch.randn(T, 4, D, device=DEVICE, generator=g)
    proj = torch.randn(T, 24, device=DEVICE, generator=g) * 3
    base = torch.randn(24, device=DEVICE, generator=g)
    alpha = torch.rand(3, device=DEVICE, generator=g)
    norm_w = (1 + 0.1 * torch.randn(D, device=DEVICE, generator=g)).to(torch.bfloat16)
    h = torch.empty(T, D, device=DEVICE)
    write = torch.empty(T, 4, device=DEVICE)
    want_mixed, want_h, want_w = mhc_reference(streams, proj, base, alpha, iters, norm_w.float(), 1e-6, 0.5)
    lx("m17_mhc_read", streams, proj, 24, base, alpha, iters, norm_w, 1e-6, h, F32, write, 0.5, T, D)
    close(streams, want_mixed, atol=1e-4, rtol=1e-4)
    close(h, want_h, atol=1e-4, rtol=1e-4)
    close(write, want_w, atol=1e-6, rtol=1e-5)


def test_mhc_write_and_final(lx):
    T, D = 5, 1536
    g = torch.Generator(DEVICE).manual_seed(1)
    streams = torch.randn(T, 4, D, device=DEVICE, generator=g)
    write = torch.rand(T, 4, device=DEVICE, generator=g)
    update = torch.randn(T, D, device=DEVICE, generator=g)
    gate = torch.randn(D, device=DEVICE, generator=g)
    src = torch.randn(T, 4, D, device=DEVICE, generator=g)
    save = torch.empty(T, 4, D, device=DEVICE)
    want_save = streams + write[:, :, None] * update[:, None, :]
    want = want_save + gate * src
    lx("m17_mhc_write", streams, write, update, save, gate, src, T, D)
    close(save, want_save, atol=1e-6)
    close(streams, want, atol=1e-5)
    exit_ = torch.randn(T, D, device=DEVICE, generator=g)
    out = torch.empty(T, D, device=DEVICE)
    lx("m17_final", streams, gate, exit_, out, T, D)
    close(out, streams.mean(1) + gate * exit_, atol=1e-5)


# ---- Mamba-3 -----------------------------------------------------------------------------------


H, P, N, R = 8, 64, 128, 32


def mamba_params(g):
    bf = lambda t: t.to(torch.bfloat16)
    return dict(
        dt_bias=torch.randn(H, device=DEVICE, generator=g) * 0.5 - 1.0,
        B_norm=bf(1 + 0.1 * torch.randn(N, device=DEVICE, generator=g)),
        C_norm=bf(1 + 0.1 * torch.randn(N, device=DEVICE, generator=g)),
        B_bias=torch.randn(H, N, device=DEVICE, generator=g) * 0.1,
        C_bias=torch.randn(H, N, device=DEVICE, generator=g) * 0.1,
        D=torch.randn(H, device=DEVICE, generator=g),
        gate_w=bf(1 + 0.1 * torch.randn(H * P, device=DEVICE, generator=g)),
    )


def mamba_reference(zx, ctrl, prm, eps, state=None):
    """The reference's recurrence over one sequence (tools/m17_ref.py, mamba3), from `state` or empty."""
    dev = zx.device
    T = zx.shape[0]
    z, xv = zx[:, : H * P].double(), zx[:, H * P :].double()
    c = ctrl.double()
    B, C = c[:, :N], c[:, N : 2 * N]
    dd_dt, dd_a = c[:, 2 * N : 2 * N + H], c[:, 2 * N + H : 2 * N + 2 * H]
    trap, ang = c[:, 2 * N + 2 * H : 2 * N + 3 * H], c[:, 2 * N + 3 * H : 2 * N + 3 * H + R]
    p = {k: v.double() for k, v in prm.items()}
    Bn, Cn = rms(B, p["B_norm"], eps), rms(C, p["C_norm"], eps)
    dt = F.softplus(dd_dt + p["dt_bias"], threshold=20.0)
    a = -(dd_a.clamp_min(0.0) + 1.0 / (1.0 - dd_a.clamp_max(0.0))).clamp_min(1e-4)
    sig = torch.sigmoid(trap)
    q = Cn[:, None, :] + p["C_bias"][None]
    k = Bn[:, None, :] + p["B_bias"][None]
    v = xv.reshape(T, H, P)
    if state is None:
        z64 = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
        state = dict(angle=z64(H, R), ssm=z64(H, P, N), k=z64(H, N), v=z64(H, P))
    st = dict(state)
    ys = []
    for t in range(T):
        th = st["angle"] + torch.tanh(ang[t])[None, :] * math.pi * dt[t][:, None]
        th = th - 2 * math.pi * torch.floor(th / (2 * math.pi))
        st["angle"] = th
        cs, sn = torch.cos(th), torch.sin(th)

        def rot(u):
            u0, u1 = u[:, 0 : 2 * R : 2], u[:, 1 : 2 * R : 2]
            r = torch.stack((u0 * cs - u1 * sn, u0 * sn + u1 * cs), dim=-1).reshape(H, 2 * R)
            return torch.cat((r, u[:, 2 * R :]), dim=-1)

        qr, kr = rot(q[t]), rot(k[t])
        decay = torch.exp(a[t] * dt[t])
        st["ssm"] = (
            decay[:, None, None] * st["ssm"]
            + (decay * dt[t] * (1 - sig[t]))[:, None, None] * st["v"][:, :, None] * st["k"][:, None, :]
            + (sig[t] * dt[t])[:, None, None] * v[t][:, :, None] * kr[:, None, :]
        )
        st["k"], st["v"] = kr, v[t]
        ys.append(torch.einsum("hpn,hn->hp", st["ssm"], qr) + p["D"][:, None] * v[t])
    y = torch.stack(ys).reshape(T, H, P)
    yn = rms(y, None, eps).reshape(T, H * P) * p["gate_w"]
    return yn * F.silu(z), st


@pytest.mark.parametrize("chunks", [[37], [1] * 6, [20, 1, 1, 15]])
def test_mamba3(lx, chunks):
    g = torch.Generator(DEVICE).manual_seed(len(chunks))
    T = sum(chunks)
    ctrl_w = 2 * N + 3 * H + R
    zx = torch.randn(T, 2 * H * P, device=DEVICE, generator=g)
    ctrl = torch.randn(T, ctrl_w, device=DEVICE, generator=g)
    prm = mamba_params(g)
    want, _ = mamba_reference(zx, ctrl, prm, 1e-5)
    m = Mamba(**{k: ptr(v) for k, v in prm.items()})
    slots, slot = 3, 2
    angle = torch.full((slots, H, R), float("nan"), device=DEVICE)  # a fresh sequence must not read old state
    ssm = torch.full((slots, H, P, N), float("nan"), device=DEVICE)
    k = torch.full((slots, H, N), float("nan"), device=DEVICE)
    v = torch.full((slots, H, P), float("nan"), device=DEVICE)
    out = torch.empty(T, H * P, device=DEVICE)
    at = 0
    for n in chunks:
        step = StepMeta([(slot, at, n)])
        zc, cc, oc = zx[at : at + n].contiguous(), ctrl[at : at + n].contiguous(), torch.empty(n, H * P, device=DEVICE)
        lx("m17_mamba3", zc, 2 * H * P, cc, ctrl_w, ctypes.byref(m), angle, ssm, k, v, ctypes.byref(step.s), 1, oc,
           F32, H, 1e-5)
        out[at : at + n] = oc
        at += n
    close(out, want, atol=2e-3, rtol=2e-3)


def test_mamba3_two_sequences(lx):
    """Two sequences in one step, one continuing its state: each matches its own run."""
    g = torch.Generator(DEVICE).manual_seed(7)
    ctrl_w = 2 * N + 3 * H + R
    prm = mamba_params(g)
    m = Mamba(**{k: ptr(v) for k, v in prm.items()})
    angle = torch.zeros(2, H, R, device=DEVICE)
    ssm = torch.zeros(2, H, P, N, device=DEVICE)
    k = torch.zeros(2, H, N, device=DEVICE)
    v = torch.zeros(2, H, P, device=DEVICE)
    za, ca = torch.randn(9, 2 * H * P, device=DEVICE, generator=g), torch.randn(9, ctrl_w, device=DEVICE, generator=g)
    zb, cb = torch.randn(4, 2 * H * P, device=DEVICE, generator=g), torch.randn(4, ctrl_w, device=DEVICE, generator=g)
    # slot 1 takes a's first 5 tokens alone
    step = StepMeta([(1, 0, 5)])
    o = torch.empty(5, H * P, device=DEVICE)
    lx("m17_mamba3", za[:5].contiguous(), 2 * H * P, ca[:5].contiguous(), ctrl_w, ctypes.byref(m), angle, ssm, k, v,
       ctypes.byref(step.s), 1, o, F32, H, 1e-5)
    # then a's last 4 (continuing) beside b's 4 (fresh, slot 0)
    step = StepMeta([(1, 5, 4), (0, 0, 4)])
    z = torch.cat((za[5:], zb)).contiguous()
    c = torch.cat((ca[5:], cb)).contiguous()
    o = torch.empty(8, H * P, device=DEVICE)
    lx("m17_mamba3", z, 2 * H * P, c, ctrl_w, ctypes.byref(m), angle, ssm, k, v, ctypes.byref(step.s), 2, o, F32, H, 1e-5)
    want_a, _ = mamba_reference(za, ca, prm, 1e-5)
    want_b, _ = mamba_reference(zb, cb, prm, 1e-5)
    close(o[:4], want_a[5:], atol=2e-3, rtol=2e-3)
    close(o[4:], want_b, atol=2e-3, rtol=2e-3)


# ---- attention ---------------------------------------------------------------------------------


def rope_tail(x, pos, theta=100000.0):
    """Rotate-halves RoPE on the last 64 dims of x [..., T, H, 256] at positions pos [T] (base context)."""
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, device=x.device, dtype=torch.float64) / 64))
    ang = pos.double()[:, None] * inv[None, :]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    body, tail = x[..., :192], x[..., 192:]
    x1, x2 = tail[..., :32], tail[..., 32:]
    return torch.cat((body, x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class AttnLayer:
    def __init__(self, kind, g):
        self.csa = kind == "csa"
        self.ratio = 4 if self.csa else 128
        self.C = 1024 if self.csa else 512
        self.width = 768 + self.C + (256 if self.csa else 0)
        bf = lambda t: t.to(torch.bfloat16)
        self.q_norm = bf(1 + 0.1 * torch.randn(512, device=DEVICE, generator=g))
        self.kv_norm = bf(1 + 0.1 * torch.randn(256, device=DEVICE, generator=g))
        self.q_head_norm = bf(1 + 0.1 * torch.randn(256, device=DEVICE, generator=g))
        shape = (2, 4, 256) if self.csa else (128, 256)
        self.pos_bias = bf(torch.randn(*shape, device=DEVICE, generator=g) * 0.5)
        self.sink = torch.randn(16, device=DEVICE, generator=g)
        self.idx_norm = bf(1 + 0.1 * torch.randn(64, device=DEVICE, generator=g)) if self.csa else None
        self.idx_bias = bf(torch.randn(2, 4, 64, device=DEVICE, generator=g) * 0.5) if self.csa else None
        inv = 1.0 / (100000.0 ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))
        ramp = ((4096 / (2 * math.pi / inv)) - 1.0).div(31.0).clamp(0, 1)
        self.rope = torch.cat((inv, ramp)).float().to(DEVICE)

    def cache(self, slots, capacity):
        ring = 8 if self.csa else 128
        rw = self.C + (256 if self.csa else 0)
        cap = capacity // self.ratio + 1
        self.t = dict(
            window=torch.zeros(slots, 128, 256, dtype=torch.bfloat16, device=DEVICE),
            raw=torch.zeros(slots, ring, rw, device=DEVICE),
            blocks=torch.zeros(slots, cap, 256, dtype=torch.bfloat16, device=DEVICE),
            index=torch.zeros(slots, cap, 64, dtype=torch.bfloat16, device=DEVICE) if self.csa else None,
        )
        return Cache(
            window=ptr(self.t["window"]), raw=ptr(self.t["raw"]), blocks=ptr(self.t["blocks"]), index=ptr(self.t["index"]),
            ring=ring, raw_width=rw, cap=cap, ratio=self.ratio, pos_bias=ptr(self.pos_bias), kv_norm=ptr(self.kv_norm),
            idx_bias=ptr(self.idx_bias), idx_norm=ptr(self.idx_norm),
        )

    def reference(self, proj, qfull, upto):
        """Every token's attention output for one sequence whose rows are proj [T, width], qfull [T, 4096], from
        position 0; keys and blocks rounded to bf16 as the cache holds them."""
        T = proj.shape[0]
        p = proj.double()
        pos = torch.arange(T, device=DEVICE)
        key = rms(p[:, 512:768], self.kv_norm.double()).to(torch.bfloat16).double()
        keys = rope_tail(key[:, None, :], pos)[:, 0]
        comp = p[:, 768 : 768 + self.C]
        pb = self.pos_bias.double()
        blocks = []
        while (len(blocks) + 1) * self.ratio <= T:
            b = len(blocks)
            if not self.csa:
                rows = comp[b * self.ratio : (b + 1) * self.ratio].reshape(self.ratio, 2, 256)
                w = torch.softmax(rows[:, 0] + pb, dim=0)
                pooled = (w * rows[:, 1]).sum(0)
            else:

                def series(lo, s):
                    rr = [comp[i, s * 512 : (s + 1) * 512] if i >= 0 else torch.zeros(512, device=DEVICE, dtype=torch.float64)
                          for i in range(lo, lo + 4)]
                    rr = torch.stack(rr).reshape(4, 2, 256)
                    w = torch.softmax(rr[:, 0] + pb[s], dim=0)
                    return (w * rr[:, 1]).sum(0)

                pooled = 0.5 * (series(b * 4, 0) + series(b * 4 - 2, 1))
            blocks.append(rms(pooled, self.kv_norm.double()).to(torch.bfloat16).double())
        nb = len(blocks)
        bk = rope_tail(torch.stack(blocks)[:, None, :], torch.arange(nb, device=DEVICE))[:, 0] if nb else None
        q = rope_tail(rms(qfull.double().reshape(T, 16, 256), self.q_head_norm.double()), pos)
        outs = []
        for t in range(T):
            lo = max(0, t - 127)
            kk = keys[lo : t + 1]
            b_hi = t // self.ratio
            b_lo = max(0, ((t // 128) + 1) * 32 - 128) if self.csa else 0
            if nb and b_hi > b_lo:
                kk = torch.cat((kk, bk[b_lo:b_hi]))
            s = (q[t] @ kk.t()) / 16.0
            s = torch.cat((s, self.sink.double()[:, None]), -1)
            outs.append(torch.softmax(s, -1)[:, :-1] @ kk)
        return torch.stack(outs).reshape(T, 4096), key


@pytest.mark.parametrize("kind,chunks", [("hca", [300]), ("hca", [200, 1, 1, 60, 1]), ("csa", [61]),
                                         ("csa", [30, 1, 1, 1, 9]), ("csa", [700, 3])])
def test_attention(lx, kind, chunks):
    g = torch.Generator(DEVICE).manual_seed(len(chunks) + (kind == "csa"))
    layer = AttnLayer(kind, g)
    T = sum(chunks)
    proj = torch.randn(T, layer.width, device=DEVICE, generator=g)
    qfull = torch.randn(T, 4096, device=DEVICE, generator=g)
    want, want_key = layer.reference(proj, qfull, T)
    cache = layer.cache(2, 4096)
    slot = 1
    out = torch.empty(T, 4096, device=DEVICE)
    at = 0
    for n in chunks:
        step = StepMeta([(slot, at, n)])
        pr = proj[at : at + n].contiguous()
        q_lat = torch.empty(n, 512, dtype=torch.bfloat16, device=DEVICE)
        key = torch.empty(n, 256, dtype=torch.bfloat16, device=DEVICE)
        lx("m17_attn_prep", pr, layer.width, layer.q_norm, layer.kv_norm, 1e-6, q_lat, key, n)
        close(q_lat, rms(pr[:, :512].double(), layer.q_norm.double()), atol=2e-2, rtol=1e-2)
        close(key, want_key[at : at + n], atol=1e-2, rtol=1e-2)
        max_blocks = n // layer.ratio + 1
        lx("m17_attn_pool", pr, layer.width, ctypes.byref(cache), ctypes.byref(step.s), 1, max_blocks, 1e-6)
        o = torch.empty(n, 4096, device=DEVICE)
        lx("m17_attention", qfull[at : at + n].contiguous(), layer.q_head_norm, 1e-6, key, ctypes.byref(cache), layer.sink,
           layer.rope, 128, None, 0, ctypes.byref(step.s), o, n)
        lx("m17_attn_store", pr, layer.width, key, ctypes.byref(cache), ctypes.byref(step.s), n)
        out[at : at + n] = o
        at += n
    close(out, want, atol=2e-3, rtol=2e-3)


# ---- routing, the n-gram gate --------------------------------------------------------------------


def route_reference(logits, bias, slots, top_k, null_bias, E):
    lg = logits.to(torch.bfloat16).double()
    sig = torch.sigmoid(lg[:, :E])
    score = sig + bias.double()
    # ties: lower index first (topk on score, then a stable sort)
    order = torch.sort(score, dim=-1, descending=True, stable=True).indices[:, :slots]
    chosen = sig.gather(1, order)
    if slots == top_k:
        return order, chosen / chosen.sum(-1, keepdim=True)
    null = torch.sigmoid(lg[:, E])
    real = (score.gather(1, order) - null[:, None]) > null_bias
    c = chosen * real
    mass = c.sum(-1) + (slots - real.sum(-1)) * null
    ids = torch.where(real, order, torch.full_like(order, -1))
    return ids, c / mass[:, None]


@pytest.mark.parametrize(
    "T,slots,top_k,width,null_bias",
    [(1, 8, 8, 8, 0.0), (37, 8, 8, 8, 0.0), (5, 16, 8, 16, 0.0), (300, 16, 8, 16, 0.05), (3, 8, 8, 16, 0.0),
     (70, 8, 8, 16, 0.0)],
)
def test_route(lx, T, slots, top_k, width, null_bias):
    E = 320
    g = torch.Generator(DEVICE).manual_seed(T + slots)
    logits = torch.randn(T, E + 1, device=DEVICE, generator=g) * 2
    logits[:, E] = torch.randn(T, device=DEVICE, generator=g) * 0.3 + 3.5  # a strong null: some slots are null
    bias = torch.randn(E, device=DEVICE, generator=g) * 0.05
    # rows wider than the slots (the offload runtime's 16): the columns past the slots must come back null
    ids = torch.full((T, width), 7, dtype=torch.int32, device=DEVICE)
    w = torch.full((T, width), 9.0, device=DEVICE)
    lx("m17_route", logits, E + 1, bias, ids, w, T, E, slots, top_k, width, null_bias)
    want_ids, want_w = route_reference(logits, bias, slots, top_k, null_bias, E)
    assert torch.equal(ids[:, :slots].long(), want_ids), "the routed ids differ"
    close(w[:, :slots], want_w, atol=1e-6, rtol=1e-5)
    assert (ids[:, slots:] == -1).all() and (w[:, slots:] == 0).all(), "the columns past the slots are not null"
    if slots > top_k:
        assert (ids < 0).any(), "the test means to cover null slots"


def test_engram(lx):
    T, D = 6, 1536
    g = torch.Generator(DEVICE).manual_seed(3)
    h = torch.randn(T, D, device=DEVICE, generator=g).to(torch.bfloat16)
    kv = torch.randn(T, 2 * D, device=DEVICE, generator=g)
    qw = (1 + 0.1 * torch.randn(D, device=DEVICE, generator=g)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(D, device=DEVICE, generator=g)).to(torch.bfloat16)
    hd = h.double()
    a = torch.sigmoid((rms(hd, qw.double()) * rms(kv[:, :D].double(), kw.double())).sum(-1, keepdim=True) / math.sqrt(D))
    want = hd + a * kv[:, D:].double()
    lx("m17_engram", h, BF16, kv, 2 * D, qw, kw, 1e-6, T, D)
    close(h, want, atol=3e-2, rtol=1e-2)


# ---- routed experts with null slots ----------------------------------------------------------------


def experts_reference(latent, ids, weights, gate_up, down):
    out = torch.zeros(latent.shape[0], latent.shape[1], dtype=torch.float64, device=latent.device)
    I = down.shape[2]
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            if e < 0:
                continue
            hgu = gate_up[e].double() @ latent[t].double()
            a = (F.silu(hgu[:I]) * hgu[I:]).to(torch.bfloat16).double()
            out[t] += weights[t, k].double() * (down[e].double() @ a)
    return out


@pytest.mark.parametrize("T", [1, 3, 8, 40])
def test_experts_null_slots(lx, T):
    E, L, I, slots = 32, 512, 896, 16
    g = torch.Generator(DEVICE).manual_seed(T)
    latent = torch.randn(T, L, device=DEVICE, generator=g).to(torch.bfloat16)
    gate_up = (torch.randn(E, 2 * I, L, device=DEVICE, generator=g) * 0.05).to(torch.bfloat16)
    down = (torch.randn(E, L, I, device=DEVICE, generator=g) * 0.05).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=torch.Generator().manual_seed(t))[:slots] for t in range(T)]).int().to(DEVICE)
    real = torch.randint(1, slots + 1, (T,), generator=torch.Generator().manual_seed(T))
    for t in range(T):
        ids[t, int(real[t]):] = -1
    weights = torch.rand(T, slots, device=DEVICE, generator=g)
    weights[ids < 0] = 123.0  # a null slot's weight must not matter
    out = torch.empty(T, L, device=DEVICE)
    want = experts_reference(latent, ids, weights, gate_up, down)
    lib = lx.lib
    if T <= 8:
        lib.lx_moe_decode_workspace_bytes.restype = ctypes.c_int64
        ws = torch.empty(int(lib.lx_moe_decode_workspace_bytes(T, I, slots)), dtype=torch.uint8, device=DEVICE)
        lx("moe_experts_decode_bf16", latent, ids, weights, gate_up, down, out, ws, T, L, I, slots)
        close(out, want, atol=2e-3, rtol=2e-3)
    else:

        class W(ctypes.Structure):
            _fields_ = [("type", ctypes.c_int), ("data", ctypes.c_void_p), ("scale", ctypes.c_void_p),
                        ("global_", ctypes.c_float), ("expert_global", ctypes.c_void_p)]

        gu = W(0, ptr(gate_up), None, 1.0, None)
        dn = W(0, ptr(down), None, 1.0, None)
        lib.lx_moe_grouped_workspace_bytes.restype = ctypes.c_int64
        ws = torch.empty(int(lib.lx_moe_grouped_workspace_bytes(T, L, I, E, slots, 0)), dtype=torch.uint8, device=DEVICE)
        lx("moe_experts_grouped", latent, ids, weights, ctypes.byref(gu), ctypes.byref(dn), 0, out, ws, T, L, I, E, slots)
        close(out, want, atol=3e-3, rtol=3e-3)
