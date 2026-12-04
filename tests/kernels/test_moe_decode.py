"""Few-token latent experts on every weight format (engine/cuda/moe_decode.cu, lx_moe_experts_decode).

The contract of lx_moe_experts (kernels.h): out[t] = sum_k w[t, k] * down[e] @ (silu(gate_up[e][:I] @ x)
* (gate_up[e][I:] @ x)), with the intermediate rounded to bf16. The stacks are random in their format
(formats.py); the reference is float64 on the exact values the bytes stand for, and it rounds the
intermediate to bf16 the way the kernel does, so only float32 accumulation is left to differ.
"""

import ctypes

import pytest
import torch
import torch.nn.functional as F

from conftest import close
from formats import FORMATS, W_BF16, W_FP8, W_INT8, W_NVFP4, stack_weight

METIS = (1024, 512, 4)  # L, I, top_k of Praxis
METIS17 = (512, 896, 16)  # L, I and slots of Metis-1.7's first pass, the slots it leaves empty null (id -1)


def workspace_bytes(lx, T, I, top_k):
    fn = lx.lib.lx_moe_decode_workspace_bytes
    fn.restype = ctypes.c_int64
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    return fn(T, I, top_k)


def experts_reference(latent, ids, weights, gu, dn):
    """float64 experts on the stacks' dense values (gu [E, 2I, L], dn [E, L, I]); intermediate in bf16."""
    I = gu.shape[1] // 2
    x = latent.double()
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float64, device=x.device)
    for e in ids.unique().tolist():
        if e < 0:
            continue  # a null slot: no expert, nothing in the sum
        for k in range(ids.shape[1]):
            rows = (ids[:, k] == e).nonzero().squeeze(1)
            if rows.numel() == 0:
                continue
            xe = x[rows]
            mid = (F.silu(xe @ gu[e, :I].T) * (xe @ gu[e, I:].T)).to(torch.bfloat16).double()
            out.index_add_(0, rows, weights[rows, k].double()[:, None] * (mid @ dn[e].T))
    return out


def run_decode(lx, latent, ids, weights, gu_w, dn_w, I, top_k):
    """The kernel in a workspace of exactly the reported size, filled with NaN bytes first."""
    T, L = latent.shape
    nbytes = workspace_bytes(lx, T, I, top_k)
    assert nbytes >= 2 * T * top_k * I, "workspace smaller than the bf16 intermediates it holds"
    ws = torch.full((nbytes,), 255, dtype=torch.uint8, device="cuda")
    out = torch.full((T, L), float("nan"), device="cuda")
    gu_lx, dn_lx = ctypes.pointer(gu_w.lx()), ctypes.pointer(dn_w.lx())
    lx("moe_experts_decode", latent, ids, weights, gu_lx, dn_lx, out, ws, T, L, I, top_k)
    return out


def check(lx, latent, ids, weights, gu_w, dn_w, I, top_k):
    out = run_decode(lx, latent, ids, weights, gu_w, dn_w, I, top_k)
    want = experts_reference(latent, ids, weights, gu_w.dense, dn_w.dense)
    scale = want.abs().max().item()
    close(out, want.float(), atol=1e-3 * scale, rtol=1e-3)
    return out


def make_inputs(T, E, L, I, top_k, seed, pool=None):
    torch.manual_seed(seed)
    latent = torch.randn(T, L, device="cuda").to(torch.bfloat16).contiguous()
    if pool is None:
        ids = torch.rand(T, E, device="cuda").argsort(-1)[:, :top_k]
    else:
        ids = pool[torch.rand(T, len(pool), device="cuda").argsort(-1)[:, :top_k]]
    ids = ids.to(torch.int32).contiguous()
    weights = torch.softmax(torch.randn(T, top_k, device="cuda"), -1).contiguous()
    return latent, ids, weights


@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("T", [1, 2, 4, 8, 16, 64])
def test_metis_shapes(lx, T, fmt):
    L, I, top_k = METIS
    E = 32
    gu = stack_weight(FORMATS[fmt], E, 2 * I, L, seed=T + 1)
    dn = stack_weight(FORMATS[fmt], E, L, I, seed=T + 2)
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=T * 13)
    check(lx, latent, ids, weights, gu, dn, I, top_k)


@pytest.mark.parametrize("fmt", list(FORMATS))
@pytest.mark.parametrize("T", [1, 8])
def test_metis17_slots(lx, T, fmt):
    # Sixteen slots a token, some of them null: every backend takes what Metis-1.7's decode step passes.
    L, I, top_k = METIS17
    E = 64
    gu = stack_weight(FORMATS[fmt], E, 2 * I, L, seed=T + 51)
    dn = stack_weight(FORMATS[fmt], E, L, I, seed=T + 52)
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=T * 17)
    ids[:, 1::3] = -1
    check(lx, latent, ids, weights, gu, dn, I, top_k)


@pytest.mark.parametrize(
    "T,E,L,I,top_k",
    [
        (1, 1, 16, 16, 1),
        (3, 5, 48, 32, 2),
        (5, 9, 64, 48, 3),
        (8, 8, 32, 64, 8),  # top_k at the register limit
        (2, 6, 1024, 16, 4),  # a short intermediate: the stage 2 rows are one lane word each
    ],
)
@pytest.mark.parametrize("fmt", list(FORMATS))
def test_odd_shapes(lx, T, E, L, I, top_k, fmt):
    gu = stack_weight(FORMATS[fmt], E, 2 * I, L, seed=E + 3)
    dn = stack_weight(FORMATS[fmt], E, L, I, seed=E + 4)
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=T + E)
    check(lx, latent, ids, weights, gu, dn, I, top_k)


@pytest.mark.parametrize("gu_fmt,dn_fmt", [("nvfp4", "fp8"), ("fp8", "nvfp4"), ("int8", "bf16"), ("bf16", "nvfp4")])
def test_mixed_formats_per_stack(lx, gu_fmt, dn_fmt):
    # Gate/up and down are separate stacks, each in its own format.
    T, E = 4, 16
    L, I, top_k = METIS
    gu = stack_weight(FORMATS[gu_fmt], E, 2 * I, L, seed=21)
    dn = stack_weight(FORMATS[dn_fmt], E, L, I, seed=22)
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=23)
    check(lx, latent, ids, weights, gu, dn, I, top_k)


def test_repeated_experts(lx):
    # Tokens share a small pool of experts: most expert rows are read by several pairs.
    T, E = 8, 128
    L, I, top_k = METIS
    gu = stack_weight(W_NVFP4, E, 2 * I, L, seed=31)
    dn = stack_weight(W_NVFP4, E, L, I, seed=32)
    pool = torch.randperm(E, device="cuda")[:6]
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=33, pool=pool)
    check(lx, latent, ids, weights, gu, dn, I, top_k)


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_deterministic_and_token_independent(lx, fmt):
    # No atomics: the same inputs give bit-identical outputs, and a token's row does not depend on the others.
    T, E = 8, 32
    L, I, top_k = METIS
    gu = stack_weight(FORMATS[fmt], E, 2 * I, L, seed=41)
    dn = stack_weight(FORMATS[fmt], E, L, I, seed=42)
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=43)
    first = run_decode(lx, latent, ids, weights, gu, dn, I, top_k)
    second = run_decode(lx, latent, ids, weights, gu, dn, I, top_k)
    assert torch.equal(first, second)
    head = run_decode(lx, latent[:1], ids[:1], weights[:1], gu, dn, I, top_k)
    assert torch.equal(head, first[:1])


def test_rejects_more_than_64_tokens(lx):
    # The decode kernel is for a decode step's tokens, up to 64 sequences; larger steps belong to the grouped kernel.
    T, E = 65, 8
    L, I, top_k = METIS
    gu = stack_weight(W_BF16, E, 2 * I, L, seed=51)
    dn = stack_weight(W_BF16, E, L, I, seed=52)
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=53)
    nbytes = workspace_bytes(lx, T, I, top_k)
    ws = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    out = torch.empty(T, L, device="cuda")
    fn = lx.lib.lx_moe_experts_decode
    fn.restype = ctypes.c_int
    status = fn(
        ctypes.c_void_p(latent.data_ptr()), ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(weights.data_ptr()),
        ctypes.pointer(gu.lx()), ctypes.pointer(dn.lx()), ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(ws.data_ptr()), T, L, I, top_k, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
    )
    assert status != 0  # rejected before any launch


def test_global_is_per_expert(lx):
    # Each expert reads its own NVFP4 global. The down global enters linearly: doubling expert 1's down
    # global doubles the output exactly, and expert 3, which has weight 0, changes nothing.
    T, E = 1, 4
    L, I, top_k = METIS
    gu = stack_weight(W_NVFP4, E, 2 * I, L, seed=61)
    dn = stack_weight(W_NVFP4, E, L, I, seed=62)
    latent, _, _ = make_inputs(T, E, L, I, 2, seed=63)
    ids = torch.tensor([[1, 3]], dtype=torch.int32, device="cuda")
    weights = torch.tensor([[1.0, 0.0]], device="cuda")
    base = run_decode(lx, latent, ids, weights, gu, dn, I, 2)
    dn.expert_global[3] *= 2.0
    assert torch.equal(run_decode(lx, latent, ids, weights, gu, dn, I, 2), base)
    dn.expert_global[1] *= 2.0
    assert torch.equal(run_decode(lx, latent, ids, weights, gu, dn, I, 2), base * 2.0)


def test_bf16x_stacks_run_the_lossless_experts(lx):
    # Both stacks lossless: lx_moe_experts_decode is lx_moe_experts_bf16x bit for bit, and that is the
    # expert mixture of the bf16 stacks the encodings came from.
    from test_bf16x import encode
    from formats import LxWeight, W_BF16X

    T, E, L, I, top_k = 4, 8, 256, 128, 2
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=21)
    gu = stack_weight(W_BF16, E, 2 * I, L, seed=5)
    dn = stack_weight(W_BF16, E, L, I, seed=6)
    gu_enc, dn_enc = encode(lx, gu.data), encode(lx, dn.data)
    gu_lw = LxWeight(type=W_BF16X, data=gu_enc.data_ptr(), scale=None, global_=1.0, expert_global=None)
    dn_lw = LxWeight(type=W_BF16X, data=dn_enc.data_ptr(), scale=None, global_=1.0, expert_global=None)
    nbytes = workspace_bytes(lx, T, I, top_k)
    ws = torch.full((nbytes,), 255, dtype=torch.uint8, device="cuda")
    out = torch.full((T, L), float("nan"), device="cuda")
    lx("moe_experts_decode", latent, ids, weights, ctypes.pointer(gu_lw), ctypes.pointer(dn_lw), out, ws, T, L, I, top_k)
    direct = torch.full((T, L), float("nan"), device="cuda")
    ws2 = torch.full((nbytes,), 255, dtype=torch.uint8, device="cuda")
    lx("moe_experts_bf16x", latent, ids, weights, gu_enc, dn_enc, direct, ws2, T, L, I, top_k)
    assert torch.equal(out, direct)
    want = experts_reference(latent, ids, weights, gu.dense, dn.dense)
    close(out, want.float(), atol=1e-3 * want.abs().max().item(), rtol=1e-3)


def test_mixed_lossless_pair_is_refused(lx):
    # A lossless gate/up stack with a stack of another format has no kernel: the call says so.
    from test_bf16x import encode
    from formats import LxWeight, W_BF16X

    T, E, L, I, top_k = 2, 4, 128, 64, 2
    latent, ids, weights = make_inputs(T, E, L, I, top_k, seed=23)
    gu = stack_weight(W_BF16, E, 2 * I, L, seed=5)
    dn = stack_weight(W_BF16, E, L, I, seed=6)
    gu_enc = encode(lx, gu.data)
    gu_lw = LxWeight(type=W_BF16X, data=gu_enc.data_ptr(), scale=None, global_=1.0, expert_global=None)
    ws = torch.zeros(workspace_bytes(lx, T, I, top_k), dtype=torch.uint8, device="cuda")
    out = torch.zeros(T, L, device="cuda")
    status = lx.lib.lx_moe_experts_decode(
        ctypes.c_void_p(latent.data_ptr()), ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(weights.data_ptr()),
        ctypes.pointer(gu_lw), ctypes.pointer(dn.lx()), ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(ws.data_ptr()), T, L, I, top_k, None)
    assert status == 801  # cudaErrorNotSupported


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_rows_do_not_depend_on_the_batch(lx, fmt):
    # Batch invariance, as the GEMV rule has it: a token's row is the same bits whatever batch it is in. Each
    # token of a batch of T (1 to 8, and decode steps of up to 64 sequences) equals that token run alone at T = 1, on
    # the Praxis expert stacks (E = 128).
    L, I, top_k = METIS
    E = 128
    gu = stack_weight(FORMATS[fmt], E, 2 * I, L, seed=51, reference=False)
    dn = stack_weight(FORMATS[fmt], E, L, I, seed=52, reference=False)
    latent, ids, weights = make_inputs(64, E, L, I, top_k, seed=53)
    alone = torch.cat(
        [run_decode(lx, latent[t : t + 1], ids[t : t + 1], weights[t : t + 1], gu, dn, I, top_k) for t in range(64)]
    )
    for T in [*range(1, 9), 12, 16, 33, 64]:
        out = run_decode(lx, latent[:T], ids[:T], weights[:T], gu, dn, I, top_k)
        for t in range(T):
            assert torch.equal(out[t], alone[t]), f"token {t} of a T={T} batch differs from the token alone"


@pytest.mark.parametrize("fmt", list(FORMATS))
def test_shared_experts_keep_their_bits(lx, fmt):
    # Every token on the same ten experts, sixteen slots with null ones among them (Metis-1.7's second pass): the
    # gate/up stage reads a shared expert's rows once for all its pairs, and each token's row is still the bits of
    # the token alone.
    L, I, top_k = 512, 896, 16  # Metis-1.7
    E = 64
    gu = stack_weight(FORMATS[fmt], E, 2 * I, L, seed=61, reference=False)
    dn = stack_weight(FORMATS[fmt], E, L, I, seed=62, reference=False)
    torch.manual_seed(63)
    pool = torch.randperm(E, device="cuda")[:10]
    latent = torch.randn(8, L, device="cuda").to(torch.bfloat16).contiguous()
    ids = torch.full((8, top_k), -1, dtype=torch.int32, device="cuda")
    for t in range(8):
        n = 6 + t % 5
        ids[t, :n] = pool[torch.randperm(10, device="cuda")[:n]].to(torch.int32)
    weights = torch.softmax(torch.randn(8, top_k, device="cuda"), -1).contiguous()
    alone = torch.cat(
        [run_decode(lx, latent[t : t + 1], ids[t : t + 1], weights[t : t + 1], gu, dn, I, top_k) for t in range(8)]
    )
    out = run_decode(lx, latent, ids, weights, gu, dn, I, top_k)
    for t in range(8):
        assert torch.equal(out[t], alone[t]), f"token {t} differs from the token alone"
