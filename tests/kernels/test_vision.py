"""The vision tower's kernels (kernels.h, "The vision tower"): LayerNorm, GELU and the attention within each tile,
against PyTorch. The backends without them (CPU, HIP) answer LX_ERR_NOT_SUPPORTED or lack the symbol: skipped."""

import pytest
import torch
import torch.nn.functional as F

from conftest import BF16, DEVICE, DTYPE, F32, close


def _has(lx, name):
    return hasattr(lx.lib, "lx_" + name)


@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("y_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows,dim", [(1, 1152), (37, 1152), (5, 100), (3, 4096)])
def test_layernorm(lx, x_dtype, y_dtype, rows, dim):
    if not _has(lx, "layernorm"):
        pytest.skip("backend has no vision kernels")
    torch.manual_seed(0)
    x = (torch.randn(rows, dim, device=DEVICE) * 3 + 1).to(x_dtype)
    w = (torch.rand(dim, device=DEVICE) + 0.5).to(torch.bfloat16)
    b = (torch.randn(dim, device=DEVICE) * 0.1).to(torch.bfloat16)
    y = torch.empty(rows, dim, device=DEVICE, dtype=y_dtype)
    lx("layernorm", x, DTYPE[x_dtype], w, b, y, DTYPE[y_dtype], rows, dim, 1e-6)
    want = F.layer_norm(x.float(), (dim,), w.float(), b.float(), 1e-6)
    if y_dtype == torch.float32:
        close(y, want, atol=2e-5, rtol=1e-5)
    else:
        close(y.float(), want.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("approximate", [0, 1])
@pytest.mark.parametrize("x_dtype,y_dtype", [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.bfloat16),
                                             (torch.float32, torch.float32)])
def test_gelu(lx, approximate, x_dtype, y_dtype):
    if not _has(lx, "gelu"):
        pytest.skip("backend has no vision kernels")
    torch.manual_seed(1)
    rows, cols, ld = 19, 4304, 4320
    x = (torch.randn(rows, ld, device=DEVICE) * 4).to(x_dtype)
    y = torch.zeros(rows, ld, device=DEVICE, dtype=y_dtype)
    lx("gelu", x, DTYPE[x_dtype], ld, y, DTYPE[y_dtype], ld, rows, cols, approximate)
    want = F.gelu(x[:, :cols].float(), approximate="tanh" if approximate else "none").to(y_dtype)
    # bf16 out: PyTorch's bf16 gelu computes in f32 and rounds once, as the kernel does; libm differences are a ulp
    close(y[:, :cols].float(), want.float(), atol=1e-5 if y_dtype == torch.float32 else 1e-2, rtol=1e-5 if y_dtype == torch.float32 else 8e-3)
    assert torch.all(y[:, cols:] == 0), "wrote past cols"


def test_gelu_in_place(lx):
    if not _has(lx, "gelu"):
        pytest.skip("backend has no vision kernels")
    x = torch.randn(64, 1536, device=DEVICE).to(torch.bfloat16)
    want = F.gelu(x.float()).to(torch.bfloat16)
    lx("gelu", x, BF16, 1536, x, BF16, 1536, 64, 1536, 0)
    close(x.float(), want.float(), atol=1e-2, rtol=8e-3)


def attention_reference(qkv, cu, H, Dh, scale):
    N = qkv.shape[0]
    q, k, v = qkv[:, : H * Dh], qkv[:, H * Dh : 2 * H * Dh], qkv[:, 2 * H * Dh : 3 * H * Dh]
    out = torch.empty(N, H * Dh, dtype=torch.float32, device=qkv.device)
    for t in range(len(cu) - 1):
        a, b = cu[t], cu[t + 1]
        qt = q[a:b].float().view(b - a, H, Dh).transpose(0, 1)
        kt = k[a:b].float().view(b - a, H, Dh).transpose(0, 1)
        vt = v[a:b].float().view(b - a, H, Dh).transpose(0, 1)
        o = F.scaled_dot_product_attention(qt, kt, vt, scale=scale)
        out[a:b] = o.transpose(0, 1).reshape(b - a, H * Dh)
    return out


@pytest.mark.parametrize("lens", [[1024], [256, 1024, 64], [4, 100, 129, 4], [512, 512, 512, 512], [1]])
def test_vision_attention(lx, lens):
    if not _has(lx, "vision_attention"):
        pytest.skip("backend has no vision kernels")
    torch.manual_seed(2)
    H, Dh = 16, 72
    N = sum(lens)
    ld = 3 * H * Dh
    qkv = (torch.randn(N, ld, device=DEVICE) * 1.5).to(torch.bfloat16)
    cu = [0]
    for n in lens:
        cu.append(cu[-1] + n)
    cu_t = torch.tensor(cu, dtype=torch.int32, device=DEVICE)
    out = torch.full((N, H * Dh), float("nan"), device=DEVICE, dtype=torch.bfloat16)
    scale = Dh ** -0.5
    lx("vision_attention", qkv, ld, cu_t, len(lens), max(lens), out, H, Dh, scale)
    want = attention_reference(qkv, cu, H, Dh, scale)
    assert torch.isfinite(out.float()).all()
    # P enters P V as bf16: errors of a few bf16 ulps of the output
    err = (out.float() - want).abs()
    assert err.max().item() < 2e-2, err.max().item()
    assert err.mean().item() < 2e-3, err.mean().item()


def test_vision_attention_rejects_other_heads(lx):
    if not _has(lx, "vision_attention"):
        pytest.skip("backend has no vision kernels")
    qkv = torch.zeros(8, 3 * 4 * 64, device=DEVICE, dtype=torch.bfloat16)
    cu = torch.tensor([0, 8], dtype=torch.int32, device=DEVICE)
    out = torch.zeros(8, 4 * 64, device=DEVICE, dtype=torch.bfloat16)
    assert lx.status("vision_attention", qkv, 3 * 4 * 64, cu, 1, 8, out, 4, 64, 0.125) == 801
