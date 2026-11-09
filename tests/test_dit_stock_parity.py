"""DiT fusion kernels must equal the eager ops stock ComfyUI runs, byte for byte.

References are the live ops on the installed PyTorch and comfy_kitchen eager:
native F.rms_norm (fused kernel with a same-dtype weight; ATen's composite
without one), F.layer_norm, torch.addcmul, and Kitchen's eager apply_rope1 /
rms_adaln. The routes these kernels serve (Z-Image, Flux, Ideogram 4, Krea2,
LTX, Wan, Fibo 2) also need stock's attention input layouts; the layout tests
check the tensors' strides, since SDPA's bytes depend on them.
"""
import os

import pytest
import torch

F = torch.nn.functional
requires_dit_mps = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and os.environ.get("ASFP8_DIT_EXT") == "1"),
    reason="needs MPS + ASFP8_DIT_EXT=1",
)
pytestmark = requires_dit_mps


@pytest.fixture(scope="module")
def kernel():
    from _patches.dit_ext import loader
    k = loader.module()
    if k is None:
        pytest.skip("dit_ext kernel unavailable")
    return k


@pytest.fixture(scope="module")
def wan_kernel():
    from _patches.wan_ext import loader
    k = loader.module()
    if k is None:
        pytest.skip("wan_ext kernel unavailable")
    return k


@pytest.fixture(scope="module")
def kitchen():
    import importlib
    try:  # by module path: the package re-exports same-named functions
        rope = importlib.import_module("comfy_kitchen.backends.eager.rope")
        adaln = importlib.import_module("comfy_kitchen.backends.eager.adaln")
    except ImportError:
        pytest.skip("comfy_kitchen unavailable")
    return rope, adaln


def _rand(*shape, scale=1.0, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to("mps", dtype).contiguous()


def _freqs(tokens, pairs, seed=0):
    g = torch.Generator().manual_seed(seed)
    ang = torch.rand(1, tokens, 1, pairs, generator=g) * 6.28
    m = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], -1)
    return m.view(1, tokens, 1, pairs, 2, 2).to("mps")


def _same(actual, expected):
    actual, expected = actual.cpu(), expected.cpu()
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    n = int((actual != expected).sum())
    assert n == 0, f"{n} of {expected.numel()} elements differ"


@pytest.mark.parametrize("heads,dim", [(30, 128), (24, 64), (4, 96)])
@pytest.mark.parametrize("eps", [1e-6, 0.0])
def test_qkv_norm_rope_matches_rms_norm_and_kitchen_rope(kernel, kitchen, heads, dim, eps):
    rope, _ = kitchen
    s = 333
    qkv = _rand(1, s, 3 * heads * dim, scale=2, seed=heads)
    fr = _freqs(s, dim // 2, seed=dim)
    qw, kw = 1 + _rand(dim, scale=0.1, seed=1), 1 + _rand(dim, scale=0.1, seed=2)
    xq, xk, xv = qkv.view(1, s, 3, heads, dim).unbind(2)
    ref_q = rope.apply_rope1(F.rms_norm(xq, (dim,), qw, eps), fr)
    ref_k = rope.apply_rope1(F.rms_norm(xk, (dim,), kw, eps), fr)
    flat = fr.reshape(s, -1).contiguous()
    # Token-major (Lumina): [B,H,S,D] views of [B,S,H,D] storage, no v copy.
    q, k, v = kernel.qkv_norm_rope(qkv, flat, qw, kw, heads, heads, dim, eps, eps,
                                   tok_major=True, with_v=False)
    assert v is None
    stock_q = ref_q.movedim(1, 2)
    assert q.shape == stock_q.shape and q.stride() == stock_q.stride()
    _same(q, stock_q)
    _same(k, ref_k.movedim(1, 2))
    # Head-major (Flux single block, Fibo 2): contiguous [B,H,S,D] + v copy.
    q, k, v = kernel.qkv_norm_rope(qkv, flat, qw, kw, heads, heads, dim, eps, eps)
    _same(q, ref_q.transpose(1, 2).contiguous())
    _same(k, ref_k.transpose(1, 2).contiguous())
    _same(v, xv.transpose(1, 2).contiguous())


def test_qkv2_norm_rope_matches_per_stream_norms_rope_and_cat(kernel, kitchen):
    rope, _ = kitchen
    heads, dim, s_txt, s_img = 8, 128, 77, 256
    txt = _rand(1, s_txt, 3 * heads * dim, scale=2, seed=3)
    img = _rand(1, s_img, 3 * heads * dim, scale=2, seed=4)
    fr = _freqs(s_txt + s_img, dim // 2, seed=5)
    w = [1 + _rand(dim, scale=0.1, seed=10 + i) for i in range(4)]
    eps = 0.0  # Flux QKNorm passes eps=None; measured below for this runtime

    def prep(qkv, wq, wk):
        q, k, v = qkv.view(1, -1, 3, heads, dim).permute(2, 0, 3, 1, 4)
        return F.rms_norm(q, (dim,), wq, eps), F.rms_norm(k, (dim,), wk, eps), v

    tq, tk, tv = prep(txt, w[0], w[1])
    iq, ik, iv = prep(img, w[2], w[3])
    rq, rk = rope.apply_rope(torch.cat((tq, iq), 2), torch.cat((tk, ik), 2), fr.movedim(1, 2))
    q, k, v = kernel.qkv2_norm_rope(txt, img, fr.reshape(s_txt + s_img, -1).contiguous(),
                                    w[0], w[1], w[2], w[3], heads, dim, eps, eps)
    _same(q, rq)
    _same(k, rk)
    _same(v, torch.cat((tv, iv), 2))


def test_default_rms_eps_is_measured_from_native():
    from _patches._common import native_rms_norm_default_eps
    eps = native_rms_norm_default_eps(torch.device("mps"), torch.bfloat16)
    assert eps is not None
    x = _rand(64, 128, scale=1e-3, seed=7)
    w = 1 + _rand(128, scale=0.1, seed=8)
    _same(F.rms_norm(x, (128,), w, eps=eps), F.rms_norm(x, (128,), w, eps=None))


@pytest.mark.parametrize("dm", [3840, 4608, 3072, 6144])
def test_block_glue_matches_eager_norm_modulate_and_gated_residual(kernel, dm):
    s, eps = 129, 1e-5
    x, y = _rand(1, s, dm, scale=3, seed=dm), _rand(1, s, dm, seed=dm + 1)
    w = 1 + _rand(dm, scale=0.1, seed=2)
    scale, gate = _rand(1, dm, scale=0.5, seed=3), _rand(1, dm, scale=0.5, seed=4).tanh()
    norm = lambda t: F.rms_norm(t, (dm,), w, eps)  # noqa: E731
    _same(kernel.norm_modulate(x, w, scale, eps), norm(x) * (1 + scale.unsqueeze(1)))
    _same(kernel.norm_gate_residual(x, y, w, gate, eps), x + gate.unsqueeze(1) * norm(y))


def test_krea2_qkv3_matches_fp32_norm_and_kitchen_rope(kernel, kitchen):
    rope, _ = kitchen
    s, hq, hkv, dim = 200, 48, 12, 128
    q_lin, k_lin = _rand(1, s, hq * dim, scale=2, seed=1), _rand(1, s, hkv * dim, scale=2, seed=2)
    v_lin = _rand(1, s, hkv * dim, seed=3)
    qs, ks = _rand(dim, scale=0.1, seed=4), _rand(dim, scale=0.1, seed=5)
    fr = _freqs(s, dim // 2, seed=6).movedim(1, 2)

    def norm(t, heads, scale):  # Krea2 RMSNorm: fp32 upcast, (1 + scale) weight
        t = t.view(1, s, heads, dim).permute(0, 2, 1, 3)
        return F.rms_norm(t.float(), (dim,), weight=scale.float() + 1.0, eps=1e-5).to(t.dtype)

    rq, rk = rope.apply_rope(norm(q_lin, hq, qs), norm(k_lin, hkv, ks), fr)
    q, k, v = kernel.qkv3_norm_rope(q_lin, k_lin, v_lin, fr.reshape(s, -1).contiguous(),
                                    (qs.float() + 1).contiguous(), (ks.float() + 1).contiguous(),
                                    hq, hkv, dim, 1e-5)
    _same(q, rq)
    _same(k, rk)
    _same(v, v_lin.view(1, s, hkv, dim).transpose(1, 2))


def test_rope_qk_matches_kitchen_apply_rope(kernel, kitchen):
    rope, _ = kitchen
    q, k = _rand(1, 8, 300, 128, seed=1), _rand(1, 8, 300, 128, seed=2)
    fr = _freqs(300, 64, seed=3).movedim(1, 2)
    rq, rk = rope.apply_rope(q, k, fr)
    qo, ko = kernel.rope_qk(q, k, fr.reshape(300, -1).contiguous())
    _same(qo, rq)
    _same(ko, rk)


@pytest.mark.parametrize("c,t,ppf", [(4096, 1152, 384), (2048, 300, 1), (128, 64, 1)])
def test_ltx_rms_mod_inv_matches_rms_adaln(kernel, kitchen, c, t, ppf):
    from _patches import ltx_fast
    _, adaln = kitchen
    x = _rand(1, t, c, scale=3, seed=c)
    rows = t // ppf if ppf > 1 else t
    scale, shift = _rand(1, rows, c, scale=0.5, seed=1), _rand(1, rows, c, scale=0.5, seed=2)
    full = lambda m: m.repeat_interleave(ppf, dim=1)  # noqa: E731
    expected = adaln.rms_adaln(x, full(scale), full(shift))
    _same(kernel.rms_mod_inv(x, ltx_fast._row_inv(x), scale, shift, ppf), expected)
    _same(expected, F.rms_norm(x, (c,), eps=1e-6) * (1 + full(scale)) + full(shift))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("c,heads", [(5120, 40), (3072, 24)])
def test_wan_wide_rms_rope_matches_stock(wan_kernel, kitchen, dtype, c, heads):
    rope, _ = kitchen
    s, dim = 150, c // heads
    x = _rand(1, s, c, scale=2, seed=c, dtype=dtype)
    w = (1 + _rand(c, scale=0.1, seed=1)).to(dtype)
    fr = _freqs(s, dim // 2, seed=2)
    ref = rope.apply_rope1(F.rms_norm(x, (c,), w, 1e-6).view(1, s, heads, dim), fr).view(1, s, c)
    out = wan_kernel.rms_rope_wide(x, w, fr.reshape(s, -1).contiguous(), heads, 2, 1e-6,
                                   tok_major=True)
    _same(out, ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_wan_modulate_and_gate_match_addcmul(wan_kernel, dtype):
    from _patches import wan_fast
    c, frames, ppf = 1024, 3, 50
    length = frames * ppf + 7          # uneven tail: repeat_e's repeats + 1
    x, y = _rand(1, length, c, scale=2, seed=1, dtype=dtype), _rand(1, length, c, seed=2, dtype=dtype)
    shift, scale, gate = (_rand(1, frames, c, scale=0.5, seed=i, dtype=dtype) for i in (3, 4, 5))
    ppf = wan_fast._ppf(length, frames)

    def rep(e):
        return torch.repeat_interleave(e, ppf, dim=1)[:, :length]

    h = F.layer_norm(x, (c,), eps=1e-6)
    _same(wan_kernel.ln_mod(h, shift, scale, 1e-6, ppf, prenormed=True),
          torch.addcmul(rep(shift), h, 1 + rep(scale)))
    _same(wan_kernel.addcmul_rows(x, y, gate, ppf), torch.addcmul(x, y, rep(gate)))
