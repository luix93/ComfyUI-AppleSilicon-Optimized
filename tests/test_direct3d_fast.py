"""Direct3D-V3 on MPS: scoped exact window attention and the closest-point search of its nodes."""
import sys
import types

import pytest
import torch
import torch.nn.functional as F

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def _qcache_available():
    from _patches import torch_mpp_qcache as mpp
    return torch.backends.mps.is_available() and mpp._torch_build_supported() and mpp._hardware()


def test_attention_predicate_needs_its_scope(monkeypatch):
    from _patches import direct3d_fast, torch_mpp_qcache as mpp
    q = torch.empty(1, 8, 4096, 96, dtype=torch.float16)
    assert not mpp._direct3d(q, q)
    token = direct3d_fast.scope.set(True)
    try:
        assert mpp._direct3d(q, q)
        assert mpp._direct3d(q.expand(2, -1, -1, -1), q.expand(2, -1, -1, -1))
        assert not mpp._direct3d(q.expand(3, -1, -1, -1), q.expand(3, -1, -1, -1))             # batch > 2
        assert mpp._direct3d(q.to(torch.bfloat16), q.to(torch.bfloat16))                       # v1.1
        assert not mpp._direct3d(q.float(), q.float())                                         # other dtype
        assert not mpp._direct3d(q[:, :, :4000], q[:, :, :4000])                               # below the measured gain
        assert not mpp._direct3d(q, torch.empty(1, 8, 77, 96, dtype=torch.float16))            # a window never has other keys
        cross_q = torch.empty(1, 16, 6221, 96, dtype=torch.float16)
        assert mpp._direct3d(cross_q, torch.empty(1, 16, 1029, 96, dtype=torch.float16))       # cross-attention
        assert not mpp._direct3d(cross_q, torch.empty(1, 16, 77, 96, dtype=torch.float16))     # too few keys to gain
        assert not mpp._direct3d(cross_q[:, :12], torch.empty(1, 12, 1029, 96, dtype=torch.float16))   # other heads
        assert not mpp._direct3d(torch.empty(1, 8, 4096, 128, dtype=torch.float16),
                                 torch.empty(1, 8, 4096, 128, dtype=torch.float16))            # other head width
        monkeypatch.setenv("ASFP8_DIRECT3D_ATTN", "0")
        assert not mpp._direct3d(q, q)
        monkeypatch.delenv("ASFP8_DIRECT3D_ATTN")
        monkeypatch.setenv("ASFP8_DIRECT3D_FAST", "0")
        assert not mpp._direct3d(q, q)
    finally:
        direct3d_fast.scope.reset(token)


@pytest.mark.skipif(not _qcache_available(), reason="requires a validated PyTorch build on matrix-unit hardware")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,tokens", [(1, 4096), (1, 4133), (1, 6001), (2, 5003), (1, 9000)])
def test_window_attention_equals_pytorch_bytes(monkeypatch, batch, tokens, dtype):
    """The model's layout: a head slice, gathered by window order, one window, heads first."""
    from _patches import direct3d_fast, torch_mpp_qcache as mpp
    monkeypatch.setenv("ASFP8_ATTN_BACKEND", "pytorch")
    monkeypatch.setenv("ASFP8_MPP_QCACHE", "1")
    with torch.inference_mode():
        torch.manual_seed(tokens)
        total = tokens + 40
        order = torch.randperm(total, device="mps")[:tokens + 8]
        q, k, v = (torch.randn(batch, total, 16, 96, device="mps", dtype=dtype)[:, :, 8:][:, order][:, 5:-3].transpose(1, 2)
                   for _ in range(3))
        expected = F.scaled_dot_product_attention(q, k, v)
        assert mpp.maybe_attention(q, k, v) is None          # outside the sampler
        token = direct3d_fast.scope.set(True)
        try:
            got = mpp.maybe_attention(q, k, v)
            assert got is not None and not mpp._dead
            assert torch.equal(got.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))
            short = tuple(t[:, :, :4000] for t in (q, k, v))  # below the measured gain: PyTorch's own attention
            assert mpp.maybe_attention(*short) is None
        finally:
            direct3d_fast.scope.reset(token)


@pytest.mark.skipif(not _qcache_available(), reason="requires a validated PyTorch build on matrix-unit hardware")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("queries,keys", [(4096, 1024), (6221, 1029), (9001, 4101)])
def test_cross_attention_equals_pytorch_bytes(monkeypatch, queries, keys, dtype):
    """As the router calls it: heads-first views of [B, L, heads, dim], output in the projection's layout."""
    from _patches import direct3d_fast, torch_attention, torch_mpp_qcache as mpp
    monkeypatch.setenv("ASFP8_ATTN_BACKEND", "pytorch")
    monkeypatch.setenv("ASFP8_MPP_QCACHE", "1")
    with torch.inference_mode():
        torch.manual_seed(queries)
        q = torch.randn(1, queries, 16 * 96, device="mps", dtype=dtype)
        k, v = (torch.randn(1, keys, 16 * 96, device="mps", dtype=dtype) for _ in range(2))
        expected = torch_attention.attention(q, k, v, 16)     # outside the sampler: PyTorch's own attention
        calls = mpp._calls
        token = direct3d_fast.scope.set(True)
        try:
            got = torch_attention.attention(q, k, v, 16)
        finally:
            direct3d_fast.scope.reset(token)
        assert mpp._calls == calls + 1 and not mpp._dead
        assert got.shape == expected.shape == (1, queries, 16 * 96)
        assert torch.equal(got.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))


@requires_mps
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,tokens,heads,dim", [(1, 1000, 16, 96), (2, 333, 16, 96), (1, 77, 4, 6), (1, 5000, 16, 96)])
def test_rope_equals_kitchen_eager_bytes(batch, tokens, heads, dim, dtype):
    from comfy_kitchen.backends.eager.rope import apply_rope as eager
    from _patches import direct3d_fast
    if direct3d_fast._lib() is None:
        pytest.skip("Metal shader unavailable")
    with torch.inference_mode():
        torch.manual_seed(tokens)
        q, k = (torch.randn(batch, tokens, heads, dim, device="mps", dtype=dtype) * 3 for _ in range(2))
        q[0, 0, 0, :4] = torch.tensor([float("inf"), -0.0, 65504.0, 6e-8], dtype=dtype)   # edge values
        coords = torch.randint(0, 192, (tokens, 3), device="mps")
        freq_dim = dim // 6
        freqs = 1.0 / 10000.0 ** (torch.arange(freq_dim, dtype=torch.float32, device="mps") / freq_dim)
        phases = (coords.float().unsqueeze(-1) * freqs).flatten(1)
        cos, sin = phases.cos(), phases.sin()
        pe = torch.stack([torch.stack([cos, sin], -1), torch.stack([-sin, cos], -1)], -1)[None, :, None]   # the model's
        want_q, want_k = eager(q, k, pe)
        got = direct3d_fast.rope(q, k, pe)
        assert got is not None and not direct3d_fast._dead
        for want, have in zip((want_q, want_k), got):
            assert have.shape == want.shape and have.dtype == want.dtype and have.is_contiguous()
            assert torch.equal(have.cpu().view(torch.int16), want.cpu().contiguous().view(torch.int16))
        # layouts and dtypes the pass does not take keep the eager chain
        assert direct3d_fast.rope(q.transpose(1, 2), k.transpose(1, 2), pe) is None
        assert direct3d_fast.rope(q.float(), k.float(), pe) is None
        assert direct3d_fast.rope(q, k, pe[:, :-1]) is None
        assert direct3d_fast.rope(q.cpu(), k.cpu(), pe.cpu()) is None


def test_forward_sets_and_restores_the_scope(monkeypatch):
    from _patches import direct3d_fast
    seen = []

    class Direct3DV3:
        def _forward(self, x):
            seen.append(direct3d_fast.scope.get())
            if x is None:
                raise ValueError("boom")
            return x

    package = types.ModuleType("comfy.ldm.direct3d_v3")
    module = types.ModuleType("comfy.ldm.direct3d_v3.model")
    module.Direct3DV3 = Direct3DV3
    module.apply_rope = lambda xq, xk, freqs_cis: ("eager", xq, xk)
    package.model = module
    for name, mod in (("comfy", types.ModuleType("comfy")), ("comfy.ldm", types.ModuleType("comfy.ldm")),
                      ("comfy.ldm.direct3d_v3", package), ("comfy.ldm.direct3d_v3.model", module)):
        if name not in sys.modules or name.startswith("comfy.ldm.direct3d_v3"):
            monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sys.modules["comfy"], "ldm", sys.modules["comfy.ldm"], raising=False)
    monkeypatch.setattr(sys.modules["comfy.ldm"], "direct3d_v3", package, raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(direct3d_fast, "_installed", False)
    monkeypatch.delenv("ASFP8_DIRECT3D_FAST", raising=False)
    direct3d_fast.install()
    assert direct3d_fast._installed and Direct3DV3._forward._asfp8
    model = Direct3DV3()
    assert model._forward(7) == 7 and seen == [True] and not direct3d_fast.scope.get()
    with pytest.raises(ValueError):
        model._forward(None)
    assert not direct3d_fast.scope.get()
    assert module.apply_rope._asfp8 and module.apply_rope(torch.zeros(1), torch.zeros(1), None)[0] == "eager"   # declines off MPS
    wrapped = Direct3DV3._forward
    monkeypatch.setattr(direct3d_fast, "_installed", False)
    direct3d_fast.install()                                   # a second install does not wrap twice
    assert Direct3DV3._forward is wrapped


def test_bake_install_reaches_the_direct3d_nodes(monkeypatch):
    """The nodes hold their own reference to the closest-point search; it is wrapped and declines to the original off MPS."""
    from _patches import mesh_bake_mps
    calls = []

    def _closest_points_on_mesh_bvh(Q, tri, bvh, max_stack=64, return_face=False):
        calls.append(return_face)
        return "stock"

    nodes = types.ModuleType("nodes_direct3d_v3")
    nodes.__file__ = "/x/comfy_extras/nodes_direct3d_v3.py"
    nodes._closest_points_on_mesh_bvh = _closest_points_on_mesh_bvh
    other = types.ModuleType("nodes_other")
    other.__file__ = "/x/comfy_extras/nodes_other.py"
    other._closest_points_on_mesh_bvh = _closest_points_on_mesh_bvh
    monkeypatch.setitem(sys.modules, "nodes_direct3d_v3", nodes)
    monkeypatch.setitem(sys.modules, "nodes_other", other)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(mesh_bake_mps, "_installed", False)
    monkeypatch.delenv("ASFP8_MESH_BAKE", raising=False)
    mesh_bake_mps.install()
    assert getattr(nodes._closest_points_on_mesh_bvh, "_asfp8", False)
    assert other._closest_points_on_mesh_bvh is _closest_points_on_mesh_bvh
    cpu = torch.zeros(4, 3)
    assert nodes._closest_points_on_mesh_bvh(cpu, torch.zeros(2, 3, 3), {"LEAF": 2}, return_face=True) == "stock"
    assert calls == [True]


@requires_mps
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,tokens,lengths", [(1, 2000, [700, 1, 1299]), (2, 501, [501])])
def test_window_rows_equal_the_index_operations(monkeypatch, dtype, batch, tokens, lengths):
    import inspect
    model = pytest.importorskip("comfy.ldm.direct3d_v3.model")
    from _patches import direct3d_fast

    def attend(q, k, v, heads, **kwargs):
        return (q + 2 * k - v).contiguous()
    names = types.SimpleNamespace(AttentionTensorContainer=lambda t: t, optimized_attention=attend)
    original = types.FunctionType(inspect.unwrap(model.window_attention).__code__, {**vars(model), **vars(names)})
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    with torch.inference_mode():
        q, k, v = (torch.randn(batch, tokens, 16, 96, device="mps", dtype=dtype) for _ in range(3))
        order = torch.randperm(tokens, device="mps")
        want, got = torch.zeros_like(v), torch.zeros_like(v)
        for heads in (slice(0, 8), slice(8, None)):
            original(q[:, :, heads], k[:, :, heads], v[:, :, heads], (order, lengths), want[:, :, heads])
            direct3d_fast.window_attention(counted, names, q[:, :, heads], k[:, :, heads], v[:, :, heads], (order, lengths), got[:, :, heads])
        assert not calls and torch.equal(want, got)
        direct3d_fast.window_attention(counted, names, q.float(), k.float(), v.float(), (order, lengths), torch.zeros_like(v).float())
        assert calls == [1]                                                                    # other dtypes keep ComfyUI's
