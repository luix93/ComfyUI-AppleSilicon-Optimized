"""Trellis 2 / Pixal3D MPS fixes: exact by construction, checked against the stock ops."""
import pytest
import torch

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def test_int32_safe_view_fixes_size_one_strides_without_copy():
    from _patches.trellis2_mps import int32_safe_view
    base = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    huge = base[1:2].as_strided((1, 3, 4, 5), (2 ** 32, 20, 5, 1), 60)   # like feat[v::views]
    fixed = int32_safe_view(huge)
    assert fixed.data_ptr() == huge.data_ptr() and fixed.shape == huge.shape
    assert all(s <= 2 ** 31 - 1 for s in fixed.stride())
    assert torch.equal(fixed, base[1:2])
    assert int32_safe_view(base) is base


def test_int32_safe_view_copies_when_a_real_dimension_overflows():
    from _patches.trellis2_mps import int32_safe_view

    class Fake:   # a real >1 dimension with an oversized stride cannot be re-viewed
        shape = (2, 3)
        def stride(self): return (2 ** 32, 1)
        def contiguous(self): return "copied"
    assert int32_safe_view(Fake()) == "copied"


@requires_mps
def test_multiview_stepped_slice_samples_like_a_plain_slice():
    """The stock failure: grid_sample on feat[v::views] with a 2**32-element stride."""
    from _patches.trellis2_mps import int32_safe_view
    feat = torch.randn(4, 8, 16, 16, device="mps", dtype=torch.float16)
    grid = (torch.rand(1, 500, 1, 2, device="mps") * 2.4 - 1.2).to(torch.float16)
    for view in range(4):
        stepped = feat[view::4].as_strided((1, 8, 16, 16), (2 ** 32, 256, 16, 1))
        sampled = torch.nn.functional.grid_sample(int32_safe_view(stepped), grid, mode="bilinear",
                                                  padding_mode="border", align_corners=False)
        expected = torch.nn.functional.grid_sample(feat[view:view + 1], grid, mode="bilinear",
                                                   padding_mode="border", align_corners=False)
        assert torch.equal(sampled, expected)


@requires_mps
def test_bincount_cpu_route_matches_mps_counts(monkeypatch):
    from _patches import bincount_mps
    stock_function, stock_method = torch.bincount, torch.Tensor.bincount
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 500, (50_000,), generator=g).to("mps")
    expected = stock_function(x, minlength=700)
    expected32 = stock_function(x.int())
    empty = stock_function(torch.empty(0, dtype=torch.int64, device="mps"), minlength=3)
    monkeypatch.setattr(bincount_mps, "_installed", False)
    monkeypatch.setenv("ASFP8_BINCOUNT_CPU", "1")
    try:
        bincount_mps.install()
        out = torch.bincount(x, minlength=700)
        assert out.device.type == "mps" and out.dtype == expected.dtype and torch.equal(out, expected)
        assert torch.equal(x.int().bincount(), expected32)
        assert torch.equal(torch.bincount(torch.empty(0, dtype=torch.int64, device="mps"), minlength=3), empty)
        calls = bincount_mps._calls
        torch.bincount(x, weights=torch.ones(50_000, device="mps"))      # weighted: PyTorch's path
        torch.bincount(x.cpu())                                          # CPU: PyTorch's path
        assert bincount_mps._calls == calls
    finally:
        torch.bincount, torch.Tensor.bincount = stock_function, stock_method


def test_router_stock_default_scope_uses_startup_backend(monkeypatch):
    from _patches import attn_router_mps as router
    seen = []
    monkeypatch.setattr(router, "_default", lambda *a, **k: seen.append("default") or "d")
    monkeypatch.setattr(router, "_default_masked", lambda *a, **k: seen.append("masked") or "m")

    class Q:
        device = torch.device("mps")
    token = router.stock_default.set(True)
    try:
        assert router._router_tensors(Q(), None, None, 16) == "d"
        assert router._router_tensors(Q(), None, None, 16, mask=object()) == "m"
    finally:
        router.stock_default.reset(token)
    assert seen == ["default", "masked"]


def test_trellis2_attention_predicate_needs_its_scope(monkeypatch):
    from _patches import torch_mpp_qcache as mpp, trellis2_mps
    q = torch.empty(2, 12, 4096, 128)
    assert not mpp._trellis2(q, q)
    token = trellis2_mps.scope.set(True)
    try:
        assert mpp._trellis2(q, q)
        assert not mpp._trellis2(torch.empty(3, 12, 4096, 128), torch.empty(3, 12, 4096, 128))   # batch > 2
        assert not mpp._trellis2(torch.empty(1, 16, 4096, 128), torch.empty(1, 16, 4096, 128))   # other heads
        assert not mpp._trellis2(q, torch.empty(2, 12, 5, 128))                                   # cross-attention
        monkeypatch.setenv("ASFP8_TRELLIS2_ATTN", "0")
        assert not mpp._trellis2(q, q)
    finally:
        trellis2_mps.scope.reset(token)
