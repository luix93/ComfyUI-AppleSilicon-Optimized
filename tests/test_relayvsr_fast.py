"""RelayVSR route: window attention must equal Kitchen's eager window_attention byte for byte.

Kitchen's tile budget is lowered so small inputs still split into several
tiles of different shapes (boundary crops), which is what the batching and the
bit-packed MPP kernel have to reproduce.
"""
import importlib
import types

import pytest
import torch

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


@pytest.fixture
def eager(monkeypatch):
    try:
        na = importlib.import_module("comfy_kitchen.backends.eager.na")
    except ImportError:
        pytest.skip("comfy_kitchen unavailable")
    if not hasattr(na, "window_attention"):
        pytest.skip("comfy_kitchen without window_attention (needs 0.2.41+)")
    monkeypatch.setattr(na, "NA_SCORE_BUDGET", 2 ** 18)
    from _patches import relayvsr_fast
    relayvsr_fast._geometry.clear()
    yield na, relayvsr_fast
    relayvsr_fast._geometry.clear()


def _rand(*shape, seed, dtype):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).to("mps", dtype)


def _same(a, b):
    a, b = a.cpu(), b.cpu()
    assert a.shape == b.shape and a.dtype == b.dtype
    assert int((a.view(torch.int16) != b.view(torch.int16)).sum()) == 0


@requires_mps
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("planes,windows", [
    (1, [(48, 48)]),                                   # Flash condition pass
    (4, [(48, 48), (48, 48), (24, 24), (24, 24)]),     # Flash video pass
    (3, [(48, 48), (48, 48), (24, 24)]),               # first frame of a window
])
def test_flash_window_attention_matches_kitchen(eager, dtype, planes, windows):
    na, fast = eager
    h, w = 37, 53
    q = _rand(1, 1, h, w, 8, 64, seed=1, dtype=dtype)
    k = _rand(1, planes, h, w, 2, 64, seed=2, dtype=dtype)
    v = _rand(1, planes, h, w, 2, 64, seed=3, dtype=dtype)
    kh, kw = [a for a, _ in windows], [b for _, b in windows]
    if len(set(windows)) == 1:
        kh, kw = kh[:1], kw[:1]
    ref = na.window_attention(q, k, v, kh, kw, planes, False)
    _same(fast._window_attention_eager(q, k, v, kh, kw, planes, False), ref)


@requires_mps
def test_dit_window_attention_matches_kitchen(eager):
    """RelayVSR's keyframe DiT: clamped (22, 40) windows, 4-plane temporal context."""
    na, fast = eager
    h, w = 15, 27
    q = _rand(1, 3, h, w, 4, 128, seed=4, dtype=torch.float16)
    k = _rand(1, 5, h, w, 4, 128, seed=5, dtype=torch.float16)
    v = _rand(1, 5, h, w, 4, 128, seed=6, dtype=torch.float16)
    ref = na.window_attention(q, k, v, [22], [40], 4, True)
    _same(fast._window_attention_eager(q, k, v, [22], [40], 4, True), ref)


@requires_mps
def test_public_wrapper_normalizes_like_kitchen(eager):
    na, fast = eager
    import comfy_kitchen
    wrapper = fast._make_window_attention(types.SimpleNamespace(window_attention=comfy_kitchen.window_attention))
    q = _rand(1, 1, 20, 30, 8, 64, seed=7, dtype=torch.float16)
    k = _rand(1, 2, 20, 30, 2, 64, seed=8, dtype=torch.float16)
    v = _rand(1, 2, 20, 30, 2, 64, seed=9, dtype=torch.float16)
    windows = [(48, 48), (24, 24)]
    _same(wrapper(q, k, v, windows, clamp=False),
          na.window_attention(q, k, v, [48, 24], [48, 24], 2, False))


def test_int8_stand_down_keeps_stock_forward(monkeypatch):
    from _patches import int8_linear_kernel_mps as int8
    monkeypatch.setattr(int8, "_kernel", object())
    token = int8.stand_down.set(True)
    try:
        assert int8._try_int8_kernel_forward(object(), torch.zeros(1)) is None
        assert int8._try_int8_swiglu_forward(object(), torch.zeros(2)) is None
    finally:
        int8.stand_down.reset(token)
