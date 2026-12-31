"""Opaque alpha must survive PNG truncation without altering color or transparency."""
from types import SimpleNamespace
import sys

import pytest
import torch

from _patches import lanczos_alpha as patch


def _resize():
    utils = pytest.importorskip("comfy.utils")
    if not hasattr(torch.ops.aten, "_upsample_lanczos2d_aa"):
        pytest.skip("needs PyTorch Lanczos")
    return utils.lanczos


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires MPS"))])
@pytest.mark.parametrize("channels", [2, 4])
@pytest.mark.parametrize("size", [(57, 48), (9, 8), (1, 21)])
@torch.inference_mode()
def test_opaque_and_nonopaque_in_one_batch(device, channels, size):
    resize = _resize()
    x = torch.rand(4, channels, 16, 19, generator=torch.Generator().manual_seed(7))
    x[0, -1].fill_(1)
    x[1, -1].zero_()
    x[2, -1].fill_(1 - 2**-23)
    x = x.to(device)
    before = x.clone()
    original = resize(x, *size)
    fixed = patch._wrap(resize)(x, *size)
    assert torch.equal(fixed[0, -1].cpu(), torch.ones(size[1], size[0]))
    assert torch.equal(fixed[:, :-1].cpu(), original[:, :-1].cpu())
    assert torch.equal(fixed[1:].cpu(), original[1:].cpu())
    assert torch.equal(before.cpu(), x.cpu())


@pytest.mark.parametrize("shape", [(2, 16, 19), (1, 1, 16, 19), (2, 3, 16, 19)])
@torch.inference_mode()
def test_unchanged_without_alpha(shape):
    resize = _resize()
    x = torch.rand(shape)
    assert torch.equal(patch._wrap(resize)(x, 21, 12), resize(x, 21, 12))


def test_training_and_no_resize_pass_through(monkeypatch):
    manager = SimpleNamespace(in_training=True)
    monkeypatch.setitem(sys.modules, "comfy.model_management", manager)
    x = torch.ones(1, 4, 16, 19)
    wrapped = patch._wrap(lambda x, w, h: torch.zeros(1, 4, h, w))
    with torch.no_grad():
        assert not wrapped(x, 57, 48).any()
        manager.in_training = False
        assert not wrapped(x, 19, 16).any()
    with torch.enable_grad():
        assert not wrapped(x, 57, 48).any()


def test_install_checked_source_once(monkeypatch):
    resize = _resize()
    import comfy.utils as utils
    import hashlib
    import inspect
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(utils, "lanczos", resize)
    monkeypatch.setenv("ASFP8_LANCZOS", "native")
    patch.install()
    assert utils.lanczos is resize
    monkeypatch.delenv("ASFP8_LANCZOS")
    utils.lanczos = lambda *_: pytest.fail("unknown implementation called")
    unknown = utils.lanczos
    patch.install()
    assert utils.lanczos is unknown
    utils.lanczos = resize
    patch.install()
    installed = utils.lanczos
    if hashlib.sha256(inspect.getsource(resize).encode()).hexdigest() == patch._SOURCE:
        with torch.inference_mode():
            saved = (installed(torch.ones(1, 4, 16, 19), 57, 48) * 255).byte()
            assert (saved[:, -1] == 255).all()
    else:
        assert installed is resize
    patch.install()
    assert utils.lanczos is installed
    utils.lanczos = resize
    monkeypatch.setenv("ASFP8_LANCZOS", "pillow")
    patch.install()
    if hashlib.sha256(inspect.getsource(resize).encode()).hexdigest() == patch._SOURCE:
        with torch.inference_mode():
            images = torch.full((1, 3, 10, 9), 0.5)
            assert (utils.lanczos(images, 11, 12) == 127 / 255.).all()
    else:
        assert utils.lanczos is resize


@pytest.mark.parametrize("channels", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_pillow_batch_preserves_shape_and_old_truncation(channels, dtype):
    shape = (2, channels, 9, 8) if channels else (2, 9, 8)
    x = torch.full(shape, .5, dtype=dtype)
    x[1].fill_(1)
    resize = patch._legacy(lambda *_: pytest.fail("missed supported input"))
    result = resize(x, 12, 16)
    assert result.dtype == x.dtype and result.device == x.device
    assert result.shape == ((2, channels, 16, 12) if channels > 1 else (2, 16, 12))
    assert (result[1] == 1).all()
    # Pillow resizes LA and RGBA in premultiplied space. Check the alpha
    # plane in these cases, which also verifies the axis order.
    plane = result[0, -1] if channels > 1 else result[0]
    assert (plane == torch.tensor(127 / 255., dtype=dtype)).all()


def test_legacy_resize_declines_training_and_non_image_data():
    stock = object()
    resize = patch._legacy(lambda *_: stock)
    with torch.enable_grad():
        assert resize(torch.rand(1, 3, 9, 8, requires_grad=True), 11, 12) is stock
    with torch.no_grad():
        assert resize(torch.rand(1, 16, 9, 8), 11, 12) is stock
        assert resize(torch.zeros(1, 3, 9, 8, dtype=torch.int), 11, 12) is stock
