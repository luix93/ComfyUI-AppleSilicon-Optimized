"""The one-value-per-thread channel RMS kernel against wan_ext's, byte for byte."""
from pathlib import Path

import pytest
import torch

from _patches import wan_vae_fast as patch

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def _original(dtype):
    source = (Path(patch.__file__).parent / "wan_ext/wan_kernels.mm").read_text()
    header = source[source.index("#include <metal_stdlib>"):source.index("// LayerNorm (no affine)")]
    body = source[source.index("#define CR_ITERS"):source.index("// Build the folded conv2d")]
    return torch.mps.compile_shader((header + body).replace("@DT@", dtype).replace("@DTN@", dtype))


@requires_mps
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch,channels,spatial", [
    (4, 256, 9984),     # Wan 2.2 full-resolution stage, cropped
    (2, 1024, 15600),   # Wan 2.2: many channels, few spatial values
    (1, 1024, 3900),
    (16, 96, 4099),     # Wan 2.1 chunk, a partial group at the end
    (3, 37, 259),
])
@pytest.mark.parametrize("silu", [False, True])
def test_fine_kernel_equals_wan_ext(dtype, batch, channels, spatial, silu, monkeypatch):
    name = "bfloat" if dtype == torch.bfloat16 else "half"
    torch.manual_seed(spatial + channels)
    with torch.inference_mode():
        # contiguous tensors with a storage offset, as views into a pooled buffer have
        x = (torch.randn(batch * channels * spatial + 1, device="mps") * 3).to(dtype)[1:].view(batch, channels, spatial)
        x[0, :, 0] = 0                                    # an all-zero column takes the eps branch
        gamma = torch.randn(channels + 1, device="mps").to(dtype)[1:]
        scale, eps = channels ** 0.5, 1e-12
        expected = torch.empty_like(x)
        _original(name).chan_rms(x, gamma, expected, channels, spatial, batch, float(scale), float(eps), int(silu),
                                 threads=batch * ((spatial + 8191) // 8192) * 256, group_size=256)
        monkeypatch.setattr(patch, "_kernel", None)       # the fine route must not need the native module
        before = patch.fine_calls
        out = patch._rms3(x, gamma, scale, eps, silu)
        assert patch.fine_calls == before + 1
    assert out.dtype == dtype and out.shape == x.shape
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@requires_mps
def test_switch_restores_wan_ext(monkeypatch):
    calls = []

    class Native:
        @staticmethod
        def chan_rms(x, gamma, scale, eps, silu):
            calls.append((tuple(x.shape), silu))
            return x

    monkeypatch.setattr(patch, "_kernel", Native)
    monkeypatch.setenv("ASFP8_WAN_VAE_RMS_FINE", "0")
    x = torch.zeros(1, 4, 256, device="mps", dtype=torch.bfloat16)
    with torch.inference_mode():
        assert patch._rms3(x, torch.ones(4, device="mps", dtype=torch.bfloat16), 2.0, 1e-12, True) is x
    assert calls == [((1, 4, 256), True)]
