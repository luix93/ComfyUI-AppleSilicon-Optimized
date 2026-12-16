import pytest
import torch

from conftest import requires_mps

from _patches import comfykitchen_fp8 as ck


# --- wrapper logic (no comfy_kitchen needed) ---


def test_passthrough_when_not_mps():
    calls = {}

    def fake_orig(qx, scale, output_type=torch.bfloat16):
        calls["dev"] = qx.device.type
        return qx.float()

    wrapped = ck._cpu_dequant_on_mps(fake_orig)
    out = wrapped(torch.zeros(2, 2), torch.ones(1))
    assert calls["dev"] == "cpu"          # orig saw the args unchanged
    assert out.device.type == "cpu"


@requires_mps
def test_reroute_runs_on_cpu_and_returns_to_device():
    seen = {}

    def fake_orig(qx, scale, block_scales, output_type=torch.bfloat16):
        # The whole point: every tensor must arrive on CPU (MPS can't do the fp8 work).
        seen["devs"] = (qx.device.type, scale.device.type, block_scales.device.type)
        return torch.ones(2, 2, dtype=torch.bfloat16)   # CPU float result

    wrapped = ck._cpu_dequant_on_mps(fake_orig)
    # cpu-create + transfer: fp8 fill directly on MPS needs patch #20 (and regressed
    # outright in torch 2.13); this fixture shouldn't depend on another patch.
    qx = torch.zeros(2, 2, dtype=torch.float8_e4m3fn).to("mps")
    out = wrapped(qx, torch.ones(1, device="mps"), torch.zeros(2, 2, dtype=torch.float8_e4m3fn).to("mps"))

    assert seen["devs"] == ("cpu", "cpu", "cpu")
    assert out.device.type == "mps"       # float result moved back to the device


# --- real comfy_kitchen NVFP4 parity on MPS (gated: needs comfy_kitchen + MPS) ---

try:
    import comfy_kitchen.backends.eager.quantization as _q  # noqa: F401
    _HAS_CK = True
except Exception:
    _HAS_CK = False

requires_ck = pytest.mark.skipif(not _HAS_CK, reason="comfy_kitchen not installed in this env")


@requires_mps
@requires_ck
def test_dequantize_nvfp4_mps_matches_cpu():
    import comfy_kitchen.backends.eager.quantization as q

    ck.install()  # idempotent enough for one call; wraps dequantize_nvfp4 on MPS

    torch.manual_seed(0)
    x = torch.randn(256, 256) * 0.3
    pts = torch.tensor(float(x.abs().max()) / (6.0 * 448.0) + 1e-8)
    qx, block_scales = q.quantize_nvfp4(x, pts)             # valid NVFP4 inputs (CPU)

    ref = q.dequantize_nvfp4(qx, pts, block_scales, torch.bfloat16)
    out = q.dequantize_nvfp4(qx.to("mps"), pts.to("mps"), block_scales.to("mps"), torch.bfloat16)

    assert out.device.type == "mps"
    rel = ((out.cpu().float() - ref.float()).abs().max() / (ref.float().abs().max() + 1e-9)).item()
    assert rel < 1e-3, f"NVFP4 MPS dequant rel error {rel:.4e}"


@pytest.mark.parametrize("shape", [(128, 64), (130, 1088), (515, 3840), (1, 16), (257, 80)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("hi_first", [True, False])
def test_nvfp4_metal_decode_equals_the_cpu(shape, dtype, hi_first):
    quantization = pytest.importorskip("comfy_kitchen.backends.eager.quantization")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS only")
    n, k = shape
    g = torch.Generator().manual_seed(n + k)
    codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    blocks = ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512
    scales = torch.randint(0, 127, (blocks,), generator=g, dtype=torch.uint8)      # every finite scale, denormals too
    scales = scales.view(torch.float8_e4m3fn).reshape(((n + 127) // 128) * 128, -1)
    tensor_scale = torch.tensor(0.0123456789)
    original = quantization.dequantize_nvfp4
    while getattr(original, "__closure__", None) and "wrapped" in original.__name__:
        original = next(c.cell_contents for c in original.__closure__ if callable(c.cell_contents))
    want = original(codes, tensor_scale, scales, dtype, hi_first)
    got = ck._nvfp4_on_mps(codes.to("mps"), tensor_scale.to("mps"), scales.view(torch.uint8).to("mps").view(torch.float8_e4m3fn), dtype, hi_first)
    raw = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert got is not None and torch.equal(got.cpu().view(raw), want.contiguous().view(raw))


def test_nvfp4_declines_what_it_does_not_cover(monkeypatch):
    if not torch.backends.mps.is_available():
        pytest.skip("MPS only")
    codes = torch.zeros((16, 16), dtype=torch.uint8, device="mps")
    scales = torch.zeros(512, dtype=torch.uint8, device="mps").view(torch.float8_e4m3fn)
    one = torch.ones(())
    assert ck._nvfp4_on_mps(codes, one, scales) is not None
    assert ck._nvfp4_on_mps(codes, one, scales, torch.float16) is None
    assert ck._nvfp4_on_mps(codes.t(), one, scales) is None
    assert ck._nvfp4_on_mps(codes, one, scales[:256]) is None
    monkeypatch.setenv("ASFP8_NVFP4_MPS", "0")
    assert ck._nvfp4_on_mps(codes, one, scales) is None
