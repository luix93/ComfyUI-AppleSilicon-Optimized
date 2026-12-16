"""PAN2 on MPS: the fused q/k RMSNorm + RoPE against Kitchen's eager chain."""
import importlib
from types import SimpleNamespace

import pytest
import torch

from _patches import pan2_fast as patch, qwen21_fast

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def _table(tokens, device):
    """A (1, N, 1, 64, 2, 2) FP32 rotation table shaped like PAN2.rope's."""
    angle = torch.rand(tokens, 64) * 6.283
    cos, sin = angle.cos(), angle.sin()
    return torch.stack([cos, -sin, sin, cos], -1).view(1, tokens, 1, 64, 2, 2).to(device).contiguous()


@pytest.fixture
def wired(monkeypatch):
    eager = importlib.import_module("comfy_kitchen.backends.eager.rope")
    ck = SimpleNamespace(rms_rope=eager.rms_rope)
    model = SimpleNamespace(comfy=SimpleNamespace(model_management=SimpleNamespace(in_training=False),
                                                  quant_ops=SimpleNamespace(ck=ck)))
    ops = SimpleNamespace(cast_bias_weight=lambda norm, x, offloadable=False: (norm.weight, None, None),
                          uncast_bias_weight=lambda *args: None)

    def original(q, k, q_norm, k_norm, pe):
        return eager.rms_rope(q, k, pe, q_norm.weight, k_norm.weight, q_norm.eps)
    monkeypatch.setattr(patch, "_model", model)
    monkeypatch.setattr(patch, "_ops", ops)
    monkeypatch.setattr(patch, "_original_rms_rope", original)
    monkeypatch.setattr(patch, "calls", {"rms_rope": 0, "rms_rope_eager": 0})
    return original


def test_rope_supported_layout():
    q = torch.empty(1, 300, 32, 128, dtype=torch.bfloat16)
    pe = torch.empty(1, 300, 1, 64, 2, 2)
    assert not patch.rope_supported(q, q, pe)                                  # not on MPS
    if torch.backends.mps.is_available():
        with torch.inference_mode():
            q, pe = q.to("mps"), pe.to("mps")
            assert patch.rope_supported(q, q, pe)
            assert not patch.rope_supported(q.expand(2, -1, -1, -1).contiguous(), q.expand(2, -1, -1, -1).contiguous(), pe)
            assert not patch.rope_supported(q.to(torch.float16), q.to(torch.float16), pe)
            assert not patch.rope_supported(q, q, pe[:, :299])
            assert not patch.rope_supported(q, q, pe.to(torch.bfloat16))
            assert not patch.rope_supported(q[:, :, :16].contiguous(), q[:, :, :16].contiguous(), pe)


@requires_mps
@pytest.mark.parametrize("tokens", [1, 255, 1477, 4097])
def test_fused_rms_rope_equals_the_eager_chain(wired, tokens):
    if qwen21_fast._lib() is None:
        pytest.skip("kernel unavailable")
    torch.manual_seed(tokens)
    with torch.inference_mode():
        q = (torch.randn(1, tokens, 32, 128, device="mps") * 4).to(torch.bfloat16)
        k = (torch.randn(1, tokens, 32, 128, device="mps") * 0.03).to(torch.bfloat16)
        q[0, 0, 0] = 0                                                          # a zero head
        pe = _table(tokens, "mps")
        q_norm = SimpleNamespace(eps=1e-6, weight=torch.randn(128, device="mps").to(torch.bfloat16))
        k_norm = SimpleNamespace(eps=1e-6, weight=torch.randn(128, device="mps").to(torch.bfloat16))
        oq, ok = patch.rms_rope(q, k, q_norm, k_norm, pe)
        rq, rk = wired(q, k, q_norm, k_norm, pe)
    assert patch.calls == {"rms_rope": 1, "rms_rope_eager": 0}
    assert torch.equal(oq.view(torch.int16), rq.view(torch.int16))
    assert torch.equal(ok.view(torch.int16), rk.view(torch.int16))


@requires_mps
def test_other_layouts_keep_the_original(wired, monkeypatch):
    with torch.inference_mode():
        q = torch.randn(2, 64, 32, 128, device="mps").to(torch.bfloat16)        # batch of two
        pe = _table(64, "mps")
        norm = SimpleNamespace(eps=1e-6, weight=torch.ones(128, device="mps", dtype=torch.bfloat16))
        patch.rms_rope(q, q, norm, norm, pe)
        assert patch.calls == {"rms_rope": 0, "rms_rope_eager": 1}
        monkeypatch.setenv("ASFP8_PAN2_ROPE", "0")
        patch.rms_rope(q[:1].contiguous(), q[:1].contiguous(), norm, norm, pe)
        assert patch.calls == {"rms_rope": 0, "rms_rope_eager": 2}
