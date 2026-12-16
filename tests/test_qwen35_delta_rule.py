"""Qwen3.5's chunked gated-delta rule: two Metal loops with PyTorch's bytes."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


def _inputs(length, heads, seed=0):
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16).to("mps")
    q, k, v = (rand(1, length, heads, 128) for _ in range(3))
    k[:, 1::2] = k[:, :1]                                   # repeated keys: the solve and the state have work to do
    return dict(query=q, key=k, value=v, g=-(torch.rand(1, length, heads, generator=g) * .05).to("mps"), beta=rand(1, length, heads).sigmoid())


def _original():
    import inspect
    qwen35 = pytest.importorskip("comfy.text_encoders.qwen35")
    return inspect.unwrap(qwen35.torch_chunk_gated_delta_rule)


@pytest.mark.parametrize("length,heads", [(256, 16), (257, 16), (1000, 16), (2111, 16), (640, 32), (4096, 16)])
def test_same_bytes_as_pytorch(length, heads):
    from _patches import qwen35_delta_rule as fast
    with torch.inference_mode():
        inputs = _inputs(length, heads, seed=length)
        want, got = _original()(**inputs, output_final_state=True), fast.rule(**inputs, output_final_state=True)
    assert torch.equal(want[0].view(torch.int16), got[0].view(torch.int16)) and want[0].isfinite().all()
    assert torch.equal(want[1].view(torch.int32), got[1].view(torch.int32))


def test_short_or_unusual_calls_keep_the_original(monkeypatch):
    from _patches import qwen35_delta_rule as fast
    seen = []

    def original(query, key, value, g, beta, **kwargs):
        seen.append(query.shape[1])
        return "original", None
    wrapped = fast._wrap(original)
    monkeypatch.setattr(fast, "_selftest", lambda *a: True)
    with torch.inference_mode():
        short, long = _inputs(150, 16), _inputs(700, 16)
        assert wrapped(**short)[0] == "original"                                  # fewer than 64 matrices: another sum order
        assert wrapped(**long, initial_state=torch.zeros(1, device="mps"))[0] == "original"
        assert torch.is_tensor(wrapped(**long)[0]) and seen == [150, 700]
        monkeypatch.setenv("ASFP8_DELTA_RULE", "0")
        assert wrapped(**long)[0] == "original"
    monkeypatch.delenv("ASFP8_DELTA_RULE")
    monkeypatch.setattr(fast, "_selftest", lambda *a: False)                       # a machine that adds differently
    with torch.inference_mode():
        assert wrapped(**long)[0] == "original"
    assert wrapped(**{k: v.clone() for k, v in long.items()})[0] == "original"     # with gradients


def test_selftest_detects_another_order(monkeypatch):
    from _patches import qwen35_delta_rule as fast
    monkeypatch.setattr(fast, "_tested", {})
    real = fast.rule
    with torch.inference_mode():
        assert fast._selftest(_original(), 16, torch.device("mps"))
        fast._tested.clear()
        monkeypatch.setattr(fast, "rule", lambda q, k, v, g, b, s=False: real(q * 1.0, k, v, g * (1 + 2 ** -20), b, s))
        assert not fast._selftest(_original(), 16, torch.device("mps"))
