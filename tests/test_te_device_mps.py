"""Text-encoder GPU redirect: the size gate that keeps oversized encoders on the CPU."""
from types import SimpleNamespace

import pytest
import torch

from _patches import te_device_mps as patch

GIB = 2**30


@pytest.mark.parametrize("ram_gb,expected_gb", [(24, 16), (48, 16), (64, 19.2), (128, 38.4), (256, 76.8)])
def test_default_limit_scales_with_ram(monkeypatch, ram_gb, expected_gb):
    monkeypatch.delenv("ASFP8_TE_MPS_MAX_GB", raising=False)
    assert patch.max_gpu_bytes(ram_gb * GIB) == pytest.approx(expected_gb * GIB, rel=1e-9)


@pytest.mark.parametrize("value,expected", [("12", 12 * GIB), ("0", None), ("-1", None), ("7.5", int(7.5 * GIB))])
def test_env_sets_or_removes_the_limit(monkeypatch, value, expected):
    monkeypatch.setenv("ASFP8_TE_MPS_MAX_GB", value)
    assert patch.max_gpu_bytes(48 * GIB) == expected


def test_invalid_env_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("ASFP8_TE_MPS_MAX_GB", "plenty")
    assert patch.max_gpu_bytes(48 * GIB) == 16 * GIB


def test_weights_bytes_counts_stored_tensors_not_cast_size():
    sd = {"a": torch.zeros(1000, dtype=torch.int8), "b": torch.zeros(10, dtype=torch.float32), "meta": "x"}
    assert patch.weights_bytes([sd, sd]) == 2 * (1000 + 40)
    assert patch.weights_bytes(sd) == 1040          # a checkpoint passes one dict
    assert patch.weights_bytes([], parameters=500) == 1000


def _arm(monkeypatch, *, stock="cpu", device="mps", limit_gb="16"):
    monkeypatch.setenv("ASFP8_TE_MPS_MAX_GB", limit_gb)
    monkeypatch.setattr(patch, "_orig", lambda: SimpleNamespace(type=stock))
    monkeypatch.setattr(patch, "_mm", SimpleNamespace(get_torch_device=lambda: SimpleNamespace(type=device)))


def _encoder(gib):
    # A zero-stride view reports the size without allocating it.
    return [{"w": torch.zeros(1, dtype=torch.int8).expand(int(gib * GIB))}]


def test_oversized_encoder_keeps_the_stock_cpu_placement(monkeypatch, capsys):
    _arm(monkeypatch)
    assert patch._keeps_stock_device({"state_dict": _encoder(26), "model_options": {}})
    assert "kept on the CPU" in capsys.readouterr().out
    assert not patch._keeps_stock_device({"state_dict": _encoder(9.5), "model_options": {}})


def test_gate_respects_explicit_choices(monkeypatch):
    _arm(monkeypatch)
    big = _encoder(26)
    assert not patch._keeps_stock_device({"state_dict": big, "model_options": {"load_device": "mps"}})
    assert not patch._keeps_stock_device({"state_dict": big, "no_init": True})
    _arm(monkeypatch, limit_gb="0")
    assert not patch._keeps_stock_device({"state_dict": big})
    _arm(monkeypatch, stock="mps")          # --gpu-only: ComfyUI itself chose the GPU
    assert not patch._keeps_stock_device({"state_dict": big})
    _arm(monkeypatch, device="cpu")         # --cpu run
    assert not patch._keeps_stock_device({"state_dict": big})


def test_wrapped_clip_init_passes_cpu_only_for_oversized_encoders(monkeypatch):
    sd = pytest.importorskip("comfy.sd")
    seen = []

    def fake_init(self, target=None, embedding_directory=None, no_init=False, tokenizer_data={}, parameters=0,
                  state_dict=[], model_options={}, disable_dynamic=False):
        seen.append(dict(model_options))

    monkeypatch.setattr(sd.CLIP, "__init__", fake_init)
    _arm(monkeypatch)
    patch._install_size_gate()
    caller_options = {"dtype": torch.float16}
    sd.CLIP("target", parameters=1, state_dict=_encoder(26), model_options=caller_options)
    sd.CLIP("target", parameters=1, state_dict=_encoder(5), model_options=caller_options)
    assert seen[0]["load_device"] == torch.device("cpu") and seen[0]["dtype"] == torch.float16
    assert "load_device" not in seen[1]
    assert "load_device" not in caller_options      # the caller's dict is not mutated
