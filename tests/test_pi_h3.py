"""Portable pi-H3 checks. No model downloads, GPU or separate extension required."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from _patches import pi_h3
from _patches.minimax_h3_presets import SPARSE_PRESETS

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [ROOT / "workflows/pi_h3_4step_spark.json", *sorted((ROOT / "workflows/pi_h3").glob("*.json"))]


@pytest.mark.parametrize("steps", ["2", "4"])
@pytest.mark.parametrize("spark", [True, False])
def test_matched_adapter_and_schedule(steps, spark, monkeypatch):
    calls = []

    def load(model, name):
        calls.append(("load", model, name))
        return "patched"

    def shift(model):
        calls.append(("shift", model))
        return "shifted"

    def accelerate(self, model, **kwargs):
        calls.append(("accelerate", model, kwargs))
        sampling = SimpleNamespace(percent_to_sigma=lambda percent: 1.0 - percent)
        return (SimpleNamespace(get_model_object=lambda key: {"model_sampling": sampling}[key]),)

    monkeypatch.setattr(pi_h3, "_load", load)
    monkeypatch.setattr(pi_h3, "_shift", shift)
    monkeypatch.setattr(pi_h3.AppleSiliconH3QuickAcceleration, "apply", accelerate)
    model, sigmas = pi_h3.AppleSiliconPiH3().apply("base", steps, spark, True)
    assert model.get_model_object("model_sampling")
    expected = [1, 1/3, 0] if steps == "2" else [1, 5/7, 3/7, 1/7, 0]
    torch.testing.assert_close(sigmas, torch.tensor(expected))
    assert SPARSE_PRESETS[pi_h3.SPARK]["sparse_topk_ratio"] == 0.125
    assert calls == [
        ("load", "base", f"pi_h3_1_5_{steps}step_dwd_adapter_int8_convrot.safetensors"),
        ("shift", "patched"),
        ("accelerate", "shifted", dict(cache="Off", sparse=pi_h3.SPARK if spark else "Off",
                                        tokens="Off", log_activity=True)),
    ]


def test_reject_unsupported_step_or_model_before_loading():
    with pytest.raises(ValueError, match="2 or 4"):
        pi_h3.AppleSiliconPiH3().apply(None, "3", False)
    for image_model, pdd_steps in [("minimax_h3_image", 1), ("flux", 1), ("minimax_h3", 4)]:
        config = SimpleNamespace(unet_config=dict(image_model=image_model, pdd_steps=pdd_steps))
        model = SimpleNamespace(model=SimpleNamespace(model_config=config))
        with pytest.raises(ValueError, match="FL2VA"):
            pi_h3.AppleSiliconPiH3().apply(model, "4", True)


def test_lookup_and_standalone_coexistence(monkeypatch, tmp_path):
    files = []
    paths = SimpleNamespace(get_full_path=lambda *_: None, get_filename_list=lambda _: files,
                            get_full_path_or_raise=lambda _, f: str(tmp_path / f),
                            get_folder_paths=lambda _: [tmp_path])
    monkeypatch.setitem(sys.modules, "folder_paths", paths)
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS={}))
    name = pi_h3.ADAPTERS["2"]
    with pytest.raises(FileNotFoundError, match="models/loras"):
        pi_h3._resolve_adapter(name)
    files.append("pi-H3/" + name)
    assert pi_h3._resolve_adapter(name) == str(tmp_path / files[0])
    files.append("other/" + name)
    with pytest.raises(ValueError, match="Multiple copies"):
        pi_h3._resolve_adapter(name)
    assert not pi_h3._standalone_installed()
    assert all(c.DEPRECATED for c in pi_h3._LEGACY.values())
    (tmp_path / "ComfyUI-piFlow").mkdir()
    (tmp_path / "ComfyUI-piFlow/__init__.py").touch()
    assert pi_h3._standalone_installed()


def test_workflow_coverage():
    choices = set()
    for path in EXAMPLES:
        nodes = {n["type"]: n for n in json.loads(path.read_text())["nodes"]}
        if "AppleSiliconPiH3" in nodes:
            _, height, frames = nodes["MiniMaxH3ImageToVideo"]["widgets_values"][-3:]
            steps, spark, _ = nodes["AppleSiliconPiH3"]["widgets_values"]
            choices.add((height, frames, steps, spark))
    for height in (480, 768):
        for steps in ("2", "4"):
            for spark in (False, True):
                assert (height, 243, steps, spark) in choices
    assert (768, 362, "2", False) in choices
    assert (480, 124, "4", True) in choices


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_graph_ports_and_defaults(path):
    graph = json.loads(path.read_text())
    nodes = {n["id"]: n for n in graph["nodes"]}
    by_type = {n["type"]: n for n in nodes.values()}
    assert not set(by_type).intersection(pi_h3._LEGACY)
    edges = {}
    for link, sender, output, receiver, slot, kind in graph["links"]:
        src = nodes[sender]["outputs"][output]
        dst = nodes[receiver]["inputs"][slot]
        assert link in src["links"] and link == dst["link"]
        assert src["type"] == dst["type"] == kind
        edges[nodes[receiver]["type"], dst["name"]] = (nodes[sender]["type"], output)
    assert by_type["RandomNoise"]["widgets_values"] == [812764035, "fixed"]
    if "AppleSiliconPiH3" in by_type:
        assert by_type["KSamplerSelect"]["widgets_values"] == ["euler"]
        assert edges["BasicGuider", "model"] == ("AppleSiliconPiH3", 0)
        assert edges["SamplerCustomAdvanced", "sigmas"] == ("AppleSiliconPiH3", 1)
        assert edges["AppleSiliconPiH3Decode", "samples"] == ("SamplerCustomAdvanced", 0)
        assert edges["VAEDecodeAudio", "samples"] == ("SamplerCustomAdvanced", 0)
        assert edges["CreateVideo", "images"] == ("AppleSiliconPiH3Decode", 0)
        assert edges["CreateVideo", "audio"] == ("VAEDecodeAudio", 0)
        assert "AppleSiliconH3QuickAcceleration" not in by_type
    else:
        assert by_type["BasicScheduler"]["widgets_values"][1] == 20
