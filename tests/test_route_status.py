"""Guards that stand a route down must say so (GitHub issue #2)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from _patches import route_status

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean():
    route_status._reset_for_tests()
    yield
    route_status._reset_for_tests()


def test_nothing_is_printed_when_every_route_is_on():
    assert route_status.lines() == []
    printed = []
    route_status.report(printed.append)
    assert printed == []


def test_the_startup_block_names_each_route_and_its_reason(monkeypatch):
    monkeypatch.setattr(route_status, "comfyui_version", lambda: "0.45.0")
    route_status.stand_down("MOSS INT8 FFN route", "comfy/ops.py differs")
    route_status.stand_down("YuE2 RoPE fusion", "comfy/text_encoders/llama.py differs")
    printed = []
    route_status.report(printed.append)
    assert printed[0].startswith("[AppleSilicon-Optimized] 2 fast routes are off on ComfyUI 0.45.0")
    assert "  MOSS INT8 FFN route: comfy/ops.py differs" in printed[1]
    assert "  YuE2 RoPE fusion: comfy/text_encoders/llama.py differs" in printed[2]
    assert "tested on ComfyUI 0.50.0 (0.47.1, 0.48.2 and 0.49.1 also pass" in printed[-1]


@pytest.mark.parametrize("version", route_status.ACCEPTED_COMFYUI)
def test_a_checked_core_gets_no_update_advice(monkeypatch, version):
    monkeypatch.setattr(route_status, "comfyui_version", lambda: version)
    route_status.stand_down("Flux.3 fast route", "Comfy Kitchen 9.9.9 is not a checked version")
    lines = route_status.lines()
    assert lines[0].startswith("1 fast route is off")
    assert not any("Updating ComfyUI" in line for line in lines)


def test_a_route_is_reported_once():
    route_status.stand_down("MOSS fast route", "first reason")
    route_status.stand_down("MOSS fast route", "second reason")
    assert route_status.off() == {"MOSS fast route": "first reason"}


def test_a_guard_evaluated_after_startup_logs_on_its_own(caplog):
    route_status.report(lambda line: None)
    with caplog.at_level("WARNING"):
        route_status.stand_down("YuE2 RoPE fusion", "comfy/text_encoders/llama.py differs")
        route_status.stand_down("YuE2 RoPE fusion", "comfy/text_encoders/llama.py differs")
    assert [r.getMessage() for r in caplog.records] == [
        "[AppleSilicon-Optimized] YuE2 RoPE fusion is off: comfy/text_encoders/llama.py differs. "
        "The model runs at ComfyUI's own speed."]


def test_the_latest_checked_core_is_the_one_the_readme_names():
    readme = (ROOT / "README.md").read_text()
    assert f"Latest core check on ComfyUI v{route_status.TESTED_COMFYUI}" in readme


@pytest.mark.parametrize("module", [
    "moss_fast", "flux3_fast", "fibo2_fast", "seedvr2_fast", "yue2_rope_mps",
    "vision_preprocessors", "qwen35_decode"])
def test_source_guarded_routes_report_their_stand_down(module):
    text = (ROOT / "_patches" / f"{module}.py").read_text()
    assert re.search(r"route_status\.stand_down\(", text), module
