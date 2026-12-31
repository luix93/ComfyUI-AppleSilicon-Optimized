"""The template picker should show visual starters, independent of user workflows."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAGI = ROOT / "integrations/magi2"
M5 = ROOT / "integrations/m5_comfy050"


def test_template_picker_only_lists_starters():
    # ComfyUI's /workflow_templates endpoint globs each of these non-recursively.
    paths = [
        p for directory in ("example_workflows", "example", "examples", "workflow", "workflows")
        for p in (ROOT / directory).glob("*.json")
    ]
    assert len(paths) == 5
    assert {p.stem for p in paths} == {
        "apple_silicon_prompt_studio", "apple_silicon_vsr_neural_image",
        "apple_silicon_vsr_neural_video",
        "h3_spark", "pi_h3_4step_spark",
    }
    for p in (ROOT / "workflows").rglob("*.json"):
        if p.name.endswith(".api.json"):
            continue
        d = json.loads(p.read_bytes())
        assert d["nodes"] and isinstance(d["links"], list)
        assert any(n["type"].startswith("AppleSilicon") for n in d["nodes"])
        assert not any("SPEED" in n["type"] or "HarvestToConfig" in n["type"] for n in d["nodes"])
    for p in (ROOT / "workflows/api").glob("*.api.json"):
        d = json.loads(p.read_bytes())
        assert d and all("class_type" in n and "inputs" in n for n in d.values())
        assert any(n["class_type"].startswith("AppleSilicon") for n in d.values())


def test_h3_comparisons_keep_their_sampler_schedule_and_video_settings():
    # A missing combo widget can shift every later positional value on import.
    for stem in ("h3_motion_cache", "h3_spectrum_fast", "h3_spectrum_protected"):
        graph = json.loads((ROOT / "workflows/advanced" / f"{stem}.json").read_bytes())
        api = json.loads((ROOT / "workflows/api" / f"{stem}.api.json").read_bytes())
        nodes = {n["type"]: n for n in graph["nodes"]}
        expected = {n["class_type"]: n["inputs"] for n in api.values()}
        for kind in ("KSamplerSelect", "BasicScheduler", "CreateVideo"):
            node = nodes[kind]
            widgets = [p["name"] for p in node["inputs"] if "widget" in p]
            assert len(widgets) == len(node["widgets_values"])
            values = dict(zip(widgets, node["widgets_values"]))
            assert values == node["widgets_values_named"]
            for name, value in values.items():
                assert value == expected[kind].get(name, "auto")
        assert nodes["KSamplerSelect"]["widgets_values"] == ["res_multistep"]
        assert nodes["BasicScheduler"]["widgets_values"] == ["simple", 20, 1]
        assert nodes["CreateVideo"]["widgets_values_named"]["bit_depth"] == 8
        by_id = {n["id"]: n for n in graph["nodes"]}
        for link, sender, output, receiver, port, kind in graph["links"]:
            src = by_id[sender]["outputs"][output]
            dst = by_id[receiver]["inputs"][port]
            assert dst["type"] == kind == src["type"]
            assert link in src["links"] and dst["link"] == link


def run(script, *args, ok=True):
    result = subprocess.run(
        [sys.executable, "-B", str(script), *map(str, args)], capture_output=True, text=True, timeout=60
    )
    assert (result.returncode == 0) == ok, (result.stdout, result.stderr)
    return result.stdout + result.stderr


def numbers(folder):
    return {int(p.name[:2]) for p in folder.glob("[0-9][0-9] *.json")}


def test_m5_starters_and_full_install(tmp_path):
    wf, inputs = tmp_path / "workflows", tmp_path / "inputs"
    out = wf / "01 M5 Ultra - ComfyUI 0.50"
    args = (M5 / "install_examples.py", "--input", inputs, "--workflows", wf)
    run(*args)
    assert not wf.exists() and not inputs.exists()
    run(*args, "--apply")
    assert numbers(out) == {1, 5, 12, 15}
    assert not (inputs / "M5-Demos/odd-meter.flac").exists()
    assert "Added 0 files" in run(*args, "--apply")
    run(*args, "--apply", "--only", "13")
    assert numbers(out) == {1, 5, 12, 13, 15}
    run(*args, "--apply", "--all-workflows")
    assert numbers(out) == {1, 5, 6, 11, 12, 13, 15}
    assert "Added 0 files" in run(*args, "--apply")
    run(*args, "--only", "1", "--all-workflows", ok=False)


def test_magi_starters_additions_and_rollback(tmp_path):
    core = tmp_path / "ComfyUI"
    for name in ("input", "custom_nodes"):
        (core / name).mkdir(parents=True)
    (core / "main.py").touch()
    destination = core / "user/default/workflows/00 MAGI-2"
    args = (MAGI / "install_magi2.py", core)
    upstream = core / "custom_nodes/ComfyUI-MAGI2Wrapper/examples"
    run(*args)
    assert not destination.exists() and not list((core / "custom_nodes").iterdir())
    for number in ("5", "23", "24", "32"):
        run(*args, "--only", number, "--install", ok=False)
    assert not destination.exists()
    run(*args, "--install")
    assert numbers(destination) == {15, 25, 28, 30}
    assert not list((core / "input").iterdir())
    assert not upstream.exists()
    assert "0 new" in run(*args, "--install")
    backup = next(tmp_path.glob("rollback-magi2-plus-*"))
    run(*args, "--install", "--only", "31", "31")
    assert numbers(destination) == {15, 25, 28, 30, 31}
    extra = next(p for p in tmp_path.glob("rollback-magi2-plus-*") if p != backup)
    run(*args, "--rollback", extra)
    assert numbers(destination) == {15, 25, 28, 30}
    saved = destination / "my version.json"
    saved.write_text("{}")
    run(*args, "--rollback", backup)
    assert list(destination.iterdir()) == [saved]
    assert not list((core / "input").iterdir())
    run(*args, "--only", "28", "--install")
    assert not list((core / "input").iterdir())
    assert numbers(destination) == {28}
    run(*args, "--all-workflows", "--copy-sample", "--install")
    assert numbers(destination) == set(range(1, 32)) - {5, 23, 24}
    assert not upstream.exists()
    assert len(list((core / "input").glob("*.mp4"))) == 1
    assert saved.read_text() == "{}"
    local = next(destination.glob("31 *.json"))
    local.write_text("custom")
    assert "0 new" in run(*args, "--install")
    assert "Preserving" in run(*args, "--install", "--all-workflows", ok=False)
    assert local.read_text() == "custom"
