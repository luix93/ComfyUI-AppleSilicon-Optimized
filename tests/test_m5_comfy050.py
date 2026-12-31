"""The offline presets should round-trip without relying on a developer's filesystem."""

import csv
import importlib.util
import json
from pathlib import Path
import struct
import pytest


ROOT = Path(__file__).resolve().parents[1] / "integrations/m5_comfy050"
spec = importlib.util.spec_from_file_location("example_installer", ROOT / "install_examples.py")
inst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inst)
M = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def test_examples_match_inventory():
    audit = ROOT.parents[1] / "benchmarks/data"
    coverage = json.loads((audit / "comfy050-inventory-dec29.json").read_bytes())
    with (audit / "comfy050-template-coverage-dec29.csv").open(newline="", encoding="utf-8") as file:
        references = list(csv.DictReader(file))
    assert len(references) == 55
    assert len({r["upstream_template"] for r in references}) == 12
    assert sum(r["match"] == "INT8 replacement" for r in references) == 2
    for row in references:
        name = row["installed"]
        assert name in coverage["models"] and Path(name).parts[0] == row["category"]
        if row["match"] == "filename":
            assert Path(name).name == row["requested"]
        else:
            assert "int8_convrot" in name
        numbers = [int(i) for i in row["example_ids"].split(" / ")]
        for preset in inst.select(coverage, numbers):
            assert name in coverage["workflows"][preset]["models"]
    assert len(coverage["workflows"]) == 20 and len(coverage["models"]) == 51
    assert len(M["workflows"]) == 7 and len(M["models"]) == 29
    assert all(coverage["workflows"][name] == w for name, w in M["workflows"].items())
    assert all(coverage["models"][key] == v for key, v in M["models"].items())
    assert set(M["workflows"]) == {p.name for p in (ROOT / "workflows").glob("*.json")}
    assert set(M["workflows"]) == {p.name for p in (ROOT / "api").glob("*.json")}
    assert set(M["models"]) == {key for v in M["workflows"].values() for key in v["models"]}
    uuids = set()
    for filename, w in M["workflows"].items():
        ui = json.loads((ROOT / "workflows" / filename).read_text(encoding="utf-8"))
        api = json.loads((ROOT / "api" / filename).read_text(encoding="utf-8"))
        assert ui["id"] not in uuids
        uuids.add(ui["id"])
        assert len(api) == w["nodes"] and len(api) > 1
        assert all(t["class_type"] for t in api.values())
        assert any(t["class_type"].startswith("AppleSilicon") for t in api.values())
        assert not any(v in str((ui, api)) for v in ("/Users/", "/Volumes/", "C:\\Users\\"))
        for name in w["models"]:
            if any(n["class_type"] == "AppleSiliconTatamiSimple" for n in api.values()) and name.startswith("loras/comfy_tatami_"):
                node = next(n for n in ui["nodes"] if n["type"] == "AppleSiliconTatamiSimple")
                assert Path(name).name in {m["name"] for m in node["properties"]["models"]}
            else:
                assert Path(name).name in str(api)
            assert len(M["models"][name]["sha256"]) == 64
            assert M["models"][name]["bytes"] > 0
            source = M["models"][name]
            assert len(source["revision"]) == 40 and "/" in source["repo"]
            assert source["source"] and "://" not in source["source"]
        for name in w["inputs"]:
            assert name in str(api) and name in M["input"]
    for name, meta in M["input"].items():
        p = ROOT / "input" / name
        assert p.stat().st_size == meta["bytes"]
        assert inst.digest(p) == meta["sha256"]


def test_preset_settings():
    def api(number):
        return json.loads((ROOT / "api" / inst.select(M, [number])[0]).read_text(encoding="utf-8"))

    assert api(1)["24:25"]["inputs"]["precision"] == "INT8 ConvRot · fast"

    for idx in (5, 6):
        graph = api(idx)
        assert graph["49"]["class_type"] == "AppleSiliconTatamiSimple"
        assert graph["49"]["inputs"]["mode"] == "Runtime · fast"
        assert [graph[str(i)]["inputs"]["model"] for i in (59, 56, 73, 75, 86)] == [["49", j] for j in range(5)]
    assert api(12)["165"]["inputs"]["approximate_references"] is True
    assert api(12)["165"]["inputs"]["adapter_mode"] == "fast_runtime"
    assert api(12)["145"]["inputs"]["model"] == api(12)["147"]["inputs"]["model"] == ["165", 0]
    assert api(11)["162"]["inputs"]["value"] is False
    assert api(12)["162"]["inputs"]["value"] is True
    assert api(13)["2"]["inputs"]["vae_name"].endswith("_int8_convrot.safetensors")
    assert api(13)["15"]["inputs"]["cache"] == "Forecast Cache · 0.20"
    assert all(n["class_type"] != "ForecastCache" for n in api(13).values())
    assert api(15)["21"]["inputs"]["fps"] == ["13", 2]
    assert api(15)["4"]["inputs"]["clip_name"] == "umt5_xxl_int8_convrot.safetensors"
    assert api(15)["28"]["class_type"] == "AppleSiliconWanSimple"
    assert api(15)["28"]["inputs"]["attention"] == "Dense Metal · INT8"


def test_library_omits_standard_templates():
    assert {int(k[:2]) for k in M["workflows"]} == {1, 5, 6, 11, 12, 13, 15}
    assert set(M["input"]) == {p for w in M["workflows"].values() for p in w["inputs"]} | {
        "M5-Demos/mosaic.png"
    }
    assert {p.relative_to(ROOT / "input").as_posix()
            for p in (ROOT / "input").rglob("*") if p.is_file()} == set(M["input"])
    with pytest.raises(ValueError):
        inst.select(M, [2])


def test_installer_is_offline_and_idempotent(tmp_path):
    wf, inp = tmp_path / "workflows", tmp_path / "input"
    args = ["--only", "1", "--workflows", str(wf), "--input", str(inp)]
    assert inst.main(args) == 0 and not wf.exists() and not inp.exists()
    assert inst.main(args + ["--apply"]) == 0
    assert len(list(wf.rglob("*.json"))) == 1
    assert inst.plan(M, inst.select(M, [1]), wf, inp) == []
    changed = next(inp.rglob("*.png"))
    changed.write_bytes(b"local sample")
    with pytest.raises(FileExistsError):
        inst.main(args + ["--apply"])
    assert changed.read_bytes() == b"local sample"
    with pytest.raises(ValueError):
        inst.select(M, [95])
    with pytest.raises(ValueError):
        inst.under(tmp_path, "../test")


def test_mismatched_models_block_copy(tmp_path):
    assert (
        inst.main(
            [
                "--models",
                str(tmp_path),
                "--only",
                "1",
                "--workflows",
                str(tmp_path / "wf"),
                "--input",
                str(tmp_path / "i"),
                "--apply",
            ]
        )
        == 1
    )
    assert not (tmp_path / "wf").exists()
    p = tmp_path / "tiny.safetensors"
    b = json.dumps({"a.dflash.weight": dict(dtype="U8", shape=[1], data_offsets=[0, 1])}).encode()
    p.write_bytes(struct.pack("<Q", len(b)) + b + b"\0")
    meta = dict(tensors=1, bytes=p.stat().st_size, dflash_tensors=1, sha256=inst.digest(p))
    assert inst.check_model(p, meta, True) is None
    p.write_bytes(p.read_bytes()[:-1] + b"\1")
    assert inst.check_model(p, meta, True) == "different SHA-256"
    meta["dflash_tensors"] = 2
    assert inst.check_model(p, meta, False) == "different drafter"
