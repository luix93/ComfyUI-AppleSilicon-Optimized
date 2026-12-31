"""Verify the offline package, workflow pairs and measurement records. Requires no ComfyUI or GPU."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from install_magi2 import ROOT, SAMPLE, STREAM, WORKFLOW_IDS, check, sources


def read(name):
    return json.loads((ROOT / name).read_bytes())


def verify_backend(checked):
    backend = str(Path(STREAM).parent)
    pins = read("custom_nodes/MAGI2MacBF16/backend.json")
    for name, value in pins.items():
        check(checked[backend + "/" + name] == (value[1] if name == "stream.py" else value), name)
    for folder in ("Keep", "Long", "Queue"):
        pins = read("custom_nodes/MAGI2Mac" + folder + "/tested.json")
        if folder == "Long":
            pins = {"native": pins}
        if "overlay" in pins:
            check(checked[STREAM] == pins["overlay"], folder)
        for group, dir_name in [("native", "MAGI2MacBF16"), ("dense", "MAGI2MacDense")]:
            for n, sha in pins.get(group, {}).items():
                check(checked[f"custom_nodes/{dir_name}/{n}"] == sha, n)


def verify_graphs(checked):
    graphs = {}
    ids = set()
    count = 0
    for name in sorted(p for p in checked if p.startswith("workflows/")):
        ui = read(name)
        api = read("api/" + Path(name).name)
        index = {n["id"]: n for n in ui["nodes"]}
        check(len(index) == len(ui["nodes"]) and ui["id"] not in ids, name)
        ids.add(ui["id"])
        check(set(api) == {str(k) for k, n in index.items() if n["type"] != "MarkdownNote"}, name)
        for key, node in api.items():
            check(node["class_type"] == index[int(key)]["type"] != "MAGI2TraceCheck", name)
        seen = set()
        for lid, src, slot, dst, port, kind in ui["links"]:
            check(lid not in seen and lid <= ui["last_link_id"], name)
            seen.add(lid)
            entry = index[dst]["inputs"][port]
            out = index[src]["outputs"][slot]
            check(
                entry["type"] == kind == out["type"] and entry["link"] == lid and lid in out["links"],
                name,
            )
            check(api[str(dst)]["inputs"][entry["name"]] == [str(src), slot], name)
        check(
            sum(isinstance(x, list) for node in api.values() for x in node["inputs"].values())
            == len(seen),
            name,
        )
        count += len(seen)
        graphs[int(Path(name).name[:2])] = api
    check(set(graphs) == WORKFLOW_IDS and count == 275, "Incomplete workflow set")
    for key, graph in graphs.items():
        check(any(n["class_type"].startswith("MAGI2") and n["class_type"].endswith("Metal")
                  for n in graph.values()), f"Missing custom Metal node in {key}")
    for reference, candidate in ((14, 15), (17, 18)):
        for k in ("1", "2", "3", "4", "5", "6"):
            check(
                graphs[reference][k]["inputs"] == graphs[candidate][k]["inputs"],
                "Different BF16 inputs",
            )
        for key in ("bf16_attention", "bf16_experts", "direct_unpack"):
            check(
                graphs[reference]["11"]["inputs"][key] is False
                and graphs[candidate]["11"]["inputs"][key] is True,
                key,
            )
    saves = [v for v in graphs[25].values() if v["class_type"] == "SaveVideo"]
    check(len(saves) == 2 and graphs[25]["24"]["inputs"]["images"] == ["5", 0], "RIFE wiring")
    for index, control, ratio in [(28, 19, 12.5), (29, 16, 17.5)]:
        g = graphs[index]
        for k in ("1", "3", "4", "5", "6", "12"):
            check(
                g[k]["inputs"] == graphs[control][k]["inputs"], f"Changed Spark control {index}/{k}"
            )
        check(
            g["11"]["inputs"]
            == dict(graphs[control]["11"]["inputs"], video_tiles=False, tile_percent=ratio),
            "Spark INT8 options",
        )
        check(
            g["13"]["class_type"] == "MAGI2SparkMetal"
            and g["13"]["inputs"] == dict(swap=["12", 0], enabled=True, tile_percent=ratio),
            "Spark selector",
        )
        check(
            g["2"]["inputs"] == dict(graphs[control]["2"]["inputs"], swap=["13", 0]),
            "Spark model connection",
        )
    for index, variant in ((30, "logsnr"), (31, "shifted")):
        name = f"unipc2_bh2_{variant}"
        g = graphs[index]
        check(g.keys() == graphs[28].keys(), "Different Breakwater nodes")
        for key, node in graphs[28].items():
            if key == "4":
                check(g[key]["inputs"] == dict(node["inputs"], steps=8, sampler_name=name),
                      "Changed UniPC sampler settings")
            elif key != "7":
                check(g[key] == node, f"Different Breakwater control {index}/{key}")
        ui = read(next(f for f in checked if f.startswith(f"workflows/{index} ")))
        sampler = next(node for node in ui["nodes"] if node["id"] == 4)
        check(sampler["widgets_values"] == [896, 512, 10, 12.5, 8, 370, "fixed", name],
              "UniPC widget order")
    return len(graphs), count


def verify_results(checked):
    records = read("results/runs.json")
    receipt = read("results/Four-receipt.json")
    earlier = {"Published " + v["tag"]: v for v in receipt["media"]}
    check(
        receipt["checked"]
        and earlier["Published spatial50"]["rawSHA256"] == checked["sample/" + SAMPLE],
        "Sample hash",
    )
    with (ROOT / "results/comparisons.csv").open(newline="") as stream:
        comparisons = list(csv.DictReader(stream))
    check(len(comparisons) == 11, "Comparison count")
    for row in comparisons:
        after = records[row["after_id"]]
        before_id = row["before_id"]
        if before_id in earlier:
            seconds = earlier[before_id]["seconds"]
            check(after["promptSHA256"] == receipt["promptSHA256"], before_id)
        else:
            before = records[before_id]
            check(
                before["attention"] == "PyTorch BF16"
                and before["inputSHA256"] == after["inputSHA256"],
                before_id,
            )
            seconds = before["wallS"]
        check(
            float(row["before_s"]) == seconds and float(row["after_s"]) == after["wallS"], before_id
        )
        check(float(row["speedup"]) == round(seconds / after["wallS"], 5), before_id)
        check(float(row["saved_s"]) == round(seconds - after["wallS"], 3), before_id)
    matches = 0
    for path in checked:
        if path.startswith("results/proofs/"):
            proof = read(path)
            check(proof.get("pass", proof.get("match")) is True, path)
            if proof.get("exact_trajectory"):
                check(
                    len(proof["trajectory"]) == 18 and all(x["match"] for x in proof["trajectory"]),
                    path,
                )
                matches += 1
    check(matches == 6, "Incomplete trajectory records")
    return len(comparisons), matches


def verify_spark(checked):
    import ast
    import math
    import statistics

    folder = "results/spark/"

    def record(name):
        return read(folder + name + ".json")

    src = ast.parse((ROOT / "custom_nodes/MAGI2MacSpark/shader.py").read_text())
    pins = next(
        ast.literal_eval(s.value)
        for s in src.body
        if isinstance(s, ast.Assign) and getattr(s.targets[0], "id", "") == "PINS"
    )
    for p, digest in pins.items():
        check(checked["custom_nodes/MAGI2MacDense/" + p] == digest, "Spark INT8 dependency changed")
    numeric = record("numerical")
    for k in (
        "selector",
        "analytical",
        "topk_per_head",
        "group_order",
        "dense_suffix",
        "replay_equal",
    ):
        check(numeric[k] is True, k)
    check(
        numeric["fused_vs_external_sink_rel"] < 0.003
        and numeric["vs_fp32_sparse_rel"] < 0.065
        and numeric["lse_mae"] < 0.025,
        "Spark numerical check",
    )
    replay = record("matched")
    layers = [2, 7, 13, 19, 25, 31, 37]
    check([c["layer"] for c in replay["case"]] == layers, "Spark replay layers")
    for name, stats in replay["mean"].items():
        cases = [c["tests"][name] for c in replay["case"]]
        for c in cases:
            check(len(c["ms"]) == 5 and c["median_ms"] == statistics.median(c["ms"]), "Replay timing")
            if name.endswith("r64"):
                check(c["protected_equal"] and c["max_abs"] == 0, "Protected query mismatch")
        for field in ("relative", "median_ms", "cosine"):
            check(stats[field] == round(statistics.mean(c[field] for c in cases), 7), "Layer average")
    sinks = record("real-sinks")
    check(
        [s["layer"] for s in sinks] == layers
        and all(
            s["relative"] < 0.003
            and s["suffixEqual"]
            and s["distinctGroupOrders"] == s["groupsWithEightDistinctRouteTables"] == 8
            for s in sinks
        ),
        "Grouped sink test",
    )
    cov = record("coverage")
    check(
        cov["spark"] == 576
        and cov["dense"] == 64
        and cov["perStep"] == ["DD" + "S" * 36 + "DD"] * 16,
        "Spark route coverage",
    )
    check(
        cov["valid"] == 58383
        and cov["selected"] == 112
        and cov["videoTiles"] == 896
        and cov["protected"] == 1039,
        "Spark budget",
    )
    run = record("run")
    for name, digest in run["source"].items():
        check(checked[name] == digest, name)
    check(
        checked[next(n for n in checked if n.startswith("api/28 "))] == run["graph"],
        "Spark graph mismatch",
    )
    timing = record("timing")
    old = read("results/runs.json")
    agreement = record("agreement")
    check(len(timing) == 5 and len(agreement["pairs"]) == 7, "Matched exports")
    for k, row in timing.items():
        if k != "spark":
            base = old[row["id"]]
            for field in ("wallS", "samplerS", "recordedStepsS", "peakGiB", "workflow"):
                check(row[field] == base[field], k + " " + field)
        else:
            check(row["mp4"] == record("media")["sha256"], "Spark clip checksum")
        for field in (
            "seed",
            "width",
            "height",
            "frames",
            "fps",
            "steps",
            "cacheGiB",
            "promptSHA256",
        ):
            check(row[field] == timing["spark"][field], field)
        check(row["mp4"] == agreement["takes"][k]["sha256"], k + " clip checksum")
    with (ROOT / folder / "frames.csv").open(newline="") as stream:
        frames = list(csv.DictReader(stream))
    end = agreement["through"]
    check(end == min(t["action"] for t in agreement["takes"].values()), "Common action span")
    for pair, r in agreement["pairs"].items():
        aligned = [f for f in frames if f["pair"] == pair]
        check([int(f["frame"]) for f in aligned] == list(range(1, 126)), pair)
        check(all(math.isclose(float(f["seconds"]), i / 12.5) for i, f in enumerate(aligned)), pair)
        check(
            round(statistics.mean(float(f["ssimY"]) for f in aligned[:end]), 6)
            == r["action"]["meanSSIM_Y"],
            "SSIM " + pair,
        )
        check(
            round(statistics.mean(float(f["mae"]) for f in aligned[:end]), 5)
            == r["action"]["meanAbsY"],
            "MAE " + pair,
        )
    with (ROOT / folder / "breakwater.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    check(len(table) == 5, "Spark timing rows")
    for entry, row in zip(table, timing.values()):
        check(entry["mp4"] == row["mp4"] and float(entry["wallS"]) == row["wallS"], "Timing row")
        check(
            float(entry["versusSparkSpeedup"]) == round(row["wallS"] / timing["spark"]["wallS"], 6),
            "Speed ratio",
        )
    return len(layers), len(frames)


def verify_unipc(checked):
    import statistics

    folder = "results/unipc/"
    ref = read("results/spark/timing.json")["spark"]
    parity = read(folder + "parity.json")
    check(parity["grids"] == 600 and parity["updates"] == {"cpu": 636, "mps": 636}, "UniPC2 checks")
    check(parity["eight"]["euler"] == parity["eight"]["unipc2_bh2_shifted"], "Shifted grids")
    for name, digest in read(folder + "source.json").items():
        # Keep the captured paths in the run record. Only the fixtures moved.
        shipped = name.replace("ComfyUI-MAGI2Wrapper/examples/", "ComfyUI-MAGI2Wrapper/tests/fixtures/")
        check(checked[shipped] == digest, "Changed sampler source " + name)
    with (ROOT / folder / "Timings.csv").open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    with (ROOT / folder / "Steps.csv").open(newline="") as stream:
        timings = list(csv.DictReader(stream))
    check(len(runs) == 3 and len(timings) == 32, "Sampler timing rows")
    check(runs[0]["mp4SHA256"] == ref["mp4"] and float(runs[0]["wallS"]) == ref["wallS"], "Euler baseline")
    for record, idx in zip(runs, [28, 30, 31]):
        graph = read(next(f for f in checked if f.startswith(f"api/{idx} ")))
        sampler = graph["4"]["inputs"]
        steps = sampler["steps"]
        check(int(record["workflow"]) == idx and int(record["steps"]) == steps, "Sampler workflow")
        check(record["sampler"] == sampler.get("sampler_name", "euler"), "Sampler mode")
        check(record["promptSHA256"] == ref["promptSHA256"], "Breakwater prompt")
        check(all(float(record[k]) == ref[k] for k in ("seed", "fps", "width", "height", "frames")), "Clip settings")
        check(int(record["sparkCalls"]) == steps * 36 and int(record["denseCalls"]) == steps * 4, "Attention coverage")
        run = [r for r in timings if r["mode"] == record["mode"]]
        check([int(r["step"]) for r in run] == list(range(1, steps + 1)), "Unordered steps")
        median = statistics.median(float(r["seconds"]) for r in run[1:])
        check(round(median, 2) == float(record["medianWarmStepS"]), "Warm step")
        wall = float(record["wallS"])
        check(round(ref["wallS"] / wall, 5) == float(record["speedup"]), "Sampler speed ratio")
        check(round(ref["wallS"] - wall, 3) == float(record["savedS"]), "Sampler saving")
    sims = read(folder + "Similarity.json")
    through = min(int(r["actionFrames"]) for r in runs)
    check(sims["through"] == through and len(sims["pairs"]) == 3, "Frame comparisons")
    for pair in sims["pairs"].values():
        for key, avg, digits in (("ssimY", "meanSSIM", 6), ("mae", "meanMAE", 5)):
            check(len(pair[key]) == 125 and round(statistics.mean(pair[key][:through]), digits) == pair[avg],
                  "Frame average " + key)


def main():
    checked = sources()
    for name in checked:
        if name.endswith(".py"):
            compile((ROOT / name).read_bytes(), name, "exec")
    verify_backend(checked)
    graphs, links = verify_graphs(checked)
    pairs, proofs = verify_results(checked)
    layers, frames = verify_spark(checked)
    verify_unipc(checked)
    print("Verified both UniPC2 records, 32 step timings and 375 frame comparisons.")
    print(f"Verified Spark on {layers} tensor captures, 640 dispatches and {frames} paired frames.")
    print(
        f"Verified {len(checked)} files, {graphs} graph pairs, {links} links, {pairs} timing comparisons and {proofs} complete sampler comparisons."
    )


if __name__ == "__main__":
    main()
