"""Check, install or roll back the optional MAGI-2 node set. No downloads or server control."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

ROOT = Path(__file__).resolve().parent
STREAM = "custom_nodes/ComfyUI-MAGI2Wrapper/backend/stream.py"
WRAPPER = "custom_nodes/ComfyUI-MAGI2Wrapper/"
# Only replace the unmodified files from the previous Mac package.
PREVIOUS_FILES = {
    WRAPPER + "nodes.py": "7c925ba1efd12b80503de95a8e2864d8098b21ec49e796ae2ed838b0873eaf44",
    WRAPPER + "backend/sampler.py": "44b0981693e2f9a96540c07d291baac7aebb51719a7f0ece195cc7780164d9bf",
    "custom_nodes/ComfyUI-MAGI2Wrapper/README.md": "868167a721429ded467f145fb1eb5f5dcb38da2a3a159b9b90d3f87e64d27e8f",
    "custom_nodes/ComfyUI-MAGI2Wrapper/BENCHMARKS.md": "465331b51083c78aaec8d47f8c2df5a71293c489584a84602a75c9b714be23ac",
    "custom_nodes/MAGI2MacDense/README.md": "08afe05cc51b3f8c30d03e37231615448d68087509c85390299c444a141eae61",
    "custom_nodes/MAGI2MacDense/tiles/README.md": "ef7c550f8e297b7d84a8ea1e83e27f366ce1f3b6e97bcffa47bf854157d70840",
}
LIBRARY = Path("user/default/workflows/00 MAGI-2")
STARTERS = (15, 25, 28, 30)
WORKFLOW_IDS = set(range(1, 32)) - {5, 23, 24}
NODES = {
    "ComfyUI-MAGI2Wrapper",
    "MAGI2MacDense",
    "MAGI2MacBF16",
    "MAGI2MacKeep",
    "MAGI2MacLong",
    "MAGI2MacQueue",
    "MAGI2MacSpark",
}
SAMPLE = "MAGI2-Breakwater-50-12.5fps.mp4"


def check(ok, text):
    if not ok:
        raise ValueError(str(text))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clean(p):
    check(
        not p.is_absolute() and ".." not in p.parts and p.name and str(p) != ".", f"Invalid package path {p}"
    )
    return p


def local(directory, relative):
    check(directory.is_absolute() and directory.is_dir(), f"Missing directory {directory}")
    p = directory
    for part in clean(Path(relative)).parts:
        p = p / part
        check(not p.is_symlink(), f"Refusing a symlink at {p}")
    return p


def sources():
    checked = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        value, name = line.split("  ", 1)
        p = local(ROOT, name)
        check(name not in checked and p.is_file() and digest(p) == value, f"Check failed for {name}")
        checked[name] = value
    nodes = {
        Path(n).parts[1]
        for n in checked
        if n.startswith("custom_nodes/") and n.endswith("/__init__.py") and len(Path(n).parts) == 3
    }
    check(nodes == NODES, "The archive is missing a node")
    pairs = {Path(n).name for n in checked if n.startswith("workflows/")}
    check(
        len(pairs) == len(WORKFLOW_IDS) and {int(n[:2]) for n in pairs} == WORKFLOW_IDS
        and pairs == {Path(n).name for n in checked if n.startswith("api/")},
        "Incomplete workflow pairs",
    )
    check(STREAM in checked and "sample/" + SAMPLE in checked, "Missing wrapper or sample")
    return checked


def select_files(checked, numbers, copy_sample=False):
    """Filter only after verifying the complete distribution. None selects all graph IDs."""
    available = {int(Path(n).name[:2]): n for n in checked if n.startswith("workflows/")}
    selected = set(available if numbers is None else numbers)
    unknown = selected - available.keys()
    check(selected and not unknown, f"Unknown workflow numbers {sorted(unknown)}")
    keep = {available[i] for i in selected}
    files = {}
    for name, value in checked.items():
        if name.startswith("workflows/") and name not in keep:
            continue
        # Keep upstream test fixtures in the distribution, outside the template picker.
        if name.startswith(WRAPPER + "tests/"):
            continue
        if name == "sample/" + SAMPLE and not copy_sample:
            continue
        files[name] = value
    return files, selected


def inspect_models(folder, selected):
    if 25 in selected:
        model = folder / "frame_interpolation/rife_v4.26.safetensors"
        check(
            model.is_file() and model.stat().st_size == 22674688, f"Missing or incomplete RIFE v4.26 at {model}"
        )
        print("Found RIFE 4.26 by size.")
    with (ROOT / "model-files.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows) == 60, "Unexpected MAGI-2 manifest")
    for row in rows:
        path = folder / "magi2" / clean(Path(row["relative_to_magi2"]))
        check(
            path.is_file() and path.stat().st_size == int(row["bytes"]),
            f"Missing or incomplete model file {path}",
        )
    print(f"Found {len(rows)} MAGI-2 files by size. No weights copied.")


def target(core, inputs, name):
    rel = clean(Path(name))
    if rel.parts[0] == "custom_nodes" and len(rel.parts) >= 3 and rel.parts[1] in NODES:
        return local(core, rel)
    if rel.parts[0] == "workflows" and len(rel.parts) == 2 and rel.suffix == ".json":
        return local(core, LIBRARY / rel.name)
    if name == "sample/" + SAMPLE:
        return local(inputs, SAMPLE)
    return None


def plan(core, inputs, checked):
    pins = json.loads((ROOT / "custom_nodes/MAGI2MacBF16/backend.json").read_text())["stream.py"]
    check(checked[STREAM] == pins[1], "Stream selector mismatch")
    actions = {}
    identical = 0
    for name, value in checked.items():
        p = target(core, inputs, name)
        if p is None:
            continue
        check(p != ROOT / name, "Extract outside your live custom_nodes first")
        if p.exists():
            check(p.is_file(), f"Unexpected directory at {p}")
            current = digest(p)
            if current == value:
                identical += 1
                continue
            check(
                (name == STREAM and current == pins[0]) or current == PREVIOUS_FILES.get(name),
                f"Existing file differs. Preserving it and stopping before installation: {p}",
            )
            actions[name] = current
        else:
            actions[name] = None
    return actions, identical


def place(p, data, previous=None):
    """Publish only a complete file. Never replace a new file created by another process."""
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(p.stat().st_mode) if previous is not None else 0o644
    with tempfile.NamedTemporaryFile(dir=p.parent, prefix=".magi2-", delete=False) as t:
        temp = Path(t.name)
        t.write(data)
        t.flush()
        os.fsync(t.fileno())
    try:
        temp.chmod(mode)
        check(temp.read_bytes() == data, f"Staging failed for {p}")
        if previous is None:
            os.link(temp, p)
        else:
            check(not p.is_symlink() and digest(p) == previous, f"File changed while installing {p}")
            os.replace(temp, p)
    finally:
        temp.unlink(missing_ok=True)


def restore(core, inputs, checked, backup):
    check(
        backup.parent == core.parent and backup.name.startswith("rollback-magi2-plus-"),
        "Use the backup created for this ComfyUI installation",
    )
    journal = json.loads(local(backup, "actions.json").read_text())
    check(
        journal["comfyui"] == str(core) and journal["input"] == str(inputs),
        "ComfyUI or input directory differs",
    )
    check(journal["manifest"] == digest(ROOT / "SHA256SUMS.txt"), "Use the package that created the backup")
    todo = []
    for name, old in journal["actions"].items():
        check(name in checked and (old is None or name == STREAM or old == PREVIOUS_FILES.get(name)),
              "Unexpected rollback entry")
        dest = target(core, inputs, name)
        check(dest is not None, "Unexpected rollback destination")
        if not dest.exists() and old is None:
            continue
        if old is not None:
            source = local(backup, name)
            check(digest(source) == old, f"Changed backup at {source}")
            if dest.is_file() and digest(dest) == old:
                continue
        check(
            dest.is_file() and digest(dest) == checked[name],
            f"User change detected. Preserve {dest} before rollback",
        )
        todo.append((name, dest, old))
    dirs = set()
    for name, dest, old in reversed(todo):
        if old is not None:
            place(dest, local(backup, name).read_bytes(), checked[name])
        else:
            check(not dest.is_symlink() and digest(dest) == checked[name], f"File changed: {dest}")
            dest.unlink()
            if name.startswith("custom_nodes/"):
                dirs.update(
                    p
                    for p in dest.parents
                    if p.is_relative_to(core / "custom_nodes") and p != core / "custom_nodes"
                )
            elif name.startswith("workflows/"):
                dirs.add(dest.parent)
    for p in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
        if p.is_dir() and not p.is_symlink() and not any(p.iterdir()):
            p.rmdir()
    print("Restored", len(todo), "paths. Existing workflows and modified files were preserved.")


def install(core, inputs, checked, actions):
    label = datetime.now(timezone.utc).strftime("rollback-magi2-plus-%Y%m%dT%H%M%S%fZ")
    backup = core.parent / label
    backup.mkdir(mode=0o700)
    for name, old in actions.items():
        if old is not None:
            copy = local(backup, name)
            place(copy, local(core, name).read_bytes())
            check(digest(copy) == old, f"Unable to confirm backup of {name}")
    log = dict(
        comfyui=str(core), input=str(inputs), manifest=digest(ROOT / "SHA256SUMS.txt"), actions=actions
    )
    place(backup / "actions.json", (json.dumps(log, indent=2) + "\n").encode())
    print("Rollback folder", backup, flush=True)
    written = []
    try:
        for name, old in actions.items():
            dest = target(core, inputs, name)
            data = local(ROOT, name).read_bytes()
            check(hashlib.sha256(data).hexdigest() == checked[name], f"Source changed {name}")
            place(dest, data, old)
            written.append((dest, name, old))
        pending, identical = plan(core, inputs, checked)
        check(not pending, "Installed files failed verification")
        print(
            "Verified", identical, "runtime, workflow and sample files. Restart ComfyUI to pick up changes."
        )
    except BaseException:
        for dest, name, old in reversed(written):
            if dest.is_file() and not dest.is_symlink() and digest(dest) == checked[name]:
                if old is not None:
                    place(dest, local(backup, name).read_bytes(), checked[name])
                else:
                    dest.unlink()
        raise
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfyui", type=Path, help="Directory that contains main.py")
    parser.add_argument(
        "--input-dir", type=Path, help="Override ComfyUI/input when Desktop uses shared inputs"
    )
    parser.add_argument("--models-dir", type=Path, help="Check model file sizes in an existing model folder")
    parser.add_argument("--copy-sample", action="store_true", help="Also copy the reference MP4 to input")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--only", type=int, nargs="+", help="Workflow numbers, e.g. --only 28 30 31")
    subset.add_argument("--all-workflows", action="store_true",
                        help=f"Include all 28 Metal workflows. Defaults to {', '.join(map(str, STARTERS))}.")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--install", action="store_true", help="Apply changes after the read-only preflight")
    choice.add_argument("--rollback", type=Path, help="The rollback folder printed during this installation")
    args = parser.parse_args()
    if args.rollback and (args.only or args.all_workflows or args.copy_sample):
        parser.error("Rollback uses its saved selection. Omit --only, --all-workflows and --copy-sample.")
    core = args.comfyui.expanduser().resolve()
    inputs = (args.input_dir or core / "input").expanduser().resolve()
    check((core / "main.py").is_file() and (core / "custom_nodes").is_dir(), "ComfyUI root not found")
    check(not args.copy_sample or inputs.is_dir(), "Create the input directory or set --input-dir to an existing one")
    checked = sources()
    if args.rollback:
        restore(core, inputs, checked, args.rollback.expanduser().resolve())
        return
    numbers = None if args.all_workflows else args.only or STARTERS
    files, selected = select_files(checked, numbers, args.copy_sample)
    print("Selected workflows", ", ".join(f"{n:02}" for n in sorted(selected)))
    if args.models_dir:
        inspect_models(args.models_dir.expanduser().resolve(), selected)
    actions, identical = plan(core, inputs, files)
    print(
        f"Checked {len(checked)} package files. {identical} unchanged, {sum(v is None for v in actions.values())} new, {sum(v is not None for v in actions.values())} to update."
    )
    if args.install and actions:
        install(core, inputs, files, actions)
    elif not args.install:
        print("Read-only check. No files written.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc))
