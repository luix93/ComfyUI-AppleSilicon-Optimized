#!/usr/bin/env python3
"""Check model files and copy selected local ComfyUI examples. Offline and non-overwriting."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
FOLDER = "01 M5 Ultra - ComfyUI 0.50"
STARTERS = (1, 5, 12, 15)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def under(root, key):
    """The selected root may itself be on a symlinked volume."""
    root = root.resolve()
    relative = Path(key)
    if not key or relative.is_absolute() or ".." in relative.parts or "\\" in key:
        raise ValueError(f"Invalid relative path {key!r}")
    p = root / relative
    if not p.resolve().is_relative_to(root) or p.is_symlink():
        raise ValueError(f"Unexpected link at {p}")
    return p


def check_model(path, info, full):
    if not path.is_file():
        return "missing"
    if path.stat().st_size != info["bytes"]:
        return "different file size"
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 2 <= length <= min(info["bytes"] - 8, 100_000_000):
            return "invalid SafeTensors header length"
        try:
            head = json.loads(stream.read(length))
        except (ValueError, UnicodeError):
            return "invalid SafeTensors header"
    if not isinstance(head, dict):
        return "invalid SafeTensors object"
    head.pop("__metadata__", None)
    if len(head) != info["tensors"]:
        return "different tensor count"
    if "dflash_tensors" in info and sum("dflash" in k for k in head) != info["dflash_tensors"]:
        return "different drafter"
    if full and digest(path) != info["sha256"]:
        return "different SHA-256"
    return None


def copy_new(src, dst):
    """Publish a complete file exclusively, including if another installer races us."""
    dst.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".m5-example-", dir=dst.parent) as temp:
        staging = Path(temp) / "new"
        shutil.copyfile(src, staging)
        if digest(staging) != digest(src):
            raise OSError(f"Copy check failed for {src}")
        os.link(staging, dst)


def plan(manifest, selected, workflows, inputs):
    jobs = []
    media = set()
    for filename in selected:
        jobs.append(
            (under(ROOT / "workflows", filename), under(workflows, FOLDER + "/" + filename))
        )
        media.update(manifest["workflows"][filename]["inputs"])
        if filename.startswith(("05 ", "18 ")):
            media.add("M5-Demos/mosaic.png")
    for key in sorted(media):
        src = under(ROOT / "input", key)
        if digest(src) != manifest["input"][key]["sha256"]:
            raise ValueError(f"Example input changed in the distribution: {key}")
        jobs.append((src, under(inputs, key)))
    new = []
    for src, dst in jobs:
        if not src.is_file():
            raise FileNotFoundError(src)
        if not dst.exists():
            new.append((src, dst))
        elif not dst.is_file() or digest(src) != digest(dst):
            raise FileExistsError(f"Different content at {dst}. No files were replaced.")
    return new


def select(manifest, numbers):
    available = {int(key[:2]): key for key in manifest["workflows"]}
    if not numbers:
        return list(available.values())
    unknown = set(numbers) - set(available)
    if unknown:
        raise ValueError(f"Unknown preset numbers {sorted(unknown)}")
    return [available[i] for i in sorted(set(numbers))]


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--models", type=Path, help="ComfyUI models root. Check filenames, sizes and tensor counts."
    )
    cli.add_argument(
        "--sha256",
        action="store_true",
        help="Also read every selected model and compare its full SHA-256.",
    )
    cli.add_argument("--workflows", type=Path, help="ComfyUI user/default/workflows directory.")
    cli.add_argument(
        "--input", type=Path, help="ComfyUI input directory. Use the same one as the launcher."
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--only", type=int, nargs="+", help="Workflow numbers, e.g. --only 1 5 15")
    group.add_argument("--all-workflows", action="store_true",
                       help=f"Include all seven examples. Defaults to {', '.join(map(str, STARTERS))}.")
    cli.add_argument(
        "--apply",
        action="store_true",
        help="Create missing example files. The default is a dry run.",
    )
    opts = cli.parse_args(args)
    if opts.sha256 and not opts.models:
        cli.error("--sha256 needs --models")
    if bool(opts.workflows) != bool(opts.input) or (opts.apply and not opts.input):
        cli.error("Supply --workflows and --input together to plan or apply a copy.")
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    selected = select(manifest, None if opts.all_workflows else opts.only or STARTERS)
    names = sorted({p for k in selected for p in manifest["workflows"][k]["models"]})
    total = sum(manifest["models"][p]["bytes"] for p in names)
    print(f"{len(selected)} workflows, {len(names)} model files, {total / 2**30:.2f} GiB")
    issues = 0
    if opts.models:
        for key in names:
            meta = manifest["models"][key]
            path = under(opts.models, key)
            issue = check_model(path, meta, opts.sha256)
            if issue:
                print(issue, key)
                issues += 1
        print(
            f"{len(names) - issues}/{len(names)} models passed",
            "including SHA-256" if opts.sha256 else "using sizes and headers",
        )
    if opts.input:
        new = plan(manifest, selected, opts.workflows, opts.input)
        for src, dst in new:
            print("Create" if opts.apply and not issues else "Would create", dst)
        if opts.apply and not issues:
            for src, dst in new:
                copy_new(src, dst)
            print(f"Added {len(new)} files. Existing files are unchanged.")
        elif opts.apply:
            print("Model check failed. No examples were installed.")
    if not opts.input and not opts.models:
        print("\n".join(selected))
        print("Use --help to check models or install examples.")
    return int(issues != 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as err:
        print(err, file=sys.stderr)
        sys.exit(1)
