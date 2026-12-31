"""Check, apply or restore the optional stream hooks in a matching Apple MAGI-2 wrapper.

With just a directory argument this script checks hashes without writing files.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def update(home, wrapper, action="check"):
    root = Path(wrapper).expanduser().resolve() / "backend"
    source = root / "stream.py"
    backup = root / "stream.py.before-m5-bf16"
    pins = json.loads((home / "MAGI2MacBF16/backend.json").read_text())
    original, hooked = pins.pop("stream.py")
    require(
        source.is_file() and not source.is_symlink(),
        "Pass the wrapper directory containing backend/stream.py.",
    )
    require(not backup.is_symlink(), "Unexpected backup symlink. No change made.")
    current = source.read_bytes()
    signature = sha(current)
    require(signature in (original, hooked), "Unrecognized stream.py. No change made.")
    if action != "restore":
        for name, value in pins.items():
            f = root / name
            require(
                f.is_file() and sha(f.read_bytes()) == value, f"Unrecognized backend/{name}. No change made."
            )
    if (
        action == "check"
        or (action == "apply" and signature == hooked)
        or (action == "restore" and signature == original)
    ):
        print("Verified", source, "with hooks" if signature == hooked else "without hooks")
        return
    if action == "apply":
        edits = json.loads((home / "optional/edits.json").read_text())
        lines = current.decode("utf-8").splitlines(keepends=True)
        for start, end, replacement in reversed(edits):
            lines[start:end] = replacement
        result = "".join(lines).encode()
        require(sha(result) == hooked, "Patch verification failed. No change made.")
        if backup.exists():
            require(
                backup.is_file() and sha(backup.read_bytes()) == original,
                "A different backup exists. No change made.",
            )
        else:
            with backup.open("xb") as f:
                f.write(current)
                f.flush()
                os.fsync(f.fileno())
            require(sha(backup.read_bytes()) == original, "Could not verify backup.")
    elif action == "restore":
        require(backup.is_file(), "No original backup here. No change made.")
        result = backup.read_bytes()
        require(sha(result) == original, "The backup differs from the original. No change made.")
    else:
        raise ValueError(action)
    # Verify both the expected input and resulting file before replacing the module.
    mode = stat.S_IMODE(source.stat().st_mode)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as t:
        temp = Path(t.name)
        t.write(result)
        t.flush()
        os.fsync(t.fileno())
    try:
        temp.chmod(mode)
        require(
            temp.read_bytes() == result and not source.is_symlink() and source.read_bytes() == current,
            "Files changed during verification. No change to stream.py.",
        )
        os.replace(temp, source)
    finally:
        temp.unlink(missing_ok=True)
    require(source.read_bytes() == result, "Could not verify result.")
    print("Updated", source, sha(result), "Original backup", backup)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wrapper", type=Path)
    p.add_argument("action", choices=("check", "apply", "restore"), nargs="?", default="check")
    args = p.parse_args()
    update(Path(__file__).resolve().parent, args.wrapper, args.action)
