"""Every runtime Metal compile of a `bfloat` kernel pins the language version.

`newLibraryWithSource:` takes its default Metal Shading Language version from
the SDK the host executable was linked against, not from the running macOS.
A Python built against an old SDK (conda's is stamped macOS 12) defaults to
MSL 2.4, which has no `bfloat` type, so the kernel fails to compile at first
use ("unknown type name 'bfloat'"; GitHub issue #3). uv and python.org builds
default to MSL 3.1 or later and never showed it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PATCHES = Path(__file__).resolve().parents[1] / "_patches"
SOURCES = sorted(PATCHES.glob("*_ext/*.mm"))
COMPILE = "newLibraryWithSource"
OPTIONS = re.compile(r"MTLCompileOptions\s*(?:new|alloc)|\[\s*MTLCompileOptions\s+new\s*\]")
PIN = re.compile(r"languageVersion\s*=\s*MTLLanguageVersion4_1")


def _code(text: str) -> str:
    """The file with // comments blanked, so prose about the API is ignored."""
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def _unpinned_sites(text: str) -> list[int]:
    code = _code(text)
    missing = []
    for site in re.finditer(COMPILE, code):
        options = [m.start() for m in OPTIONS.finditer(code, 0, site.start())]
        start = options[-1] if options else 0
        if not PIN.search(code, start, site.start()):
            missing.append(code.count("\n", 0, site.start()) + 1)
    return missing


def test_the_scan_sees_the_extension_sources():
    names = {path.parent.name for path in SOURCES}
    assert {"dit_ext", "krea2_ext", "seedvr2_ext", "wan_ext", "int8_ext"} <= names


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_bfloat_kernels_pin_metal_4_1(path):
    text = path.read_text()
    if COMPILE not in _code(text) or not re.search(r"\bbfloat\b", text):
        pytest.skip("no runtime compile of a bfloat kernel")
    assert _unpinned_sites(text) == [], (
        f"{path.name}: newLibraryWithSource without languageVersion = "
        "MTLLanguageVersion4_1 fails on Pythons linked against an old SDK")


def test_the_scan_reports_a_site_without_a_pin():
    sample = """
      MTLCompileOptions* opts = [MTLCompileOptions new];
      opts.languageVersion = MTLLanguageVersion4_1;
      a = [dev newLibraryWithSource:s options:opts error:&e];
      MTLCompileOptions* other = [MTLCompileOptions new];
      // other.languageVersion = MTLLanguageVersion4_1;
      b = [dev newLibraryWithSource:s options:other error:&e];
    """
    assert _unpinned_sites(sample) == [7]
