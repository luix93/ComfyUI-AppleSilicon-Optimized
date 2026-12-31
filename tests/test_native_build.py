"""Ninja must see the same inputs through two links to one installation."""
import importlib
from pathlib import Path

import pytest
import torch.utils.cpp_extension as cpp

from _patches import _common, _native_build


def test_cache_follows_the_physical_checkout_and_runtime(tmp_path, monkeypatch):
    a, b = tmp_path / "source a", tmp_path / "source b"
    a.mkdir()
    b.mkdir()
    alias = tmp_path / "another name"
    alias.symlink_to(a, target_is_directory=True)
    monkeypatch.setattr(_native_build, "__file__", str(a / "_native_build.py"))
    first = _native_build.build_root()
    monkeypatch.setattr(_native_build, "__file__", str(alias / "_native_build.py"))
    assert _native_build.build_root() == first
    monkeypatch.setattr(_native_build, "__file__", str(b / "_native_build.py"))
    second = _native_build.build_root()
    assert second != first
    monkeypatch.setattr(_native_build.torch, "__file__", str(tmp_path / "other_torch.py"))
    assert _native_build.build_root() not in (first, second)


@pytest.mark.parametrize("name", [
    "dit", "fp8", "fp8s", "int8", "krea2", "mfa4", "minimax_vae", "seedvr2", "sol", "wan",
])
def test_linked_pack_preserves_source_path(name, tmp_path, monkeypatch):
    loader = importlib.import_module(f"_patches.{name}_ext.loader")
    monkeypatch.setattr(_common, "has_matrix_units", lambda: True)
    for switch in ("DIT_EXT", "FP8_EXT", "FP8_SGEMM", "INT8_EXT", "ATTN_ROUTER", "SOL_EXT"):
        monkeypatch.setenv("ASFP8_" + switch, "1")
    monkeypatch.setattr(loader.shutil, "which", lambda binary: binary)
    monkeypatch.setattr(loader, "_NOSPACE_ROOT", str(tmp_path / "build"))
    monkeypatch.setattr(cpp, "load", lambda **args: args)
    source = Path(loader.__file__).resolve()
    builds = []
    for link in ("first link", "second link"):
        alias = tmp_path / link
        alias.symlink_to(source.parent, target_is_directory=True)
        monkeypatch.setattr(loader, "__file__", str(alias / source.name))
        monkeypatch.setattr(loader, "_tried", False)
        monkeypatch.setattr(loader, "_mod", None)
        builds.append(loader.module())
    assert builds[0] == builds[1]
    kernel, = builds[0]["sources"]
    assert Path(kernel).parent == source.parent
    assert Path(kernel).is_file()
