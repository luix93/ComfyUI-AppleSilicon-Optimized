"""Tiny SDForcer precision checks. No checkpoints required."""

import sys
import types
import pytest
import torch

from _patches import sdforcer_mps as patch


def test_native_rejects_bad_shapes_before_loading(monkeypatch):
    def unexpected():
        raise AssertionError("should have declined this buffer")

    monkeypatch.setattr(patch, "_load_dda", unexpected)
    bits = torch.ones(8, dtype=torch.uint8)
    eye = torch.zeros(3, dtype=torch.float64)
    rays = torch.ones(3, 3, dtype=torch.float64)
    for args in [
        (bits[:7], eye, rays, 4),
        (bits, eye, rays, 0),
        (bits, eye, rays, 4.0),
        (bits, eye[:2], rays, 4),
        (bits, eye.float(), rays, 4),
        (bits, eye, rays.float(), 4),
        (bits, eye, rays[:, :2], 4),
        (bits.view(2, 4), eye, rays, 4),
    ]:
        assert patch._native_hits(*args) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple libdispatch")
def test_first_hits_include_ties_and_misses():
    if patch._load_dda() is None:
        pytest.skip("requires Apple compiler tools")
    bits = torch.zeros(8, dtype=torch.uint8)
    for x, y, z in [(2, 2, 2), (3, 3, 3), (0, 0, 1), (1, 0, 0)]:
        k = (x * 4 + y) * 4 + z
        bits[k >> 3] |= 1 << (k & 7)
    eye = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    rays = torch.tensor(
        [[0, 0, -1], [0, 0, 1], [0, 0, 0], [1, 1, -1], [0, 1e-15, -1]], dtype=eye.dtype
    )
    miss = [-1] * 3
    assert patch._native_hits(bits, eye, rays, 4).tolist() == [
        [2, 2, 2],
        miss,
        miss,
        [3, 3, 3],
        [2, 2, 2],
    ]
    # Crossing an exact corner must skip both side voxels.
    eye.fill_(-1.0)
    assert patch._native_hits(bits, eye, torch.ones_like(rays[:1]), 4).tolist() == [[2, 2, 2]]
    assert patch._native_hits(bits, eye, rays[:0], 4).shape == (0, 3)


def test_geometry_cpu_unmodified_and_install_idempotent():
    def stage(p, c, v):
        return p, c, v

    def surface(vertices, faces, res):
        return vertices, faces, res

    def visible(*args, **kwargs):
        return args, kwargs

    model = types.SimpleNamespace(compute_stage_visibility=stage)
    guide = types.SimpleNamespace(surface_voxels=surface, visible_voxels=visible)
    patch._patch_geometry(model, guide)
    once = model.compute_stage_visibility
    patch._patch_geometry(model, guide)
    assert model.compute_stage_visibility is once
    c = torch.zeros(1, 3)
    p = {}
    assert model.compute_stage_visibility(p, c, 4) == (p, c, 4)
    assert guide.surface_voxels(c, None, 4) == (c, None, 4)
    assert guide.visible_voxels(c, 4, None, 1, 1, None, shell=2) == (
        (c, 4, None, 1, 1, None),
        {"shell": 2},
    )
    assert not patch._in_guide.get()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal")
def test_mps_scope_unwinds_and_large_features_stay_resident():
    def stage(p, c, v):
        assert c.device.type == "cpu"
        assert p["stages"] is stages
        for key in ("transform_matrix", "mesh_scale", "camera_angle_x"):
            assert p[key].device.type == "cpu"
        return c

    def fail(*args):
        assert patch._in_guide.get()
        assert all(t.device.type == "cpu" for t in args if isinstance(t, torch.Tensor))
        raise RuntimeError("abort")

    guide = types.SimpleNamespace(surface_voxels=lambda v, f, r: v.long(), visible_voxels=fail)
    model = types.SimpleNamespace(compute_stage_visibility=stage)
    patch._patch_geometry(model, guide)
    c = torch.ones(3, 3, device="mps")
    stages = {"dino": c}
    p = dict(stages=stages, transform_matrix=c, mesh_scale=c, camera_angle_x=c)
    assert model.compute_stage_visibility(p, c, 4).is_mps
    assert guide.surface_voxels(c, c, 4).is_mps
    assert p["transform_matrix"] is c
    with pytest.raises(RuntimeError, match="abort"):
        guide.visible_voxels(c, 4, c, 1.0, 1.0, c)
    assert not patch._in_guide.get()
