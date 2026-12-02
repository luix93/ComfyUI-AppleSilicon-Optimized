"""Metal bake kernels must return exactly what ComfyUI's torch BVH / raster loops return.

The references are ComfyUI's own functions from comfy_extras/nodes_mesh_postprocess.py,
loaded by file (ComfyUI registers that module under its bare name at runtime).
"""
import importlib.util
import inspect
import math
import os
import sys

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
DEV = "mps"


@pytest.fixture(scope="module")
def stock():
    root = next((p for p in sys.path if os.path.isfile(os.path.join(p, "comfy_extras", "nodes_mesh_postprocess.py"))), None)
    if root is None:
        pytest.skip("ComfyUI with nodes_mesh_postprocess.py not on sys.path")
    path = os.path.join(root, "comfy_extras", "nodes_mesh_postprocess.py")
    try:
        spec = importlib.util.spec_from_file_location("asfp8_stock_mesh_postprocess", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # older cores or missing optional deps
        pytest.skip(f"cannot load nodes_mesh_postprocess ({exc!r})")
    if not hasattr(module, "_any_hit_rays_bvh"):
        pytest.skip("core without the torch BVH bake functions")
    return module


@pytest.fixture(scope="module")
def kernels():
    from _patches import mesh_bake_mps
    if mesh_bake_mps._lib() is None:
        pytest.skip("mesh bake Metal library unavailable")
    return mesh_bake_mps


@pytest.fixture(scope="module")
def scene(stock):
    """A bumpy sphere (about 20k triangles), its BVH, surface points and normals."""
    torch.manual_seed(0)
    r = 100
    u = torch.linspace(0, 2 * math.pi, r + 1, device=DEV)[:-1]
    v = torch.linspace(0.05, math.pi - 0.05, r, device=DEV)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    rad = 0.4 + 0.04 * torch.sin(7 * uu) * torch.sin(5 * vv) + 0.004 * torch.randn(r, r, device=DEV)
    pts = torch.stack([rad * torch.sin(vv) * torch.cos(uu), rad * torch.cos(vv), rad * torch.sin(vv) * torch.sin(uu)], -1).reshape(-1, 3)
    i, j = torch.meshgrid(torch.arange(r, device=DEV), torch.arange(r - 1, device=DEV), indexing="ij")
    a, b = i * r + j, ((i + 1) % r) * r + j
    faces = torch.cat([torch.stack([a, b, a + 1], -1).reshape(-1, 3), torch.stack([b, b + 1, a + 1], -1).reshape(-1, 3)])
    tri = pts[faces].contiguous()
    bvh = stock._build_triangle_bvh(tri)
    n = 200_000
    f = torch.randint(0, tri.shape[0], (n,), device=DEV)
    w = torch.rand(n, 3, device=DEV)
    w = w / w.sum(-1, keepdim=True)
    surface = (tri[f] * w[..., None]).sum(1)
    normal = torch.nn.functional.normalize(torch.cross(tri[f][:, 1] - tri[f][:, 0], tri[f][:, 2] - tri[f][:, 0], dim=-1), dim=-1)
    diag = float((pts.amax(0) - pts.amin(0)).norm())
    return tri, bvh, surface, normal, diag


def test_any_hit_matches_stock(stock, kernels, scene):
    tri, bvh, surface, normal, diag = scene
    dirs = torch.nn.functional.normalize(torch.randn_like(surface) + 0.8 * normal, dim=-1)
    origin = surface + normal * 0.01 * diag
    far_bounds = [0.71 * diag]
    if "torch.is_tensor(tmax)" in inspect.getsource(stock._any_hit_rays_bvh):
        far_bounds.append(torch.rand(surface.shape[0], device=DEV) * diag)   # per-ray bound: cores before v0.45
    for tmax in far_bounds:
        expected = stock._any_hit_rays_bvh(origin, dirs, tri, bvh, tmin=0.01 * diag, tmax=tmax)
        assert 0 < int(expected.sum()) < expected.numel()
        assert torch.equal(kernels.any_hit(origin, dirs, tri, bvh, tmin=0.01 * diag, tmax=tmax), expected)


@pytest.mark.parametrize("cull", [False, True])
def test_closest_hit_matches_stock(stock, kernels, scene, cull):
    tri, bvh, surface, normal, diag = scene
    cage = 0.05 * diag
    for origin, dirs, tmin, tmax in ((surface + normal * cage, -normal, 0.0, 2.0 * cage),
                                     (surface + normal * 0.01 * diag, torch.nn.functional.normalize(torch.randn_like(surface), dim=-1), 1e-5, 1e30)):
        et, ef, eh = stock._closest_hit_rays_bvh(origin, dirs, tri, bvh, tmin=tmin, tmax=tmax, cull_backface=cull)
        t, f, h = kernels.closest_hit(origin, dirs, tri, bvh, tmin=tmin, tmax=tmax, cull_backface=cull)
        assert int(eh.sum()) > 0
        assert torch.equal(t, et) and torch.equal(f, ef) and torch.equal(h, eh) and f.dtype == ef.dtype


def test_closest_point_matches_stock(stock, kernels, scene):
    tri, bvh, surface, normal, diag = scene
    query = surface + normal * (torch.rand(surface.shape[0], 1, device=DEV) - 0.5) * 0.04 * diag
    ep, ef = stock._closest_points_on_mesh_bvh(query, tri, bvh, return_face=True)
    p, f = kernels.closest_point(query, tri, bvh, return_face=True)
    assert torch.equal(p, ep) and torch.equal(f, ef)
    assert torch.equal(kernels.closest_point(query, tri, bvh), stock._closest_points_on_mesh_bvh(query, tri, bvh))


def test_rasterizer_matches_stock(stock, kernels):
    rng = np.random.default_rng(0)
    grid, charts, size = 12, 49, 512
    uvs, faces = [], []
    for c in range(charts):
        g = np.stack(np.meshgrid(np.linspace(0, 0.9 / 7, grid), np.linspace(0, 0.9 / 7, grid), indexing="ij"), -1).reshape(-1, 2)
        uvs.append(g + rng.normal(0, 0.002, g.shape) + [(c % 7) / 7, (c // 7) / 7])
        i, j = np.meshgrid(np.arange(grid - 1), np.arange(grid - 1), indexing="ij")
        a = (i * grid + j).reshape(-1) + c * grid * grid
        faces += [np.stack([a, a + grid, a + 1], -1), np.stack([a + grid, a + grid + 1, a + 1], -1)]
    uv = np.concatenate(uvs).astype(np.float32)
    f = np.concatenate(faces)
    f = np.concatenate([f, f[:50][:, [0, 0, 1]], f[100:200]])        # degenerate and overlapping triangles
    ef, eb, ec = stock._rasterize_uv_barycentric(f, uv, size)
    kf, kb, kc = kernels.rasterize(f, uv, size)
    assert int(ec.sum()) > 0 and kf.dtype == ef.dtype
    assert torch.equal(kf, ef) and torch.equal(kb, eb) and torch.equal(kc, ec)


@pytest.mark.parametrize("resolution", [128, 1536])      # int32 and int64 voxel keys
def test_nearest_voxel_matches_stock(stock, kernels, resolution):
    rng = np.random.default_rng(1)
    d = rng.normal(size=(60_000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    shell = np.unique(np.clip(((d * 0.35 + 0.5) * resolution).astype(np.int64), 0, resolution - 1), axis=0)
    colors = rng.random((len(shell), 6)).astype(np.float32)
    q = rng.normal(size=(40_000, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q = (q * (0.35 + rng.normal(0, 0.01, (len(q), 1)))).astype(np.float32)   # radius-1, radius-4 and straggler cases
    ev, ef = stock._nearest_voxel_sample_gpu(q, shell, colors, resolution)
    kv, kf = kernels.nearest_voxel(q, shell, colors, resolution)
    assert ef.any() and np.array_equal(kf, ef) and np.array_equal(kv, ev)


def test_nearest_voxel_brute_force_stragglers_match_stock(stock, kernels):
    """A few queries farther than 4 cells from any voxel take stock's exact brute force."""
    rng = np.random.default_rng(2)
    resolution = 256
    d = rng.normal(size=(120_000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    shell = np.unique(np.clip(((d * 0.35 + 0.5) * resolution).astype(np.int64), 0, resolution - 1), axis=0)
    colors = rng.random((len(shell), 6)).astype(np.float32)
    q = rng.normal(size=(30_000, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q = (q * 0.35).astype(np.float32)
    q[:800] *= 1.0 + 12.0 / (0.35 * resolution) + rng.random((800, 1)).astype(np.float32) * 0.05
    ev, ef = stock._nearest_voxel_sample_gpu(q, shell, colors, resolution)
    kv, kf = kernels.nearest_voxel(q, shell, colors, resolution)
    assert ef.all() and np.array_equal(kf, ef) and np.array_equal(kv, ev)


def test_unsupported_inputs_decline(kernels):
    tri = torch.zeros(4, 3, 3)                                   # CPU tensors: stock path
    bvh = {"LEAF": 4, "nmin": torch.zeros(8, 3), "nmax": torch.zeros(8, 3),
           "left": torch.zeros(3, dtype=torch.int32), "right": torch.zeros(3, dtype=torch.int32),
           "order": torch.zeros(4, dtype=torch.int32)}
    rays = torch.zeros(5, 3)
    assert kernels.any_hit(rays, rays, tri, bvh) is None
    assert kernels.closest_hit(rays, rays, tri, bvh) is None
    assert kernels.closest_point(rays, tri, bvh) is None
