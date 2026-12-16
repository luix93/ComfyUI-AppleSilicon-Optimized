"""Metal ray casting for ComfyUI's mesh bake nodes on MPS (nightly fca60fe7+).

The AO, normal and texture bakes cast rays and find closest surface points
through wavefront BVH traversals written as PyTorch loops: one node per ray per
pass, with a GPU sync and a dozen indexed ops every pass. `any_hit`,
`closest_hit` and `closest_point` run the same traversals as one Metal thread
per ray: same LIFO stack, clamp and child order, same slab, Moller-Trumbore and
Ericson point-triangle arithmetic (products and sums rounded like the MPS ops:
no FMA, 3-element sums left to right), so every ray's result is identical.

Kill switch: ASFP8_MESH_BAKE=0.
"""
import functools
import os
import sys
from pathlib import Path

import torch

TAG = "[AppleSilicon-Optimized/mesh_bake]"
_installed = False
_library = None
_dead = False
_calls = 0


def _lib():
    global _library, _dead
    if _library is None and not _dead:
        try:
            _library = torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())
        except Exception as exc:
            _dead = True
            print(f"{TAG} keeping the torch traversal ({exc!r}).")
    return _library


def _f32(t):
    return type(t) is torch.Tensor and t.device.type == "mps" and t.dtype == torch.float32


def any_hit(orig, dirs, tri, bvh, tmin=0.0, tmax=1e30, max_stack=64):
    """`_any_hit_rays_bvh` as one Metal pass, or None when the inputs are not the stock ones."""
    global _calls
    per_ray = torch.is_tensor(tmax)
    if (not (_f32(orig) and _f32(dirs) and _f32(tri) and _f32(bvh.get("nmin")) and _f32(bvh.get("nmax")))
            or orig.ndim != 2 or orig.shape[1] != 3 or dirs.shape != orig.shape or tri.ndim != 3
            or tri.shape[1:] != (3, 3) or not 0 < orig.shape[0] < 2 ** 31 or not 1 <= max_stack <= 64
            or any(type(bvh.get(k)) is not torch.Tensor or bvh[k].dtype != torch.int32 for k in ("left", "right", "order"))
            or int(bvh["LEAF"]) != tri.shape[0] or tri.shape[0] < 2
            or (per_ray and not (_f32(tmax) and tmax.shape == (orig.shape[0],)))
            or torch.is_tensor(tmin) or _lib() is None):
        return None
    n = orig.shape[0]
    hit = torch.empty(n, dtype=torch.bool, device=orig.device)
    ray_tmax = tmax.contiguous() if per_ray else torch.zeros(1, device=orig.device)
    _library.any_hit(orig.contiguous(), dirs.contiguous(), tri.contiguous(), bvh["nmin"].contiguous(),
                     bvh["nmax"].contiguous(), bvh["left"].contiguous(), bvh["right"].contiguous(),
                     bvh["order"].contiguous(), ray_tmax, hit, n, int(bvh["LEAF"]), float(tmin),
                     0.0 if per_ray else float(tmax), int(per_ray), int(max_stack),
                     threads=(n,), group_size=(256,))
    _calls += 1
    return hit


def _bvh_ok(tri, bvh):
    return (_f32(tri) and tri.ndim == 3 and tri.shape[1:] == (3, 3) and tri.shape[0] >= 2
            and _f32(bvh.get("nmin")) and _f32(bvh.get("nmax")) and int(bvh["LEAF"]) == tri.shape[0]
            and all(type(bvh.get(k)) is torch.Tensor and bvh[k].dtype == torch.int32 for k in ("left", "right", "order")))


def _bvh_args(tri, bvh):
    return (tri.contiguous(), bvh["nmin"].contiguous(), bvh["nmax"].contiguous(), bvh["left"].contiguous(),
            bvh["right"].contiguous(), bvh["order"].contiguous())


def closest_hit(orig, dirs, tri, bvh, tmin=0.0, tmax=1e30, max_stack=64, cull_backface=False):
    """`_closest_hit_rays_bvh` as one Metal pass: (t, face long, hit), or None."""
    global _calls
    if (not (_f32(orig) and _f32(dirs) and _bvh_ok(tri, bvh)) or orig.ndim != 2 or orig.shape[1] != 3
            or dirs.shape != orig.shape or not 0 < orig.shape[0] < 2 ** 31 or not 1 <= max_stack <= 64
            or torch.is_tensor(tmin) or torch.is_tensor(tmax) or _lib() is None):
        return None
    n = orig.shape[0]
    t = torch.empty(n, dtype=torch.float32, device=orig.device)
    face = torch.empty(n, dtype=torch.int32, device=orig.device)
    _library.closest_hit(orig.contiguous(), dirs.contiguous(), *_bvh_args(tri, bvh), t, face, n, int(bvh["LEAF"]),
                         float(tmin), float(tmax), int(bool(cull_backface)), int(max_stack),
                         threads=(n,), group_size=(256,))
    _calls += 1
    face = face.long()
    return t, face, face >= 0


def closest_point(query, tri, bvh, max_stack=64, return_face=False):
    """`_closest_points_on_mesh_bvh` as one Metal pass, or None."""
    global _calls
    if (not (_f32(query) and _bvh_ok(tri, bvh)) or query.ndim != 2 or query.shape[1] != 3
            or not 0 < query.shape[0] < 2 ** 31 or not 1 <= max_stack <= 64 or _lib() is None):
        return None
    n = query.shape[0]
    points = torch.empty((n, 3), dtype=torch.float32, device=query.device)
    face = torch.empty(n, dtype=torch.int32, device=query.device)
    _library.closest_point(query.contiguous(), *_bvh_args(tri, bvh), points, face, n, int(bvh["LEAF"]),
                           int(max_stack), threads=(n,), group_size=(256,))
    _calls += 1
    return (points, face.long()) if return_face else points


def rasterize(faces_np, uvs_np, texture_size):
    """`_rasterize_uv_barycentric` as two Metal passes: (face_idx long, bary, coverage), or None."""
    global _calls
    import numpy as np
    import comfy.model_management
    dev = comfy.model_management.get_torch_device()
    size = int(texture_size)
    if dev.type != "mps" or faces_np.shape[0] == 0 or not 0 < size <= 16384 or _lib() is None:
        return None
    # Per-triangle setup: the stock torch ops, so the kernel reads the same values.
    uvs = torch.from_numpy(np.ascontiguousarray(uvs_np, dtype=np.float32)).to(dev)
    faces = torch.from_numpy(np.ascontiguousarray(faces_np).astype(np.int64)).to(dev)
    tri_uv = (uvs * float(size))[faces]
    x0, y0 = tri_uv[:, 0, 0], tri_uv[:, 0, 1]
    x1, y1 = tri_uv[:, 1, 0], tri_uv[:, 1, 1]
    x2, y2 = tri_uv[:, 2, 0], tri_uv[:, 2, 1]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    nondegen = denom.abs() > 1e-20
    xmin = torch.minimum(torch.minimum(x0, x1), x2).floor().clamp_(0, size - 1)
    xmax = torch.maximum(torch.maximum(x0, x1), x2).ceil().clamp_(0, size - 1)
    ymin = torch.minimum(torch.minimum(y0, y1), y2).floor().clamp_(0, size - 1)
    ymax = torch.maximum(torch.maximum(y0, y1), y2).ceil().clamp_(0, size - 1)
    bbox = torch.stack((xmin, xmax, ymin, ymax), dim=1).to(torch.int32).contiguous()
    count, pixels = faces.shape[0], size * size
    winner = torch.full((pixels,), -1, dtype=torch.int32, device=dev)          # 0xFFFFFFFF
    tri_flat, denom, nondegen = tri_uv.reshape(count, 6).contiguous(), denom.contiguous(), nondegen.contiguous()
    _library.raster_winner(tri_flat, denom, bbox, nondegen, winner, count, size, size,
                           threads=(count,), group_size=(64,))
    face_idx = torch.empty(pixels, dtype=torch.int32, device=dev)
    bary = torch.empty((pixels, 3), dtype=torch.float32, device=dev)
    cov = torch.empty(pixels, dtype=torch.bool, device=dev)
    _library.raster_resolve(tri_flat, denom, winner, face_idx, bary, cov, size, pixels,
                            threads=(pixels,), group_size=(256,))
    _calls += 1
    return face_idx.long().view(size, size), bary.view(size, size, 3), cov.view(size, size)


def nearest_voxel(positions, voxel_coords_np, color_np, resolution, _brute_max=8192):
    """`_nearest_voxel_sample_gpu` with the two grid scans as Metal passes: (vals, found) numpy, or None."""
    global _calls
    import numpy as np
    import comfy.model_management
    dev = comfy.model_management.get_torch_device()
    r = int(resolution)
    if dev.type != "mps" or len(positions) == 0 or len(voxel_coords_np) == 0 or not 0 < r <= 2 ** 20 or _lib() is None:
        return None
    index_dtype = torch.int32 if r ** 3 <= torch.iinfo(torch.int32).max else torch.int64
    pts = torch.from_numpy(np.ascontiguousarray(positions)).to(dev).float()
    vc = torch.from_numpy(np.ascontiguousarray(voxel_coords_np)).to(device=dev, dtype=index_dtype)
    col = torch.from_numpy(np.ascontiguousarray(color_np)).to(dev).float()
    m, k = vc.shape[0], pts.shape[0]
    if m >= 2 ** 31 or k >= 2 ** 31:
        return None
    key = (vc[:, 0] * r + vc[:, 1]) * r + vc[:, 2]
    skey, order = key.sort()
    skey64, order32 = skey.long().contiguous(), order.to(torch.int32).contiguous()

    def search(points, radius):
        n = points.shape[0]
        index = torch.empty(n, dtype=torch.int32, device=dev)
        found = torch.empty(n, dtype=torch.bool, device=dev)
        _library.nearest_voxel(points.contiguous(), skey64, order32, index, found, n, m, r, int(radius),
                               threads=(n,), group_size=(256,))
        return index.long(), found

    debug = os.environ.get("ASFP8_MESH_BAKE_DEBUG") == "1"
    if debug:
        import time
        torch.mps.synchronize(); t0 = time.perf_counter()
    best_i, found = search(pts, 1)
    miss = torch.nonzero(~found, as_tuple=True)[0]
    if debug:
        torch.mps.synchronize(); t1 = time.perf_counter()
        print(f"{TAG} nearest_voxel: K={k} M={m} R={r} radius1 {t1 - t0:.2f}s misses {miss.numel()}", flush=True)
    if miss.numel() > 0:
        bi2, fnd2 = search(pts[miss], 4)
        best_i[miss] = bi2
        found[miss] = fnd2
    miss2 = torch.nonzero(~found, as_tuple=True)[0]
    if debug:
        torch.mps.synchronize(); t2 = time.perf_counter()
        print(f"{TAG} nearest_voxel: radius4 {t2 - t1:.2f}s stragglers {miss2.numel()}", flush=True)
    if 0 < miss2.numel() <= _brute_max:
        # stock's brute force over every voxel centre, as two Metal passes
        ps = pts[miss2].contiguous()
        vox_pos = ((vc.float() + 0.5) / r - 0.5).contiguous()
        n, block = ps.shape[0], 4096
        nblock = (m + block - 1) // block
        block_d = torch.empty(n * nblock, dtype=torch.float32, device=dev)
        block_j = torch.empty(n * nblock, dtype=torch.int32, device=dev)
        _library.brute_block_min(ps, vox_pos, block_d, block_j, n, m, block, nblock,
                                 threads=(nblock, n), group_size=(16, 16))
        best32 = torch.empty(n, dtype=torch.int32, device=dev)
        _library.brute_reduce(block_d, block_j, best32, n, nblock, threads=(n,), group_size=(64,))
        best_j = best32.long()
        best_i[miss2] = best_j
        found[miss2] = True
    _calls += 1
    out = col[best_i].cpu().numpy(), found.cpu().numpy()
    if debug:
        print(f"{TAG} nearest_voxel: tail {time.perf_counter() - t2:.2f}s", flush=True)
    return out


def install():
    global _installed
    if _installed or os.environ.get("ASFP8_MESH_BAKE", "1") != "1" or not torch.backends.mps.is_available():
        return
    patched = 0
    fast = {"_any_hit_rays_bvh": any_hit, "_closest_hit_rays_bvh": closest_hit,
            "_closest_points_on_mesh_bvh": closest_point, "_rasterize_uv_barycentric": rasterize,
            "_nearest_voxel_sample_gpu": nearest_voxel}

    def wrap(original, kernel):
        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            global _dead
            out = None
            if not _dead:
                try:
                    out = kernel(*args, **kwargs)
                except Exception as exc:
                    _dead = True
                    print(f"{TAG} Metal traversal failed, keeping the torch loops ({exc!r}).")
            return out if out is not None else original(*args, **kwargs)
        wrapper._asfp8 = True
        return wrapper

    # ComfyUI registers its built-in node files under their bare module name. Direct3D-V3's nodes import the closest-point
    # search by name (from a second copy of the module), so their own reference is replaced as well: it is the SDF of
    # every stage's voxelization.
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None) or ""
        if not path.endswith(("nodes_mesh_postprocess.py", "nodes_direct3d_v3.py")):
            continue
        for name, kernel in fast.items():
            original = getattr(module, name, None)
            if original is not None and not getattr(original, "_asfp8", False):
                setattr(module, name, wrap(original, kernel))
                patched += 1
    if patched:
        _installed = True
        print(f"{TAG} bake ray casting (any-hit, closest-hit, closest-point) runs as Metal passes; same results.")
