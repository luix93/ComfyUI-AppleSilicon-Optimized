"""SDForcer on Metal. Preserve double-precision visibility decisions on the CPU.

Only the geometry calculations requiring FP64 leave MPS. In particular we
never copy the projection pack's multi-gigabyte image features to the CPU.
The optional native DDA matches the known ComfyUI ray walker. Upstream
changes or missing compiler tools fall back to the original CPU implementation.
"""

from contextvars import ContextVar
import ctypes
import functools
import hashlib
import inspect
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

TAG = "[AppleSilicon-Optimized/SDForcer]"
_DDA_SHA = "8f3232f044f28330d214d9e5603a5b99702665d15e5654257448e934248912c6"
_in_guide = ContextVar("asfp8_sdforcer_guide", default=False)


@functools.lru_cache(maxsize=1)
def _load_dda():
    if sys.platform != "darwin" or os.getenv("ASFP8_SDFORCER_DDA", "1") != "1":
        return None
    src = Path(__file__).with_name("sdforcer_dda.cpp")
    try:
        # Keep binaries private and in memory for this process only.
        with tempfile.TemporaryDirectory(prefix="asfp8-ray-") as temp:
            path = Path(temp) / "dda.dylib"
            subprocess.run(
                [
                    "/usr/bin/clang++",
                    "-std=c++17",
                    "-O3",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                    "-dynamiclib",
                    str(src),
                    "-o",
                    str(path),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=True,
            )
            fn = ctypes.CDLL(str(path)).first_hit
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        fn.argtypes = [ptr, size, ptr, ptr, ptr, size, ctypes.c_int]
        fn.restype = ctypes.c_int
        logging.info("%s using parallel FP64 first-hit rays.", TAG)
        return fn
    except (OSError, subprocess.SubprocessError, AttributeError) as err:
        logging.warning("%s using reference CPU rays (%s).", TAG, err)
        return None


def _native_hits(bits, origin, directions, res):
    if (
        type(res) is not int
        or not 1 <= res <= 16384
        or any(
            t.device.type != "cpu" or t.layout != torch.strided for t in (bits, origin, directions)
        )
        or bits.dtype != torch.uint8
        or bits.ndim != 1
        or bits.numel() < (res**3 + 7) // 8
        or origin.dtype != torch.float64
        or origin.shape not in ((3,), (1, 3))
        or directions.dtype != torch.float64
        or directions.ndim != 2
        or directions.shape[1] != 3
        or directions.shape[0] > 1 << 28
    ):
        return None
    fn = _load_dda()
    if fn is None:
        return None
    bits, origin, directions = (t.resolve_neg().contiguous() for t in (bits, origin, directions))
    out = torch.empty(directions.shape, dtype=torch.int64, device="cpu")
    status = fn(
        bits.data_ptr(),
        bits.numel(),
        origin.data_ptr(),
        directions.data_ptr(),
        out.data_ptr(),
        len(directions),
        res,
    )
    return out if status == 0 else None


def _cpu(v):
    return v.cpu() if isinstance(v, torch.Tensor) else v


def _patch_geometry(model, guide):
    if getattr(model.compute_stage_visibility, "_asfp8_sd", False):
        return
    original = model.compute_stage_visibility
    surface, visible = guide.surface_voxels, guide.visible_voxels
    first = getattr(guide, "_first_hit_cells", None)
    try:
        supported = (
            first is not None
            and hashlib.sha256(inspect.getsource(first).strip().encode()).hexdigest() == _DDA_SHA
        )
    except (TypeError, OSError):
        supported = False

    @functools.wraps(original)
    def stage(proj_pack, coords, *args, **kwargs):
        if coords.device.type != "mps":
            return original(proj_pack, coords, *args, **kwargs)
        meta = dict(proj_pack)
        for key in ("transform_matrix", "mesh_scale", "camera_angle_x"):
            meta[key] = _cpu(meta[key])
        return original(meta, coords.cpu(), *args, **kwargs).to(coords.device)

    @functools.wraps(surface)
    def surface_voxels(vertices, faces, res):
        if vertices.device.type != "mps":
            return surface(vertices, faces, res)
        return surface(vertices.cpu(), faces.cpu(), res).to(vertices.device)

    @functools.wraps(visible)
    def visible_voxels(
        coords, res, transform_matrix, camera_angle_x, mesh_scale, trusted, *args, **kwargs
    ):
        if coords.device.type != "mps":
            return visible(
                coords, res, transform_matrix, camera_angle_x, mesh_scale, trusted, *args, **kwargs
            )
        token = _in_guide.set(True)
        try:
            result = visible(
                coords.cpu(),
                res,
                _cpu(transform_matrix),
                _cpu(camera_angle_x),
                _cpu(mesh_scale),
                trusted.cpu(),
                *args,
                **kwargs,
            )
        finally:
            _in_guide.reset(token)
        return result.to(coords.device)

    if supported:

        @functools.wraps(first)
        def first_hit(bits, origin, directions, res):
            if _in_guide.get():
                result = _native_hits(bits, origin, directions, res)
                if result is not None:
                    return result
            return first(bits, origin, directions, res)

        guide._first_hit_cells = first_hit
    stage._asfp8_sd = True
    model.compute_stage_visibility = stage
    guide.surface_voxels = surface_voxels
    guide.visible_voxels = visible_voxels
    logging.info(
        "%s FP64 projection rank, surface voxels and visibility on CPU (native ray support: %s).",
        TAG,
        supported,
    )


def install():
    if os.environ.get("ASFP8_SDFORCER_MPS", "1") != "1" or not torch.backends.mps.is_available():
        return
    try:
        from comfy.ldm.trellis2 import model, texture_guide
    except ImportError:
        return
    if (
        hasattr(model, "compute_stage_visibility")
        and hasattr(texture_guide, "surface_voxels")
        and hasattr(texture_guide, "visible_voxels")
    ):
        _patch_geometry(model, texture_guide)
