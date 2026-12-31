"""Shared helpers: MPS-safe FP8 decoding via a lookup table.

PyTorch's MPS backend has no FP8 dtype support, so you cannot cast a
float8_e4m3fn / float8_e5m2 tensor to/from float on the GPU. But you *can*:
  - create FP8 tensors on CPU and move them to MPS,
  - bit-view an FP8 tensor as uint8 on MPS,
  - gather/index on MPS.

So we build a 256-entry table mapping every possible FP8 byte to its float
value (decoded on CPU, where the cast works), move that tiny table to MPS once,
then decode any FP8 tensor with a gather: lut[x.view(uint8)]. This is bit-exact
with a real FP8->float cast and runs entirely on the GPU.
"""

import os
import re
import subprocess
import sys

import torch

FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

# Native fast paths implied by the master switch, enabled automatically on MPS.
# Individual routes keep their build, input and hardware guards and fallbacks.
NATIVE_IMPLIES = (
    "ASFP8_FP8_EXT",      # patch #3 fp8-native _scaled_mm + patch #18 build flag
    "ASFP8_FP8_SGEMM",    # patch #18 staged W8A16 backend (preferred; auto-fallback)
    "ASFP8_INT8_EXT",     # patch #17 int8 W8A8 kernel + quant + channelwise epilogue
    "ASFP8_ATTN_ROUTER",  # patch #19 per-call attention routing
    "ASFP8_DIT_EXT",      # patch #21 Lumina/Z-Image fused DiT kernels
    "ASFP8_CONV3D",       # patch #26 Conv3d -> sliced conv2d on MPS (video VAEs)
)


# Apple Silicon generation policy. Routes fall into three classes:
#   * portable Metal (plain ALU/simdgroup kernels): any Apple Silicon GPU;
#   * Metal 4 TensorOps / MPP matmul2d: M5 or newer. M1-M4 compile the same
#     shaders but cooperative-tensor element ownership differs, so results are
#     wrong there; never infer support from successful compilation;
#   * tile/schedule tuning measured on an Ultra: Ultra parts of M5 or newer.
_CHIP_RE = re.compile(r"^Apple M(\d+)(?:\s+(\w+))?$")
MATRIX_UNIT_GENERATION = 5


def comfy_training():
    """ComfyUI can run parts of a training step with gradients disabled."""
    mm = sys.modules.get("comfy.model_management")
    return getattr(mm, "in_training", False)


def inference_only():
    return not torch.is_grad_enabled() and not comfy_training()


def cpu_brand():
    """machdep.cpu.brand_string, e.g. 'Apple M5 Ultra'; '' when unreadable."""
    try:
        return subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def apple_chip(brand=None):
    """('Apple M6 Pro') -> (6, 'Pro'); base chips give tier ''; unknown -> (None, None)."""
    match = _CHIP_RE.match((cpu_brand() if brand is None else brand).strip())
    if match is None:
        return None, None
    return int(match[1]), match[2] or ""


def has_matrix_units(brand=None):
    """M5-or-newer GPU: required by every TensorOps/MPP matmul2d kernel."""
    generation, _ = apple_chip(brand)
    return generation is not None and generation >= MATRIX_UNIT_GENERATION


def is_ultra(brand=None):
    """Ultra tier with matrix units: gate for Ultra-measured tuning only."""
    generation, tier = apple_chip(brand)
    return (generation is not None and generation >= MATRIX_UNIT_GENERATION
            and tier == "Ultra")


def apply_native_master_switch(environ=None):
    """Default to native acceleration on macOS/MPS; explicit values win.

    Per-feature vars stay authoritative: any explicitly set value (including
    "0") wins over the master switch, so e.g. `ASFP8_NATIVE=1 ASFP8_DIT_EXT=0`
    enables everything except the DiT kernels. Returns the list of vars the
    switch actually implied (for the startup log)."""
    if environ is None:
        environ = os.environ
    if "ASFP8_NATIVE" not in environ:
        if sys.platform != "darwin" or not torch.backends.mps.is_available():
            return []
        environ["ASFP8_NATIVE"] = "1"
    if environ.get("ASFP8_NATIVE") != "1":
        return []
    implied = []
    for var in NATIVE_IMPLIES:
        if var not in environ:
            environ[var] = "1"
            implied.append(var)
    return implied


def apply_default_attention_backend(environ=None):
    """Prefer native PyTorch 2.14 on M5+ independently of custom-kernel gates.

    The query-cache's Ultra/build/header guards validate our modified shader,
    not PyTorch's own backend. Reusing those guards here sent M5 Max back to
    the older attention router merely because the pack was installed.
    """
    if environ is None:
        environ = os.environ
    if (environ.get("ASFP8_NATIVE") != "1"
            or "ASFP8_ATTN_BACKEND" in environ or sys.platform != "darwin"
            or not torch.backends.mps.is_available()):
        return []
    # Keep other Torch generations and prereleases on their existing policy.
    # Native SDPA does not need the private-header/source hash used by qcache.
    if not re.fullmatch(r"2\.1[45]\.\d+", torch.__version__.split("+")[0]):
        return []
    # PyTorch 2.14 SDPA selects its MPP attention only on matrix-unit GPUs.
    if not has_matrix_units():
        return []
    environ["ASFP8_ATTN_BACKEND"] = "pytorch"
    implied = ["ASFP8_ATTN_BACKEND"]
    # Explicit modern and legacy SDPA choices retain priority.
    if "MTLFLASHATTN_SDPA" not in environ and "APPLESILICON_FP8_SDPA" not in environ:
        environ["MTLFLASHATTN_SDPA"] = "off"
        implied.append("MTLFLASHATTN_SDPA")
    return implied

def ensure_native_prereqs(environ=None):
    """Self-heal the JIT-kernel build prerequisites (opt-out ASFP8_AUTOFIX=0).

    Fresh Desktop-provisioned venvs ship without ninja and with torch's C++
    headers stripped, which silently disables every Metal extension. Two
    fixes, both idempotent and version-safe:

      * ninja missing  -> pip-install it into the running venv (tiny wheel).
      * torch headers  -> per-torch-version cache under
        ~/.cache/asfp8/torch_headers/<version>/: a HEALTHY venv seeds the
        cache once (snapshot of site-packages/torch/include), a stripped venv
        with a matching cache entry restores from it. A stripped venv with no
        cache stays broken (the loud banner in __init__ reports it).

    Returns a list of human-readable action strings for the startup log.
    """
    if environ is None:
        environ = os.environ
    if not any(environ.get(v) == "1"
               for v in ("ASFP8_INT8_EXT", "ASFP8_DIT_EXT",
                         "ASFP8_FP8_EXT", "ASFP8_FP8_SGEMM")):
        return []
    if environ.get("ASFP8_AUTOFIX", "1") != "1":
        return []
    import shutil
    import subprocess
    import sys as _sys
    actions = []

    try:
        import ninja  # noqa: F401
    except Exception:
        try:
            subprocess.run(
                [_sys.executable, "-m", "pip", "install", "--quiet", "ninja"],
                check=True, timeout=180, capture_output=True)
            import importlib
            importlib.invalidate_caches()
            import ninja  # noqa: F401
            actions.append("installed ninja into this venv (was missing)")
        except Exception as e:
            actions.append(f"could NOT auto-install ninja ({e!r}); "
                           f"run: {_sys.executable} -m pip install ninja")

    try:
        inc = os.path.join(os.path.dirname(torch.__file__), "include")
        sentinel = os.path.join(inc, "torch", "extension.h")
        cache = os.path.join(os.path.expanduser("~"), ".cache", "asfp8",
                             "torch_headers", torch.__version__)
        cache_ok = os.path.exists(os.path.join(cache, "torch", "extension.h"))
        if os.path.exists(sentinel) and not cache_ok:
            # Healthy venv: seed the cache (copy to tmp, rename = atomic-ish).
            tmp = cache + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            shutil.copytree(inc, tmp)
            shutil.rmtree(cache, ignore_errors=True)
            os.rename(tmp, cache)
            actions.append(f"cached torch {torch.__version__} C++ headers "
                           f"for future venvs ({cache})")
        elif not os.path.exists(sentinel) and cache_ok:
            # Stripped venv + matching cache: restore.
            shutil.rmtree(inc, ignore_errors=True)
            shutil.copytree(cache, inc)
            actions.append(f"restored stripped torch {torch.__version__} C++ "
                           f"headers from cache (Desktop venvs ship without "
                           f"them; Metal kernels need torch/extension.h)")
    except Exception as e:
        actions.append(f"header cache/restore failed ({e!r})")
    return actions


_lut_cache = {}


def fp8_to_float_lut(dtype, device, out_dtype=torch.float32):
    """Return a cached 256-entry LUT (`out_dtype`) for FP8 `dtype`, on `device`."""
    key = (dtype, out_dtype, device.type, getattr(device, "index", None))
    lut = _lut_cache.get(key)
    if lut is None:
        # Decode every FP8 byte on CPU (where the cast works), then move to device.
        lut = torch.arange(256, dtype=torch.uint8).view(dtype).to(out_dtype).to(device)
        _lut_cache[key] = lut
    return lut


_native_cast_cache = {}
# FP16 is excluded: PyTorch 2.15 canonicalizes NaN payloads there (0x7E00),
# while the LUT keeps the CPU cast's sign/payload bits.
_NATIVE_CAST_TARGETS = (torch.bfloat16, torch.float32)


def native_fp8_cast_ok(dtype, device, out_dtype):
    """True if this build casts FP8 `dtype` to `out_dtype` on an MPS `device`
    natively and bit-identically to the CPU cast for all 256 codes.

    PyTorch 2.15 added MPS kernels for float8_e4m3fn (not e5m2). The one-time
    check compares every code, NaNs included, so older builds and any future
    numerical change keep the LUT. Opt out with ASFP8_FP8_NATIVE_CAST=0.
    """
    if (device.type != "mps" or out_dtype not in _NATIVE_CAST_TARGETS
            or os.environ.get("ASFP8_FP8_NATIVE_CAST", "1") != "1"):
        return False
    key = (dtype, out_dtype, device.index)
    ok = _native_cast_cache.get(key)
    if ok is None:
        try:
            codes = torch.arange(256, dtype=torch.uint8).view(dtype)
            bits = torch.int16 if out_dtype.itemsize == 2 else torch.int32
            expected = codes.to(out_dtype).view(bits)
            # aten ops directly: torch.Tensor.to may be wrapped by tensor_to_fp8.
            on_device = torch.ops.aten._to_copy.default(codes, device=device)
            got = torch.ops.aten._to_copy.default(on_device, dtype=out_dtype)
            got = torch.ops.aten._to_copy.default(got, device="cpu").view(bits)
            ok = bool(torch.equal(got, expected))
        except Exception:
            ok = False
        _native_cast_cache[key] = ok
    return ok


def decode_fp8(t, out_dtype=torch.float32):
    """Decode an FP8 tensor to `out_dtype` on its own device (MPS-safe).

    bf16 and float32 both represent every FP8 value exactly, so either target is
    bit-exact with a real FP8->float cast.

    Where the build has a verified native cast (PyTorch 2.15 e4m3fn), that runs
    on-device for any layout. The result is contiguous, as with the LUT path.

    A *contiguous* FP8 tensor can be bit-viewed as uint8 and gathered entirely on
    its own device (verified on MPS) — no host round-trip. Only the non-contiguous
    case needs CPU, because older MPS builds cannot run .contiguous() on FP8.
    """
    device = t.device
    if native_fp8_cast_ok(t.dtype, device, out_dtype):
        return torch.ops.aten._to_copy.default(
            t, dtype=out_dtype, memory_format=torch.contiguous_format)
    lut = fp8_to_float_lut(t.dtype, device, out_dtype)
    if t.is_contiguous():
        idx = t.view(torch.uint8).to(torch.long)
    else:
        # MPS can't .contiguous() an FP8 tensor; make it contiguous on CPU, then
        # bring the integer indices back to the target device for the gather.
        idx = t.cpu().contiguous().view(torch.uint8).to(torch.long).to(device)
    return lut[idx]


def decode_fp8_as(t, out_dtype):
    """Same values and layout as ``decode_fp8(t).to(out_dtype)``, in one pass
    when the native cast to `out_dtype` is verified (FP8 values are exact in
    float32, so the intermediate never rounds)."""
    if native_fp8_cast_ok(t.dtype, t.device, out_dtype):
        return decode_fp8(t, out_dtype)
    return decode_fp8(t).to(out_dtype)


_RMS_DEFAULT_EPS = {}


def native_rms_norm_default_eps(device, dtype):
    """The eps F.rms_norm(..., eps=None) actually applies on this runtime.

    Model RMSNorm modules built without eps pass None. The documented default
    is the compute type's machine epsilon, but MPS has behaved as eps=0. A
    kernel that replaces such a norm must use whichever value the installed
    PyTorch applies, so measure it once on inputs small enough for eps to
    matter. Returns None when neither candidate reproduces native bytes.
    """
    key = (str(device), dtype)
    if key not in _RMS_DEFAULT_EPS:
        g = torch.Generator().manual_seed(0)
        x = (torch.randn(256, 128, generator=g) * 1e-3).to(device, dtype)
        w = (1 + 0.1 * torch.randn(128, generator=g)).to(device, dtype)
        f = torch.nn.functional.rms_norm
        ref = f(x, (128,), w, eps=None)
        found = None
        for eps in (0.0, float(torch.finfo(torch.float32).eps)):
            if torch.equal(f(x, (128,), w, eps=eps), ref):
                found = eps
                break
        _RMS_DEFAULT_EPS[key] = found
    return _RMS_DEFAULT_EPS[key]
