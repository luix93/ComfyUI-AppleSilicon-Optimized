"""Fix: text encoders always load on CPU on Apple Silicon, even when MPS is free.

ComfyUI picks the text-encoder device in `comfy.model_management.text_encoder_device()`:

    def text_encoder_device():
        if args.gpu_only:
            return get_torch_device()                      # -> mps
        elif vram_state in (HIGH_VRAM, NORMAL_VRAM) or ...:
            ...
        else:
            return torch.device("cpu")                     # <- everything else

On Apple Silicon `vram_state` is *hardcoded* to `VRAMState.SHARED` (unified memory;
see model_management.py "if cpu_state == CPUState.MPS: vram_state = SHARED", which
even overrides --highvram). SHARED is neither HIGH_VRAM nor NORMAL_VRAM, so the
function falls through to `return cpu`. Result: every text encoder runs on CPU
unless you launch with --gpu-only (which also forces offload/VAE/intermediate onto
the GPU and raises peak memory).

For a normal CLIP/T5 encoder that's one forward pass — tolerable. But newer
encoders are autoregressive LLMs (e.g. Krea2, comfy/text_encoders/krea2.py) that
*generate* hundreds of tokens one step at a time. On CPU that's ~1.7s/token —
minutes of wall-clock before sampling even starts.

Fix: on MPS only, wrap text_encoder_device() so that when the stock heuristic
returns CPU we redirect to the Metal device instead — the same load device
--gpu-only would pick, but *scoped to the text encoder*. Offload device is left
alone, so ComfyUI's memory management is otherwise unchanged. text_encoder_dtype
is already fp16 on MPS and these encoders run natively there (the model in the
report loaded as float16, not FP8), so this is purely a placement fix.

Strictly scoped to MPS: on CUDA/CPU boxes get_torch_device() is never an mps
device, so the override never fires and a CUDA box's deliberate CPU offload (real,
separate VRAM) is untouched. An explicit --cpu run keeps get_torch_device() == cpu,
so that is respected too; --gpu-only already returns the GPU, so we no-op there.

Size gate: ComfyUI keeps a CPU text encoder as memory-mapped file pages, which
macOS can drop under pressure without swapping. On the GPU the same weights are
ordinary process memory. MiniMax-H3-Image's encoder is 26 GiB next to a 21 GiB
model: on a 48 GB Mac the redirect alone pushed the workflow into swap (49.6 GiB
at 4 MP, against 35.0 GiB unpatched). An encoder larger than
max(16 GiB, 30% of RAM) therefore keeps ComfyUI's own CPU placement.
ASFP8_TE_MPS_MAX_GB sets the limit in GiB; 0 removes it.
"""

import inspect
import os
import sys

import torch

TAG = "[AppleSilicon-Optimized/te_device]"

_mm = None
_orig = None
_installed = False


def _text_encoder_device():
    dev = _orig()
    # Already on a device (e.g. --gpu-only) — nothing to do.
    if dev.type != "cpu":
        return dev
    # Only redirect on Apple Silicon. On CUDA boxes get_torch_device() is "cuda"
    # and the stock CPU choice is a deliberate VRAM-saving offload — leave it. On
    # an explicit --cpu run get_torch_device() is "cpu", so that is respected too.
    td = _mm.get_torch_device()
    if td.type == "mps":
        return td
    return dev


def max_gpu_bytes(total_ram=None):
    """Largest text encoder the redirect moves to the GPU, in bytes; None = no limit."""
    raw = os.environ.get("ASFP8_TE_MPS_MAX_GB")
    if raw is not None:
        try:
            value = float(raw)
        except ValueError:
            value = None
        if value is not None:
            return None if value <= 0 else int(value * 2**30)
    if total_ram is None:
        import psutil
        total_ram = psutil.virtual_memory().total
    return max(16 * 2**30, int(total_ram * 0.30))


def weights_bytes(state_dict, parameters=0, dtype_bytes=2):
    """Stored size of a text encoder: its tensors' bytes, else parameters x dtype."""
    dicts = [state_dict] if isinstance(state_dict, dict) else list(state_dict or ())
    total = 0
    for sd in dicts:
        if not isinstance(sd, dict):
            continue
        for value in sd.values():
            if isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
    return total or int(parameters) * dtype_bytes


def _keeps_stock_device(bound):
    """True when this encoder is too large for the redirect and nobody chose a device."""
    options = bound.get("model_options") or {}
    if bound.get("no_init") or "load_device" in options:
        return False
    if _orig().type != "cpu" or _mm.get_torch_device().type != "mps":
        return False        # not a placement this module changes
    limit = max_gpu_bytes()
    if limit is None:
        return False
    size = weights_bytes(bound.get("state_dict"), bound.get("parameters") or 0)
    if size <= limit:
        return False
    print(f"{TAG} text encoder is {size / 2**30:.1f} GiB, above the {limit / 2**30:.1f} GiB "
          f"limit for this Mac: kept on the CPU as ComfyUI places it (memory-mapped, no "
          f"swap pressure). ASFP8_TE_MPS_MAX_GB changes the limit; 0 removes it.")
    return True


def _install_size_gate():
    import comfy.sd as sd
    original = sd.CLIP.__init__
    if getattr(original, "_asfp8_size_gate", False):
        return
    signature = inspect.signature(original)

    def init(self, *args, **kwargs):
        try:
            bound = signature.bind(self, *args, **kwargs)
            if _keeps_stock_device(bound.arguments):
                options = dict(bound.arguments.get("model_options") or {})
                options["load_device"] = torch.device("cpu")
                bound.arguments["model_options"] = options
                args, kwargs = bound.args[1:], bound.kwargs
        except Exception as exc:  # never block a text encoder load
            print(f"{TAG} size gate skipped ({exc!r}).")
        return original(self, *args, **kwargs)

    init._asfp8_size_gate = True
    sd.CLIP.__init__ = init


def install():
    global _mm, _orig, _installed
    if _installed:
        return

    if sys.platform != "darwin":
        return
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return

    try:
        import comfy.model_management as mm
    except ImportError:
        return

    if not hasattr(mm, "text_encoder_device"):
        return

    _mm = mm
    _orig = mm.text_encoder_device
    mm.text_encoder_device = _text_encoder_device
    try:
        _install_size_gate()
    except Exception as exc:
        print(f"{TAG} size gate not installed ({exc!r}).")
    _installed = True
    print(f"{TAG} text_encoder_device redirected CPU->MPS on Apple Silicon (LLM/CLIP encoders run on GPU).")
