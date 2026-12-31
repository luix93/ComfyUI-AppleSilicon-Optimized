"""MiniMax pi-H3 1.5 for Apple Silicon. Load the H3 implementation on demand."""

from pathlib import Path
import sys

from ..minimax_h3_presets import AppleSiliconH3QuickAcceleration, OFF
from .scheduler import PiFlowScheduler

ADAPTERS = {str(n): f"pi_h3_1_5_{n}step_dwd_adapter_int8_convrot.safetensors" for n in (4, 2)}
SPARK = "Spark Metal · 12.5% experimental"
CATEGORY = "Apple Silicon/H3"


def _resolve_adapter(name):
    import folder_paths

    path = folder_paths.get_full_path("loras", name)
    if path:
        return path
    matches = [f for f in folder_paths.get_filename_list("loras") if Path(f).name == name]
    if len(matches) > 1:
        raise ValueError(f"Multiple copies of {name}. Place the intended file directly in models/loras.")
    if matches:
        return folder_paths.get_full_path_or_raise("loras", matches[0])
    raise FileNotFoundError(f"Install {name} from https://huggingface.co/Lakonik/pi-H3 in models/loras.")


def _load(model, name, strength=1.0):
    config = model.model.model_config.unet_config
    if config.get("image_model") != "minimax_h3" or config.get("pdd_steps", 1) > 1:
        raise ValueError("pi-H3 requires the standard MiniMax H3 video model. Use the FL2VA pruned base.")
    path = _resolve_adapter(name)
    from .adapter import apply_adapter
    return apply_adapter(model, path, strength)


def _shift(model):
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
    return MiniMaxH3SigmaShift.execute(model, shift_video=12.0, shift_audio=3.0)[0]


class AppleSiliconPiH3:
    CATEGORY = CATEGORY
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL", "SIGMAS")
    RETURN_NAMES = ("model", "sigmas")
    DESCRIPTION = (
        "MiniMax pi-H3 1.5. Select the step count to match the DWD adapter, video/audio shifts and "
        "pi-Flow schedule. Use BasicGuider, Euler and the sampler's output with pi-H3 DWD Decode. "
        "The audio uses the standard H3 audio VAE."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "steps": (list(ADAPTERS), {"default": "4", "tooltip": "4 for quality, 2 for speed."}),
            "spark": ("BOOLEAN", {"default": True, "label_on": "12.5% · experimental", "label_off": "Off",
                "tooltip": "Spark Metal on M5 can change motion and audio. At two steps both calls stay dense."}),
        }, "optional": {"log_activity": ("BOOLEAN", {"default": False})}}

    def apply(self, model, steps, spark, log_activity=False):
        name = ADAPTERS.get(str(steps))
        if not name:
            raise ValueError("pi-H3 supports 2 or 4 steps.")
        model = _shift(_load(model, name))
        model, = AppleSiliconH3QuickAcceleration().apply(
            model, cache=OFF, sparse=SPARK if spark else OFF, tokens=OFF, log_activity=log_activity)
        sigmas, = PiFlowScheduler().get_sigmas(model, int(steps), 0.0, 1.0, 0.5)
        return model, sigmas


class AppleSiliconPiH3Decode:
    CATEGORY = CATEGORY
    FUNCTION = "decode"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = "Return the pi-H3 DWD video frames. Connect the sampler's output, not denoised_output."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)}}

    def decode(self, samples):
        from .dwd_head import get_dwd_pixels
        return (get_dwd_pixels(samples),)


# Saved pi-H3 benchmark graphs used the three original class IDs. Keep them
# loadable, but leave the IDs to the full extension when it is installed.
class _LegacyAdapter:
    CATEGORY = CATEGORY
    DEPRECATED = True
    FUNCTION = "load_adapter"
    RETURN_TYPES = ("MODEL",)

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "model": ("MODEL",),
            "adapter_name": (folder_paths.get_filename_list("loras"),),
            "adapter_strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
        }}

    def load_adapter(self, model, adapter_name, adapter_strength):
        return (_load(model, adapter_name, adapter_strength),)


class _LegacyScheduler(PiFlowScheduler):
    CATEGORY = CATEGORY
    DEPRECATED = True


class _LegacyDecode(AppleSiliconPiH3Decode):
    DEPRECATED = True


def _standalone_installed():
    registry = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {})
    if any(key in registry for key in _LEGACY):
        return True
    paths = sys.modules.get("folder_paths")
    if not hasattr(paths, "get_folder_paths"):
        return False
    return any((Path(root) / name / "__init__.py").is_file()
               for root in paths.get_folder_paths("custom_nodes")
               for name in ("ComfyUI-piFlow", "comfyui-piflow"))


_LEGACY = {"Load LakonLab Adapter": _LegacyAdapter, "pi-Flow Scheduler": _LegacyScheduler, "DWD Decode": _LegacyDecode}
NODE_CLASS_MAPPINGS = {"AppleSiliconPiH3": AppleSiliconPiH3, "AppleSiliconPiH3Decode": AppleSiliconPiH3Decode}
NODE_DISPLAY_NAME_MAPPINGS = {"AppleSiliconPiH3": "Apple Silicon · pi-H3 1.5", "AppleSiliconPiH3Decode": "pi-H3 DWD Decode"}
if not _standalone_installed():
    NODE_CLASS_MAPPINGS.update(_LEGACY)
