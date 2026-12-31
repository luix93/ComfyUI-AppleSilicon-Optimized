"""Per-model Kandinsky ImageSR precision. No launch flags or global changes."""

from . import attn_router_mps, int8_linear_kernel_mps

FAST = "INT8 ConvRot · fast"
STOCK = "Stock math · W8A16"
_KEY = "asfp8_imagesr_precision"


def _stock_math(executor, *args, **kwargs):
    # Both switches matter. Without the second one long-tile attention can
    # still change rounding, even when the weights use stock dequantization.
    w = int8_linear_kernel_mps.stand_down.set(True)
    a = attn_router_mps.stock_default.set(True)
    try:
        return executor(*args, **kwargs)
    finally:
        attn_router_mps.stock_default.reset(a)
        int8_linear_kernel_mps.stand_down.reset(w)


class AppleSiliconImageSRPrecision:
    CATEGORY = "Apple Silicon/upscale"
    DESCRIPTION = (
        "Choose the sampler math for Kandinsky ImageSR 2.0. Both choices use the "
        "same INT8 ConvRot weights. Fast uses native W8A8 on eligible M5 layers "
        "and the Apple attention router. Stock math keeps the ComfyUI weight-only "
        "path and original attention for this model only. The VAE is unchanged."
    )
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "precision": (
                    [FAST, STOCK],
                    {
                        "default": FAST,
                        "tooltip": "Fast changes pixels. Select Stock math for comparison at the same seed and launch settings.",
                    },
                ),
            }
        }

    def patch(self, model, precision):
        from comfy.model_base import KandinskyImageSR
        from comfy.patcher_extension import WrappersMP

        if not isinstance(model.model, KandinskyImageSR):
            raise ValueError("This precision control requires a Kandinsky ImageSR model.")
        if precision not in (FAST, STOCK):
            raise ValueError(f"Unknown ImageSR precision {precision!r}")
        clone = model.clone()
        key = WrappersMP.DIFFUSION_MODEL
        clone.remove_wrappers_with_key(key, _KEY)
        if precision == STOCK:
            clone.add_wrapper_with_key(key, _KEY, _stock_math)
        return (clone,)


NODE_CLASS_MAPPINGS = {"AppleSiliconImageSRPrecision": AppleSiliconImageSRPrecision}
NODE_DISPLAY_NAME_MAPPINGS = {"AppleSiliconImageSRPrecision": "ImageSR Precision (Apple Silicon)"}
