# Copyright (c) 2026 Hansheng Chen
# Adapted from ComfyUI-piFlow modules/loader_utils.py under Apache-2.0.
# Modified for native MiniMax H3 ConvRot replacements and DWD only.
"""Apply the released pi-H3 1.5 adapters without changing global LoRA mappings."""

import torch

import comfy.ops
import comfy.utils
import comfy.sd

from .minimax_h3_dwd import patch_minimax_h3_dwd


def load_adapter_module(module, sd):
    """Load adapter tensors into a freshly built module in their own format.

    Tensors are assigned as they are. A mixed-precision Linear keeps a dense weight in the adapter's dtype
    instead of its compute dtype, or loads a ComfyUI quantized weight as stored.
    """
    for name, m in module.named_modules():
        prefix = name + "." if name else ""
        if hasattr(m, "factory_kwargs") and prefix + "weight" in sd and prefix + "comfy_quant" not in sd:
            dtype = sd[prefix + "weight"].dtype
            m.factory_kwargs = dict(m.factory_kwargs, dtype=dtype)
            if m.bias is not None:
                m.bias = torch.nn.Parameter(torch.empty_like(m.bias, dtype=dtype), requires_grad=False)
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    if len(missing) > 0 or len(unexpected) > 0:
        raise ValueError("Adapter tensors do not match the module: missing {}, unexpected {}".format(missing, unexpected))


def apply_adapter(model, path, strength):
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    dwd = {key: sd.pop(key) for key in list(sd) if key.startswith("dwd_")}
    if not sd or "dwd_norm_out.linear.weight" not in dwd or "dwd_pixel_refiner.register_tokens" not in dwd:
        raise ValueError("Expected a pi-H3 1.5 DWD adapter in native ComfyUI format.")

    # The released ConvRot files mix native LoRA pairs and full replacements.
    # ComfyUI already maps MiniMax H3's bare module names. Keep these keys
    # local to the model, without installing a process-wide conversion hook.
    lora = {k: sd.pop(k) for k in list(sd) if k.endswith((".lora_A.weight", ".lora_B.weight"))}
    roots_a = {k.removesuffix(".lora_A.weight") for k in lora if k.endswith(".lora_A.weight")}
    roots_b = {k.removesuffix(".lora_B.weight") for k in lora if k.endswith(".lora_B.weight")}
    if not roots_a or roots_a != roots_b:
        raise ValueError("Missing or incomplete pi-H3 LoRA pairs.")


    # Materialize each quantized linear before validating its logical shape.
    diffusion_model = model.model.diffusion_model
    for layer in {k[:-len(".comfy_quant")] for k in sd if k.endswith(".comfy_quant")}:
        old = comfy.utils.get_attr(diffusion_model, layer)
        linear = comfy.ops.mixed_precision_ops().Linear(old.in_features, old.out_features, bias=False, device="cpu")
        load_adapter_module(linear, {k[len(layer) + 1:]: sd.pop(k) for k in list(sd) if k.rpartition(".")[0] == layer
                                     and k.rpartition(".")[2] != "bias"})
        sd[layer + ".weight"] = linear.weight.dequantize()
    for key, value in sd.items():
        # Packed formats (e.g. W4A8, W6A8) store a narrower tensor; compare against the logical weight shape.
        expected = comfy.utils.get_attr(diffusion_model, key).shape
        if value.shape != expected:
            raise ValueError("Adapter tensor {} has shape {}, expected {}. Partial replacement is not supported.".format(
                key, tuple(value.shape), tuple(expected)))

    model = model.clone()
    for key in sd:
        model.patches.pop("diffusion_model." + key, None)
    model.add_patches({"diffusion_model." + key: ("set", (value,)) for key, value in sd.items()}, 1.0)

    model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0)
    missing = [k for k in roots_a if "diffusion_model." + k + ".weight" not in model.patches]
    if missing:
        raise ValueError(f"Unmatched pi-H3 LoRA layers: {sorted(missing)[:3]}")
    return patch_minimax_h3_dwd(model, dwd, load_adapter_module)
