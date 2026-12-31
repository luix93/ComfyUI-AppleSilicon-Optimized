"""Patch #24 — fused Flux2 double/single block attention prep (opt-in ASFP8_DIT_EXT=1).

Flux-family DoubleStreamBlock spends ~8 ms/layer of eager time between the qkv
Linears and the attention call, and SingleStreamBlock ~7 ms, on:

    view -> permute -> q_norm -> k_norm (F.rms_norm over [B,H,S,128]
    non-contiguous views — pathological on MPS) -> 3x torch.cat along seq
    (double block, ~140 MB traffic each) -> eager/kernel RoPE

The dit_ext kernels do the whole chain in one pass and write q/k/v directly in
concatenated [B, H, S, D] attention layout:

  * double block: qkv2_norm_rope — two sources (txt+img) with separate QK norm
    weights, RoPE over the concatenated position table, seq-cat for free;
  * single block: qkv_norm_rope with a row stride — linear1's fused qkv+mlp
    output feeds the kernel directly (no split copy).

RoPE is folded in, so attention runs via optimized_attention directly
(comfy.ldm.flux.math.attention's apply_rope would double-rotate). The rest of
the block (LayerNorms, modulation and projections) stays eager torch. On the
validated M5 Ultra / Torch 2.14 build, flux2_glue also fuses Klein 9B's exact
SwiGLU and single-block MLP output layout.

Numerics: byte-identical to stock on PyTorch 2.14+. The kernels reproduce
native F.rms_norm (reduction order, one rounding) and Kitchen's eager RoPE (each
fp32 product rounded, then the sum); attention receives stock's tensor layout,
and the block glue is stock's own eager sequence (Kitchen adaln, gate product,
in-place residual add).

Guarded per call: non-MPS, non-bf16, masks, modulation_dims, attn1 patches,
missing/mismatched pe, or D > 128 all fall back to the original forward.
Kill switch: ASFP8_DIT_EXT unset/0 (opt-in; ASFP8_NATIVE=1 implies it).
"""

import os
import sys

import torch

from . import flux2_glue
from ._common import inference_only

TAG = "[AppleSilicon-Optimized/flux_fast]"

_installed = False
_orig_double = None
_orig_single = None
_kernel = None
_announced = set()   # {"double", "single"} once the fused path first engages


def _announce(which):
    # stderr: ComfyUI's log interception swallows stdout during execution.
    if which not in _announced:
        _announced.add(which)
        sys.stderr.write(f"{TAG} fused {which}-block path engaged.\n")


_reasons = set()


def _fallback(which, reason):
    """Debug aid: with ASFP8_FLUX_FAST_DEBUG=1, log each distinct fallback
    reason once so silent per-call fallbacks are diagnosable."""
    if os.environ.get("ASFP8_FLUX_FAST_DEBUG") == "1" and (which, reason) not in _reasons:
        _reasons.add((which, reason))
        sys.stderr.write(f"{TAG} {which}-block fallback: {reason}\n")
    return True


def _stock_chunks(x, transformer_options, modulation_dims):
    """True when stock builds this block's activations in token chunks (multi-view sequences
    with background token dropping, ComfyUI v0.46+). That path normalizes and rotates q/k in
    place with Kitchen's rms_rope_, so the block keeps stock's forward."""
    if not transformer_options.get("chunk_tokens"):
        return False
    try:
        from comfy.ldm.flux.layers import chunk_tokens
    except ImportError:
        return False
    return bool(chunk_tokens(x, transformer_options, modulation_dims))


def _eps(norm, dtype, device=None):
    """The eps stock's RMSNorm module applies: eps=None goes to F.rms_norm as
    None, whose effective value is measured on this runtime (None = unknown)."""
    e = getattr(norm, "eps", None)
    if e is not None:
        return float(e)
    from ._common import native_rms_norm_default_eps
    return native_rms_norm_default_eps(device or "mps", dtype)


def _norm_w(norm, device):
    return norm.weight.to(dtype=torch.bfloat16, device=device)


def _pe_ok(pe, B, S, D):
    return (
        pe is not None
        and pe.dtype == torch.float32
        and pe.shape[-3:] == (D // 2, 2, 2)
        and pe.numel() == B * S * (D // 2) * 4   # broadcast over heads only
    )


def _fast_double_forward(self, img, txt, vec, pe, attn_mask=None,
                         modulation_dims_img=None, modulation_dims_txt=None,
                         transformer_options={}):
    K = _kernel
    patches = transformer_options.get("patches", {})
    B, S_img, _ = img.shape
    S_txt = txt.shape[1]
    H = self.num_heads
    D = self.hidden_size // H
    if (
        (K is None and _fallback("double", "kernel unavailable"))
        # ComfyUI 0.50 uses out-of-place residuals during LoRA training.
        or (not inference_only() and _fallback("double", "training or gradients"))
        or (img.device.type != "mps" and _fallback("double", "non-MPS"))
        or ((img.dtype != torch.bfloat16 or txt.dtype != torch.bfloat16)
            and _fallback("double", f"dtype {img.dtype}/{txt.dtype}"))
        or (attn_mask is not None and _fallback("double", "attn_mask"))
        or ((modulation_dims_img is not None or modulation_dims_txt is not None)
            and _fallback("double", "modulation_dims"))
        or (("attn1_patch" in patches or "attn1_output_patch" in patches)
            and _fallback("double", "attn1 patches"))
        or ((D > 128 or D % 32 != 0) and _fallback("double", f"D={D}"))
        or (not _pe_ok(pe, B, S_txt + S_img, D)
            and _fallback("double", f"pe {None if pe is None else (pe.dtype, tuple(pe.shape))}"))
        or (_stock_chunks(img, transformer_options, modulation_dims_img)
            and _fallback("double", "stock token chunking"))
    ):
        return _orig_double(self, img, txt, vec, pe, attn_mask=attn_mask,
                            modulation_dims_img=modulation_dims_img,
                            modulation_dims_txt=modulation_dims_txt,
                            transformer_options=transformer_options)

    from comfy.ldm.flux.layers import apply_mod
    from comfy.ldm.modules import attention as A
    modulated_norm = _modulated_norm()

    if self.modulation:
        img_mod1, img_mod2 = self.img_mod(vec)
        txt_mod1, txt_mod2 = self.txt_mod(vec)
    else:
        # global modulation (Flux2): vec is the precomputed ModulationOut pairs
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec

    img_qkv = self.img_attn.qkv(
        modulated_norm(img, self.img_norm1, img_mod1.scale, img_mod1.shift))
    txt_qkv = self.txt_attn.qkv(
        modulated_norm(txt, self.txt_norm1, txt_mod1.scale, txt_mod1.shift))
    if img_qkv.dtype != torch.bfloat16 or txt_qkv.dtype != torch.bfloat16:
        return _orig_double(self, img, txt, vec, pe, attn_mask=attn_mask,
                            modulation_dims_img=modulation_dims_img,
                            modulation_dims_txt=modulation_dims_txt,
                            transformer_options=transformer_options)

    dev = img.device
    inorm, tnorm = self.img_attn.norm, self.txt_attn.norm
    eps = [_eps(n, img.dtype, dev) for n in (inorm.query_norm, inorm.key_norm,
                                             tnorm.query_norm, tnorm.key_norm)]
    if None in eps or eps[0] != eps[2] or eps[1] != eps[3]:
        return _orig_double(self, img, txt, vec, pe, attn_mask=attn_mask,
                            modulation_dims_img=modulation_dims_img,
                            modulation_dims_txt=modulation_dims_txt,
                            transformer_options=transformer_options)
    # Stock concatenates txt|img q/k/v along the sequence: contiguous [B,H,S,D].
    q, k, v = K.qkv2_norm_rope(
        txt_qkv.contiguous(), img_qkv.contiguous(),
        pe.reshape(B * (S_txt + S_img), -1).contiguous(),
        _norm_w(tnorm.query_norm, dev), _norm_w(tnorm.key_norm, dev),
        _norm_w(inorm.query_norm, dev), _norm_w(inorm.key_norm, dev),
        H, D, eps[0], eps[1],
    )
    del img_qkv, txt_qkv
    _announce("double")

    # RoPE already applied — go straight to the router, not flux math.attention.
    attn = A.optimized_attention(*_wrap(A, q, k, v), H, skip_reshape=True, mask=None,
                                 transformer_options=transformer_options,
                                 **_preferred(self))
    del q, k, v
    txt_attn, img_attn = attn[:, :S_txt], attn[:, S_txt:]

    # The rest is stock's eager sequence (gate product, then in-place add).
    img += apply_mod(self.img_attn.proj(img_attn), img_mod1.gate, None, None)
    del img_attn
    img += apply_mod(self.img_mlp(modulated_norm(img, self.img_norm2, img_mod2.scale,
                                                 img_mod2.shift)), img_mod2.gate, None, None)
    txt += apply_mod(self.txt_attn.proj(txt_attn), txt_mod1.gate, None, None)
    del txt_attn
    txt += apply_mod(self.txt_mlp(modulated_norm(txt, self.txt_norm2, txt_mod2.scale,
                                                 txt_mod2.shift)), txt_mod2.gate, None, None)
    return img, txt


def _fast_single_forward(self, x, vec, pe, attn_mask=None, modulation_dims=None,
                         transformer_options={}):
    K = _kernel
    patches = transformer_options.get("patches", {})
    B, S, _ = x.shape
    H = self.num_heads
    D = self.hidden_size // H
    if (
        (K is None and _fallback("single", "kernel unavailable"))
        or (not inference_only() and _fallback("single", "training or gradients"))
        or (x.device.type != "mps" and _fallback("single", "non-MPS"))
        or (x.dtype != torch.bfloat16 and _fallback("single", f"dtype {x.dtype}"))
        or (attn_mask is not None and _fallback("single", "attn_mask"))
        or (modulation_dims is not None and _fallback("single", "modulation_dims"))
        or (("attn1_patch" in patches or "attn1_output_patch" in patches)
            and _fallback("single", "attn1 patches"))
        or ((D > 128 or D % 32 != 0) and _fallback("single", f"D={D}"))
        or (not _pe_ok(pe, B, S, D)
            and _fallback("single", f"pe {None if pe is None else (pe.dtype, tuple(pe.shape))}"))
        or (_stock_chunks(x, transformer_options, modulation_dims)
            and _fallback("single", "stock token chunking"))
    ):
        return _orig_single(self, x, vec, pe, attn_mask=attn_mask,
                            modulation_dims=modulation_dims,
                            transformer_options=transformer_options)

    from comfy.ldm.flux.layers import apply_mod
    from comfy.ldm.modules import attention as A
    modulated_norm = _modulated_norm()

    if self.modulation:
        mod, _ = self.modulation(vec)
    else:
        mod = vec   # global modulation (Flux2): precomputed ModulationOut
    lin = self.linear1(modulated_norm(x, self.pre_norm, mod.scale, mod.shift))
    if lin.dtype != torch.bfloat16 or not lin.is_contiguous():
        return _orig_single(self, x, vec, pe, attn_mask=attn_mask,
                            modulation_dims=modulation_dims,
                            transformer_options=transformer_options)

    eps_q = _eps(self.norm.query_norm, x.dtype, x.device)
    eps_k = _eps(self.norm.key_norm, x.dtype, x.device)
    if eps_q is None or eps_k is None:
        return _orig_single(self, x, vec, pe, attn_mask=attn_mask,
                            modulation_dims=modulation_dims,
                            transformer_options=transformer_options)
    # linear1 output is [B, S, 3*H*D + mlp_first]; the kernel reads the qkv
    # columns via the row stride — no split copy. q/k come back contiguous
    # [B,H,S,D] like stock's QKNorm outputs; v is stock's strided view.
    q, k, _ = K.qkv_norm_rope(
        lin, pe.reshape(B * S, -1).contiguous(),
        _norm_w(self.norm.query_norm, x.device), _norm_w(self.norm.key_norm, x.device),
        H, H, D, eps_q, eps_k,
        with_v=False,
    )
    v = lin[..., :3 * self.hidden_size].view(B, S, 3, H, D).permute(2, 0, 3, 1, 4)[2]

    _announce("single")
    attn = A.optimized_attention(*_wrap(A, q, k, v), H, skip_reshape=True, mask=None,
                                 transformer_options=transformer_options,
                                 **_preferred(self))
    del q, k, v

    merged = flux2_glue.single_mlp_input(self, lin, attn)
    if merged is None:
        mlp = lin[..., 3 * self.hidden_size:]
        if self.yak_mlp:
            mlp = self.mlp_act(mlp[..., self.mlp_hidden_dim_first // 2:]) \
                * mlp[..., :self.mlp_hidden_dim_first // 2]
        else:
            mlp = self.mlp_act(mlp)
        merged = torch.cat((attn, mlp), 2)
    output = self.linear2(merged)
    x += apply_mod(output, mod.gate, None, None)
    return x


def _modulated_norm():
    """Stock modulated_norm (Kitchen adaln on current cores) without dims."""
    import comfy.ldm.flux.layers as FL
    fn = getattr(FL, "modulated_norm", None)
    if fn is not None:
        return lambda x, norm, scale, shift: fn(x, norm, scale, shift, None)
    return lambda x, norm, scale, shift: FL.apply_mod(norm(x), 1 + scale, shift, None)


def _wrap(A, *tensors):
    wrap = getattr(A, "AttentionTensorContainer", None)
    return tensors if wrap is None else tuple(wrap(t) for t in tensors)


def _preferred(block):
    att = getattr(block, "comfy_attention", None)
    return {} if att is None else {"preferred_attention": att}


def install():
    global _installed, _orig_double, _orig_single, _kernel
    if _installed:
        return
    if sys.platform != "darwin":
        return
    if os.environ.get("ASFP8_DIT_EXT") != "1":
        return  # opt-in, same switch as the other DiT kernels
    if os.environ.get("ASFP8_FLUX_FAST", "1") != "1":
        return  # per-patch kill switch (A/B isolation from rope_fast/lumina)
    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        return

    try:
        import comfy.ldm.flux.layers as FL
    except Exception as e:
        print(f"{TAG} comfy flux layers unavailable ({e!r}); not installed.")
        return

    from .dit_ext import loader
    _kernel = loader.module()
    if _kernel is None or not hasattr(_kernel, "qkv2_norm_rope"):
        print(f"{TAG} dit_ext qkv2 kernel unavailable; flux fast path stays off.")
        return

    _orig_double = FL.DoubleStreamBlock.forward
    FL.DoubleStreamBlock.forward = _fast_double_forward
    _orig_single = FL.SingleStreamBlock.forward
    FL.SingleStreamBlock.forward = _fast_single_forward
    _installed = True
    flux2_glue.install()
    print(f"{TAG} Flux double/single block fast path on MPS: fused "
          f"qkv+QKNorm+RoPE+seq-cat via Metal (eager fallback per call).")
