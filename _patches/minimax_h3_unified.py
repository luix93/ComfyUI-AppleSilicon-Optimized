"""Unified, opt-in MiniMax H3 acceleration node for Apple Silicon.

The individual mechanisms keep their existing implementation boundaries; this
module is deliberately a small coordinator.  Applying them in one place gives
the workflow a stable order and lets the frontend hide settings for mechanisms
that are disabled without duplicating any inference code.
"""

from __future__ import annotations

import logging
from typing import Any

from . import minimax_h3_structure
from . import minimax_h3cache
from . import minimax_h3_sparse

SPARSE_BACKENDS = ["bf16", "int8", "dense_int8", "dense_floatpv", "int8_hybrid", "vsa_metal", "dense_int8_v2", "dense_int8_v3", "spark"]
# Removed backends; saved workflows that select one run SOL INT8 instead.
REMOVED_BACKENDS = ("veda_metal", "veda_mlx")


DISABLED = "disabled"
SPECTRUM_MODES = ("spectrum_protected", "spectrum_fast")
MOTION_CACHE_MODE = "motion_cache"


def apply_spectrum_preset(model: Any, mode: str, verbose: bool,
                          blend_weight: float = 0.5):
    """Apply our Spectrum runtime directly, with the measured preset."""
    from .h3_runtime.spectrum.api import apply
    return apply(model, protected=mode == "spectrum_protected",
                 blend_weight=float(blend_weight), verbose=bool(verbose))


def apply_motion_cache_preset(model: Any, verbose: bool,
                             reuse_threshold: float = 0.15,
                             motion_strength: float = 1.0,
                             warmup_steps: int = 4,
                             max_consecutive_skips: int = 2,
                             start_percent: float = 0.15,
                             end_percent: float = 0.95):
    from .h3_runtime.motion.runtime import apply

    return apply(
        model, reuse_threshold=float(reuse_threshold), motion_strength=float(motion_strength),
        warmup_steps=int(warmup_steps), max_consecutive_skips=int(max_consecutive_skips),
        start_percent=float(start_percent), end_percent=float(end_percent),
        subsample_factor=8, verbose=bool(verbose),
    )

# First-block reuse and our Spectrum runtime accelerate sampling;
# oracle modes are non-skipping diagnostics. Earlier in-house forecasting and
# block Taylor remain research functions without standalone public nodes.
CACHE_MODES = (
    DISABLED,
    minimax_h3cache.FIRST_BLOCK_CACHE_MODE,
    minimax_h3cache.FIRST_BLOCK_CACHE_PER_STEP_MODE,
    minimax_h3cache.ORACLE_PREDICTION_MODE,
    minimax_h3cache.BLOCK_ORACLE_PREDICTION_MODE,
    *SPECTRUM_MODES,
    MOTION_CACHE_MODE,
)

# corrected is the production sparse route. Dense reference and oracle are
# retained as non-sparse diagnostic choices; the visibly unsafe hard-drop route is
# not offered by the unified node.
SPARSE_MODES = (
    "corrected",
    "dense_reference",
    "oracle",
)


def apply_h3_acceleration(
    model: Any,
    cache_mode: str,
    cache_reuse_threshold: float,
    cache_start_percent: float,
    cache_end_percent: float,
    cache_max_consecutive_skips: int,
    cache_audio_weight: float,
    cache_verbose: bool,
    token_reduction: bool,
    token_reduction_scale: float,
    token_early_evaluations: int,
    token_detail_restore_block: int,
    token_coarse_restore_block: int,
    token_verbose: bool,
    sparse_attention: bool,
    sparse_mode: str,
    sparse_tau: float,
    sparse_start_percent: float,
    sparse_end_percent: float,
    sparse_dense_leading_blocks: int,
    sparse_min_sequence_tokens: int,
    sparse_verbose: bool,
    sparse_backend: str = "bf16",
    sparse_dense_layers: str = "",
    sparse_window_mode: str = "sigma_percent",
    motion_reuse_threshold: float = 0.15,
    motion_strength: float = 1.0,
    motion_warmup_steps: int = 4,
    motion_max_consecutive_skips: int = 2,
    motion_start_percent: float = 0.15,
    motion_end_percent: float = 0.95,
    spectrum_blend_weight: float = 0.5,
    sparse_memory_budget_gib: float = 0.0,
    sparse_topk_ratio: float = 0.0,
    token_start_percent: float = 0.0,
    token_end_percent: float = 1.0,
    token_phase_policy: str = "evaluation_count",
    token_early_step_fraction: float = 0.5,
    sparse_approximate_references: bool = False,
    vsa_tile_size: int = 128,
    vsa_keep_percent: float = 10.,
    vsa_reference_keep_percent: float = 10.,
    vsa_head_chunk: int = 4,
    inherit_attention: bool = False,
    forecast_cache: bool = False,
):
    """Attach the selected H3 mechanisms in their supported composition order."""
    from .attn_router_mps import AUTO_INT8_KEY
    options = getattr(model, "model_options", {}).get("transformer_options", {})
    if options.get(AUTO_INT8_KEY) and (not inherit_attention or sparse_attention):
        # Off, protected layers, and declined calls all keep their original arithmetic.
        model = model.clone()
        model.model_options["transformer_options"][AUTO_INT8_KEY] = False
    if forecast_cache or cache_mode != DISABLED:
        if "forecast_cache" in options or (forecast_cache and (cache_mode != DISABLED or any(
                k in options for k in ("easycache", "asfp8_h3cache", "minimax_h3_motioncache", "spectrum_h3_binding")))):
            raise ValueError("Use only one temporal cache. Remove Forecast Cache or set Temporal cache to Off.")
    if sparse_backend in REMOVED_BACKENDS:
        # Veda was removed; workflows saved with it run SOL INT8 instead.
        logging.warning("[AppleSilicon-Optimized/H3] sparse backend %r was removed; using SOL INT8.", sparse_backend)
        sparse_backend = "int8"
    if cache_mode not in CACHE_MODES:
        raise ValueError(f"unsupported H3 cache mode: {cache_mode!r}")
    if sparse_mode not in SPARSE_MODES:
        raise ValueError(f"unsupported H3 sparse mode: {sparse_mode!r}")
    if sparse_attention and sparse_backend == "spark" and (cache_mode != DISABLED or token_reduction or forecast_cache or "forecast_cache" in options):
        raise ValueError("For H3 Spark Metal set Temporal cache and Token reduction to Off")
    if sparse_attention and sparse_backend == "vsa_metal":
        if cache_mode != DISABLED or token_reduction or forecast_cache or "forecast_cache" in options:
            raise ValueError("FastH3 Metal VSA: set Temporal cache and Token reduction to Off")
        from .minimax_h3_vsa import apply_vsa
        return apply_vsa(model, tile_size=int(vsa_tile_size), keep_percent=float(vsa_keep_percent),
            reference_keep_percent=float(vsa_reference_keep_percent), start_percent=float(sparse_start_percent),
            end_percent=float(sparse_end_percent), min_tokens=int(sparse_min_sequence_tokens),
            dense_layers=sparse_dense_layers, head_chunk=int(vsa_head_chunk),
            memory_budget_gib=float(sparse_memory_budget_gib), verbose=bool(sparse_verbose))

    # One temporal predictor, followed by optional per-evaluation mechanisms.
    # Register it first so skipped calls never enter the token/sparse wrappers.
    patched = model
    if forecast_cache:
        try:
            from comfy_extras.nodes_easycache import ForecastCacheNode
        except ImportError as exc:
            raise ValueError("Forecast Cache requires a ComfyUI version with the Forecast Cache node.") from exc
        patched = ForecastCacheNode.execute(patched, reuse_threshold=0.20, start_percent=0.15,
                                            end_percent=0.90, max_skip=2).result[0]
    elif cache_mode == MOTION_CACHE_MODE:
        patched = apply_motion_cache_preset(
            patched, cache_verbose, motion_reuse_threshold, motion_strength,
            motion_warmup_steps, motion_max_consecutive_skips,
            motion_start_percent, motion_end_percent)
    elif cache_mode in SPECTRUM_MODES:
        patched = apply_spectrum_preset(patched, cache_mode, cache_verbose, spectrum_blend_weight)
    elif cache_mode != DISABLED:
        patched = minimax_h3cache.apply_h3cache(
            patched,
            reuse_threshold=float(cache_reuse_threshold),
            start_percent=float(cache_start_percent),
            end_percent=float(cache_end_percent),
            max_consecutive_skips=int(cache_max_consecutive_skips),
            audio_weight=float(cache_audio_weight),
            cached_suffix_blocks=0,
            prediction_mode=cache_mode,
            verbose=bool(cache_verbose),
        )

    if token_reduction:
        patched = minimax_h3_structure.apply_h3_token_reduction(
            patched,
            reduction_scale=float(token_reduction_scale),
            early_evaluations=int(token_early_evaluations),
            detail_restore_block=int(token_detail_restore_block),
            coarse_restore_block=int(token_coarse_restore_block),
            verbose=bool(token_verbose),
            start_percent=float(token_start_percent),
            end_percent=float(token_end_percent),
            phase_policy=token_phase_policy,
            early_step_fraction=float(token_early_step_fraction),
        )

    if sparse_attention:
        patched = minimax_h3_sparse.apply_h3_sparse(
            patched,
            mode=sparse_mode,
            tau=float(sparse_tau),
            start_percent=float(sparse_start_percent),
            dense_leading_blocks=int(sparse_dense_leading_blocks),
            min_sequence_tokens=int(sparse_min_sequence_tokens),
            verbose=bool(sparse_verbose),
            block_size=minimax_h3_sparse.BLOCK_SIZE,
            end_percent=float(sparse_end_percent),
            temporal_taps=minimax_h3_sparse.TEMPORAL_TAPS,
            backend=sparse_backend,
            dense_layers=sparse_dense_layers,
            window_mode=sparse_window_mode,
            memory_budget_gib=float(sparse_memory_budget_gib),
            topk_ratio=float(sparse_topk_ratio) if sparse_backend in ("int8", "int8_hybrid", "spark") else 0.0,
            approximate_references=bool(sparse_approximate_references) and sparse_backend in ("int8", "int8_hybrid", *minimax_h3_sparse.DENSE_QUANT_BACKENDS),
        )

    return patched


class AppleSiliconH3Acceleration:
    """Advanced control surface for MiniMax H3 acceleration."""

    CATEGORY = "Apple Silicon/H3"
    DESCRIPTION = (
        "Advanced MiniMax H3 acceleration with measured presets and custom controls. "
        "Use H3 Acceleration · Simple for three compact recipe selectors. "
        "New nodes default to MotionCache 0.15 alone: closest content preservation "
        "in our 20-step tests, not bit-exact. MotionCache and Spectrum are bundled. "
        "Combine one cache method with sparse attention and/or token reduction. "
        "Select Exact to disable this node's approximations. "
        "Saved workflows keep their settings. Presets are not validated for 4/6/8-step Turbo LoRAs."
    )
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),

            # Cache ---------------------------------------------------------
            "cache_mode": (list(CACHE_MODES), {
                "default": MOTION_CACHE_MODE,
                "tooltip": "Choose one temporal predictor; combine it with sparse attention and/or token reduction. MotionCache and Spectrum are bundled. Spectrum protected keeps first 4/final 2 evaluations actual; fast keeps first/final 1. MotionCache uses the tested 0.15 preset. Tested at 20 steps. Oracle modes do not skip work.",
            }),
            "cache_reuse_threshold": ("FLOAT", {
                "default": 0.20, "min": 0.0, "max": 1.0, "step": 0.001,
            }),
            "cache_start_percent": ("FLOAT", {
                "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
            }),
            "cache_end_percent": ("FLOAT", {
                "default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01,
            }),
            "cache_max_consecutive_skips": ("INT", {
                "default": 2, "min": 1, "max": 20, "step": 1,
            }),
            "cache_audio_weight": ("FLOAT", {
                "default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05,
            }),
            "cache_verbose": ("BOOLEAN", {"default": False}),

            # Structural acceleration -------------------------------------
            "token_reduction": ("BOOLEAN", {"default": False}),
            "token_reduction_scale": ("FLOAT", {
                "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
            }),
            "token_early_evaluations": ("INT", {
                "default": 10, "min": 1, "max": 20, "step": 1,
            }),
            "token_detail_restore_block": ("INT", {
                "default": 30, "min": 8, "max": 44, "step": 1,
            }),
            "token_coarse_restore_block": ("INT", {
                "default": 33, "min": 12, "max": 48, "step": 1,
                "tooltip": "Restore full tokens before the late blocks. Values above 33 can produce repeated edges/banding, especially with Turbo I2V.",
            }),
            "token_verbose": ("BOOLEAN", {"default": False}),

            # Sparse attention --------------------------------------------
            "sparse_attention": ("BOOLEAN", {"default": False}),
            "sparse_mode": (list(SPARSE_MODES), {"default": "corrected"}),
            "sparse_tau": ("FLOAT", {
                "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
            }),
            "sparse_start_percent": ("FLOAT", {
                "default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01,
            }),
            "sparse_end_percent": ("FLOAT", {
                "default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01,
            }),
            "sparse_dense_leading_blocks": ("INT", {
                "default": 2, "min": 0, "max": 49, "step": 1,
            }),
            "sparse_min_sequence_tokens": ("INT", {
                "default": 0, "min": 0, "max": 131072, "step": 512,
            }),
            "sparse_verbose": ("BOOLEAN", {"default": False}),
        }, "optional": {
            # Appended for compatibility with existing saved widget positions.
            "sparse_backend": (SPARSE_BACKENDS, {
                "default": "bf16",
                "tooltip": "Spark is experimental M5 INT8 for standard H3 text-to-video with audio. It groups video keys and uses weighted summaries for skipped tiles. Disable cache and token reduction. BF16/INT8 select SOL. Dense INT8 keeps every token but quantizes QK/PV. Dense floating PV quantizes QK only, retaining BF16 PV with FP32 accumulation. Dense INT8 v2 keeps every token with the general INT8 kernel: 255-level probabilities, per-channel V scales and INT32 accumulation, measured closer to exact than Dense INT8 at equal speed. Dense INT8 v3 adds Kitchen-style numerics (Q/K rotation, per-tile probabilities): about 2.4x lower error than v2 on long clips for ~8% more attention time. SOL hybrid uses dense INT8 in protected layers inside its sampling window; protected steps stay exact. Each method approximates attention; choose one.",
            }),
            "sparse_dense_layers": ("STRING", {
                "default": "",
                "tooltip": "Additional zero-based layers kept dense, e.g. 0,1,33,34,35. Empty preserves the existing leading-layer policy.",
            }),
            "sparse_window_mode": (["sigma_percent", "step_fraction"], {
                "default": "sigma_percent",
                "tooltip": "sigma_percent preserves older workflows. step_fraction uses the actual sampler schedule: 0.20–0.90 protects the first 4 and last 2 of 20 steps, with 14 sparse steps in between.",
            }),
            "motion_reuse_threshold": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
            "motion_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.1}),
            "motion_warmup_steps": ("INT", {"default": 4, "min": 2, "max": 20, "step": 1}),
            "motion_max_consecutive_skips": ("INT", {"default": 2, "min": 1, "max": 10, "step": 1}),
            "motion_start_percent": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
            "motion_end_percent": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
            "spectrum_blend_weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            "sparse_memory_budget_gib": ("FLOAT", {
                "default": 0.0, "min": 0.0, "max": 4096.0, "step": 1.0,
                "tooltip": "SOL and Spark temporary-memory ceiling, not preallocated. 0 = Auto: up to 12.5% of RAM (32 GiB on a 256 GiB Mac), limited by free-memory headroom. Positive values set a manual GiB ceiling. Memory limits do not change attention math.",
            }),
            "sparse_topk_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.9, "step": 0.005,
                "tooltip": "Spark uses the fraction of complete video tiles, rounded up. 0 selects 20%. For INT8 SOL, 0 keeps existing tau routing. Otherwise tau is ignored and this fraction of video blocks is selected, plus global/local protection and pooled tail. Top-k supports up to 262,144 packed tokens (Metal sort shared-memory limit)."}),
            "token_start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Fraction of sampler steps to protect at the start. 0 preserves the original token recipes. Protection rounds outward on short schedules."}),
            "token_end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Stop token reduction at this fraction of sampler steps; the remaining steps retain all tokens."}),
            "token_phase_policy": (["evaluation_count", "capped_steps"], {"default": "evaluation_count",
                "tooltip": "evaluation_count preserves saved recipes. capped_steps uses a fraction of actual sampler steps, capped by Early evaluations; CFG calls and cache skips do not move the boundary."}),
            "token_early_step_fraction": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "capped_steps only: fraction of sampler steps using Early restore block, rounded down and capped by Early evaluations. Remaining steps use Later restore block."}),
            "sparse_approximate_references": ("BOOLEAN", {"default": False,
                "tooltip": "SOL INT8 and dense quantized modes: approximate visual reference and guide attention. Text/audio query rows remain exact; dense modes retain every key connection; output identity, motion and sound can still change indirectly. Off preserves existing behavior. Requires the native H3 layout; incompatible layouts fall back to protected references."}),
            "vsa_tile_size": ("INT", {"default": 128, "min": 64, "max": 128, "step": 64,
                "tooltip": "VSA only. 128 matches FastH3 Omni's published recipe; 64 matches ComfyUI's VSA tile geometry."}),
            "vsa_keep_percent": ("FLOAT", {"default": 10., "min": .5, "max": 100., "step": .5}),
            "vsa_reference_keep_percent": ("FLOAT", {"default": 10., "min": .5, "max": 100., "step": .5}),
            "vsa_head_chunk": ("INT", {"default": 4, "min": 1, "max": 56}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, sparse_backend=None):
        # Workflows saved with a removed backend stay executable (mapped to SOL INT8).
        if sparse_backend is None or sparse_backend in SPARSE_BACKENDS or sparse_backend in REMOVED_BACKENDS:
            return True
        return f"Unknown H3 sparse backend: {sparse_backend!r}"

    def apply(self, model, **settings):
        return (apply_h3_acceleration(model, **settings),)


NODE_CLASS_MAPPINGS = {
    "AppleSiliconH3UnifiedAcceleration": AppleSiliconH3Acceleration,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AppleSiliconH3UnifiedAcceleration": "H3 Apple Silicon Acceleration",
}
