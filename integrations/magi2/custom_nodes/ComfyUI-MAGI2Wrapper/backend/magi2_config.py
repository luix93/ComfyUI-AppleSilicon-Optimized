# Modified for ComfyUI-MAGI2Wrapper. Local imports and single-device execution.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""MAGI-2 configuration: the model architecture, the token layout and the sampling settings."""

import json
import math
import os
from pathlib import Path
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

CKPT_ROOT_ENV = "MAGI2_CKPT_ROOT"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def ckpt_root() -> str:
    """Directory holding the downloaded weights: ``$MAGI2_CKPT_ROOT``, or ``<repo>/ckpt``."""
    return os.environ.get(CKPT_ROOT_ENV) or str(_REPO_ROOT / "ckpt")


def expand_ckpt_path(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return os.path.expanduser(os.path.expandvars(value.replace("${" + CKPT_ROOT_ENV + "}", ckpt_root())))


class _PathsModel(BaseModel):
    """Expands ``${MAGI2_CKPT_ROOT}`` in every field whose name ends with ``_path``."""

    @model_validator(mode="after")
    def _expand_paths(self):
        for name in type(self).model_fields:
            if name.endswith("_path"):
                object.__setattr__(self, name, expand_ckpt_path(getattr(self, name)))
        return self


# --------------------------------------------------------------------------
# Architecture
# --------------------------------------------------------------------------


class MHCConfig(BaseModel):
    """Manifold-constrained hyper-connections: ``num_stream`` residual streams mixed around every branch."""

    num_stream: int = 4


class MoEConfig(BaseModel):
    """Multi-head MoE: the hidden is split into ``num_heads`` heads, each routed to ``top_k`` of its own
    ``num_experts`` experts."""

    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: list[int] = Field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    # Width the hidden is projected to before the routed experts; None keeps hidden_size.
    split_merge_intermediate_size: Optional[int] = None


class ModelConfig(BaseModel):
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    # Width of the dense SwiGLU MLPs (the layers not in moe_config.moe_layers).
    intermediate_size: int = 16384
    # Layers whose norms and projections have one weight per modality (video, audio, text).
    mm_layers: list[int] = Field(default_factory=lambda: [0, 1, 38, 39])
    # Positions carry a fourth, text-order axis next to (t, h, w).
    use_multimodal_rope: bool = True
    mhc_config: MHCConfig = Field(default_factory=MHCConfig)
    moe_config: MoEConfig = Field(default_factory=MoEConfig)

    @model_validator(mode="after")
    def _check_heads(self):
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError(f"num_heads_q ({self.num_heads_q}) must be a multiple of num_heads_kv ({self.num_heads_kv})")
        return self


# --------------------------------------------------------------------------
# Data layout
# --------------------------------------------------------------------------


class DataProxyConfig(BaseModel):
    # Width of the sinusoidal diffusion-time features written into the first channels of every token.
    time_channel_dim: int = 64
    audio_latent_fps: float = 44100 / 1024
    # RoPE time units per second of the shared video / audio time axis.
    time_pos_fps: float = 5.0


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


class EvaluationConfig(_PathsModel):
    vae_stride: Tuple[int, int, int] = (4, 16, 16)
    z_dim: int = 48

    # Euler on the shifted schedule, no classifier-free guidance.
    num_inference_steps: int = 16
    shift: float = 7.0
    audio_shift: float = 3.0
    data_proxy_config: DataProxyConfig = Field(default_factory=DataProxyConfig)

    # Request defaults.
    seed: int = 42

    # "turbo": the distilled Turbo-VAED decoder; "wan": the Wan2.2 VAE's own decoder (slower).
    video_decoder: Literal["turbo", "wan"] = "turbo"
    # Keep the text encoder on the host and move it to the GPU only while it encodes a request.
    offload_text_encoder: bool = True

    model_path: str = "${MAGI2_CKPT_ROOT}/base"
    vae_model_path: str = "${MAGI2_CKPT_ROOT}/vae/Wan2.2_VAE.pth"
    turbo_vae_model_path: str = "${MAGI2_CKPT_ROOT}/turbo_vae"
    audio_vae_model_path: str = "${MAGI2_CKPT_ROOT}/ear_vae"
    # Per-channel mean / std of the audio latents the transformer works in.
    audio_latent_stats_path: str = "${MAGI2_CKPT_ROOT}/base/audio_latent_stats.safetensors"
    txt_model_path: str = "${MAGI2_CKPT_ROOT}/text_encoder"

    @field_validator("shift", "audio_shift")
    @classmethod
    def _positive_shift(cls, value: float, info):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{info.field_name} must be a positive finite number, got {value}")
        return value


class Magi2Config(BaseModel):
    arch_config: ModelConfig = Field(default_factory=ModelConfig)
    evaluation_config: EvaluationConfig = Field(default_factory=EvaluationConfig)


def load_config(config_path: str) -> Magi2Config:
    with Path(config_path).open() as f:
        return Magi2Config(**json.load(f))
