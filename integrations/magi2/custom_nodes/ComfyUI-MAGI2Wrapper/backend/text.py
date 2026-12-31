# Copyright (c) 2026 SandAI. All Rights Reserved.
# Adapted from MAGI-2 inference/model/text_encoder.py under the root LICENSE.
# Changes: text-only prompt construction, sparse embedding reads and streaming
# of the first 62 text layers. No reference-media tokens or vision model.
"""Text conditioning shared by T2V and first-frame I2V.

The first frame enters the diffusion model through the video VAE, not Qwen.
The model sees one unpadded conversation, so its native text path computes
the same position IDs as the upstream multimodal model with no media slots.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from contextlib import nullcontext
from functools import partial
from pathlib import Path

RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
LABEL = "User Prompt:"
FEATURE_LAYER = 61
FEATURE_WIDTH = 5120
MAX_PROMPT_TOKENS = 16384
TRANSFORMERS_VERSION = "5.17.0"
PREFIX = "model.language_model."


def _tokens(tokenizer, prompt):
    """Preserve the exact prompt whitespace and the chat template's closing tokens."""
    import torch

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompt_ids = ids(prompt)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {len(prompt_ids)}")
    content = [{"type": "text", "text": RULES}, {"type": "text", "text": LABEL + "\n" + prompt}]
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
    )["input_ids"][0].tolist()
    label = ids(LABEL)
    start = next((i + len(label) for i in range(len(chat)) if chat[i:i + len(label)] == label), None)
    if start is None:
        raise ValueError("Missing MAGI-2 prompt marker. Check the Qwen3.5-27B tokenizer and chat template.")
    end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")
    end = next((i for i in range(len(chat) - 1, start - 1, -1) if chat[i] == end_token), len(chat))
    # Tokenizing the delimiter and prompt together can merge the first BPE token.
    prefix = chat[:start] + ids("\n")
    return torch.tensor([prefix + prompt_ids + chat[end:]], dtype=torch.long, device="cpu"), len(prefix)


class _Weights:
    """Map only the files containing the requested decoder layer's parameters."""

    def __init__(self, path):
        from safetensors import safe_open

        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        if index.is_file():
            self.files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.path / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"Missing Qwen3.5-27B safetensors and index in {self.path}")
            with safe_open(single, framework="pt", device="cpu") as f:
                self.files = {key: single.name for key in f.keys()}

    def file(self, key):
        name = self.files.get(key)
        if not name or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Expected a local Qwen3.5-27B safetensors shard for {key}")
        return self.path / name

    def embeddings(self, token_ids, device):
        import torch
        from safetensors import safe_open

        key = PREFIX + "embed_tokens.weight"
        # CPU safetensors views are memory-mapped. Only the indexed rows are
        # materialized and transferred, even for the 2.5 GB embedding table.
        with safe_open(self.file(key), framework="pt", device="cpu") as f:
            table = f.get_tensor(key)
            rows = table.index_select(0, token_ids.flatten())
        return rows.unsqueeze(0).to(device=device, dtype=torch.bfloat16)

    def layer(self, i, module, device):
        import torch
        from safetensors import safe_open

        prefix = f"{PREFIX}layers.{i}."
        by_file = defaultdict(list)
        for key in module.state_dict():
            by_file[self.file(prefix + key)].append(key)
        state = {}
        for file, keys in by_file.items():
            with safe_open(file, framework="pt", device="cpu") as f:
                for key in keys:
                    state[key] = f.get_tensor(prefix + key).to(device=device, dtype=torch.bfloat16)
        module.load_state_dict(state, strict=True, assign=True)


def _stream(config, weights, token_ids, start, device, interrupt, feature_layer=FEATURE_LAYER, progress=None):
    """Read, evaluate and release each decoder block on the selected device."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    def load(index, layer, args):
        interrupt()
        load_layer(index, layer, device)
        if progress:
            progress(index + 1, feature_layer + 1)

    def release(layer, args, output):
        layer.to_empty(device="meta")

    with torch.inference_mode():
        config._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = Qwen3_5TextModel(config)
        # Layer 61's *output* is MAGI-2's hidden_states[-3]. Stop before
        # layers 62 and 63 and omit Qwen's final normalization.
        model.layers = model.layers[:feature_layer + 1]
        model.norm = torch.nn.Identity()
        model.rotary_emb = Qwen3_5TextRotaryEmbedding(config).to(device=device)
        model.eval().requires_grad_(False)
        for i, layer in enumerate(model.layers):
            layer.register_forward_pre_hook(partial(load, i))
            layer.register_forward_hook(release, always_call=True)
        reader = (weights.layer_reader(device, len(model.layers)) if hasattr(weights, "layer_reader")
                  else nullcontext(weights.layer))
        with reader as load_layer:
            hidden = model(
                inputs_embeds=weights.embeddings(token_ids, device),
                attention_mask=torch.ones_like(token_ids, device=device),
                use_cache=False, return_dict=True,
            ).last_hidden_state
        feature = hidden[0, start:].to(device="cpu", dtype=torch.bfloat16, copy=True)
        if not torch.isfinite(feature).all():
            raise ValueError("Qwen3.5-27B returned nonfinite MAGI-2 text features")
        return feature


def _reader(path, config):
    from .encoders import config_for

    if path.suffix.lower() == ".gguf" and path.is_file():
        from .qwen_gguf import GGUFWeights
        return GGUFWeights(path, config)
    quant = config_for(path)
    method = quant.get("quant_method")
    if method == "fp8":
        from .qwen_packed import PackedWeights
        return PackedWeights(path, quant)
    if method in {"awq", "gptq"}:
        from .qwen_int4 import Int4Weights
        return Int4Weights(path, quant)
    return _Weights(path)


def encode_text(path, prompt, device, interrupt=lambda: None, *, progress=None, roots=()):
    """Return CPU bfloat16 conditioning [tokens, 5120] from Qwen3.5-27B."""
    from .encoders import check_files, tokenizer_directory

    interrupt()
    try:
        import transformers
        from transformers import AutoTokenizer, Qwen3_5TextConfig
    except ImportError as exc:
        raise RuntimeError(f"Install transformers=={TRANSFORMERS_VERSION} in the ComfyUI environment.") from exc
    if transformers.__version__ != TRANSFORMERS_VERSION:
        logging.getLogger(__name__).warning("Using transformers %s. MAGI-2 was tested with %s.",
                                            transformers.__version__, TRANSFORMERS_VERSION)
    path = Path(path)
    check_files(path)
    assets = tokenizer_directory(path, roots)
    config = Qwen3_5TextConfig.from_pretrained(assets, local_files_only=True)
    weights = _reader(path, config)
    logging.getLogger(__name__).info("MAGI-2 text encoder %s (%s)", path.name, type(weights).__name__)
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
    token_ids, start = _tokens(tokenizer, prompt)
    del tokenizer
    return _stream(config, weights, token_ids, start, device, interrupt, progress=progress)
