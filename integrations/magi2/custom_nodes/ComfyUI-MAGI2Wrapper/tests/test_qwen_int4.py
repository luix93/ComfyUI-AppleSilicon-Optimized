"""Small CPU-only AWQ / GPTQ fixtures. No downloaded model or quantizer."""

import json
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from backend import qwen_int4, text

try:
    has_qwen = version("transformers") == text.TRANSFORMERS_VERSION
except PackageNotFoundError:
    has_qwen = False


def _pack(code, awq=False):
    """Emit little-endian 32-bit words in the producer's physical order."""
    order = [0, 2, 4, 6, 1, 3, 5, 7] if awq else range(8)
    return sum(code[:, col::8].long() * 16**i for i, col in enumerate(order)).int().contiguous()


def _fixture(method, *, v2=False, permute=False):
    awq = method == "awq"
    config = dict(quant_method=method, bits=4, group_size=8)
    if awq:
        config.update(version="gemm", zero_point=True)
    else:
        config.update(desc_act=permute, sym=not permute, checkpoint_format="gptq_v2" if v2 else "gptq")

    rng = torch.Generator().manual_seed(7)
    codes = torch.randint(0, 16, (32, 24), generator=rng)
    groups = torch.arange(32) // 8
    if permute:
        groups = groups[torch.randperm(32, generator=rng)]
    scales = torch.rand((4, 24), generator=rng).half()
    zeros = torch.randint(1, 16, (4, 24), generator=rng) if awq or permute else torch.full((4, 24), 8)
    expected = ((codes - zeros[groups]) * scales.float()[groups]).T.bfloat16()
    root = text.PREFIX
    base = root + "layers.1."
    stem = base + "mlp.gate_proj."
    tensors = {
        root + "embed_tokens.weight": torch.randn((48, 32), generator=rng).bfloat16(),
        base + "input_layernorm.weight": torch.rand(32, generator=rng),
        stem + "qweight": _pack(codes, True) if awq else _pack(codes.T).T.contiguous(),
        stem + "qzeros": _pack(zeros if awq or v2 else zeros - 1, awq),
        stem + "scales": scales,
    }
    if not awq:
        tensors[stem + "g_idx"] = groups.int()
    return config, tensors, expected


def _module():
    with torch.device("meta"):
        layer = torch.nn.Module()
        layer.input_layernorm = torch.nn.RMSNorm(32)
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_proj = torch.nn.Linear(32, 24, bias=False)
    return layer


class Int4Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, config, tensors):
        (self.root / "config.json").write_text(json.dumps({"quantization_config": config}))
        files = {}
        # Put each quantized projection's scales in a different file from its data.
        for i in range(2):
            name = f"model.safetensors-0000{i+1}-of-00002.safetensors"
            part = {k: v for k, v in tensors.items() if k.endswith((".scales", ".g_idx")) == bool(i)}
            save_file(part, self.root / name)
            files.update(dict.fromkeys(part, name))
        # Neither the vision stack nor any other text block may be touched.
        files["model.visual.missing"] = files[text.PREFIX + "layers.2.mlp.gate_proj.qweight"] = "unused.safetensors"
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))

    def test_exact_streamed_layer_and_embeddings(self):
        for method, v2, permute in [("awq", False, False), ("gptq", False, False),
                                    ("gptq", False, True), ("gptq", True, True)]:
            with self.subTest(method=method, v2=v2, permute=permute):
                config, tensors, expected = _fixture(method, v2=v2, permute=permute)
                self.write(config, tensors)
                weights = qwen_int4.Int4Weights(self.root, {"quantization_config": config})
                layer = _module()
                with patch.object(qwen_int4, "_CHUNK_ELEMENTS", 8 * 24):
                    weights.layer(1, layer, "cpu")
                torch.testing.assert_close(layer.mlp.gate_proj.weight, expected, rtol=0, atol=0)
                norm = tensors[text.PREFIX + "layers.1.input_layernorm.weight"]
                torch.testing.assert_close(layer.input_layernorm.weight, norm.bfloat16(), rtol=0, atol=0)
                ids = torch.tensor([[47, 2, 2, 5]])
                table = tensors[text.PREFIX + "embed_tokens.weight"]
                torch.testing.assert_close(weights.embeddings(ids, "cpu"), table[ids], rtol=0, atol=0)

    def test_no_act_order_can_omit_group_map(self):
        config, tensors, expected = _fixture("gptq")
        del tensors[text.PREFIX + "layers.1.mlp.gate_proj.g_idx"]
        self.write(config, tensors)
        layer = _module()
        qwen_int4.Int4Weights(self.root, object()).layer(1, layer, "cpu")
        torch.testing.assert_close(layer.mlp.gate_proj.weight, expected, rtol=0, atol=0)

    def test_symmetric_gptq_missing_format_uses_actual_midpoint(self):
        # Official Qwen3.5-27B-GPTQ-Int4 has sym=true, no format and signed
        # int32 -2004318072 (= 0x88888888), whereas GPTQ v1 uses 0x77777777.
        config, tensors, expected = _fixture("gptq")
        del config["checkpoint_format"]
        key = text.PREFIX + "layers.1.mlp.gate_proj.qzeros"
        for word in (-2004318072, 0x77777777):
            with self.subTest(word=word):
                tensors[key].fill_(word)
                self.write(config, tensors)
                layer = _module()
                qwen_int4.Int4Weights(self.root, config).layer(1, layer, "cpu")
                torch.testing.assert_close(layer.mlp.gate_proj.weight, expected, rtol=0, atol=0)

        tensors[key][0, 0] = 0
        self.write(config, tensors)
        with self.assertRaisesRegex(ValueError, "symmetric GPTQ zero points"):
            qwen_int4.Int4Weights(self.root, config).layer(1, _module(), "cpu")

    @unittest.skipUnless(has_qwen, "Requires the optional Qwen dependencies")
    def test_detect_and_stream_matches_dense_decoder(self):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        config = Qwen3_5TextConfig(
            vocab_size=48, hidden_size=32, intermediate_size=24, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
            linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * 2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                             "mrope_section": [1, 1, 1], "partial_rotary_factor": 0.25},
            attn_implementation="sdpa",
        )
        torch.manual_seed(7)
        model = Qwen3_5TextModel(config).eval().bfloat16()
        ids = torch.arange(20).unsqueeze(0)
        for method in ("awq", "gptq"):
            with self.subTest(method=method), torch.inference_mode():
                quant, tensors, gate = _fixture(method, v2=method == "gptq")
                quant.pop("checkpoint_format", None)
                model.layers[1].mlp.gate_proj.weight.copy_(gate)
                result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                               output_hidden_states=[1])
                expected = result.hidden_states[-3][0, 3:]
                plain = {text.PREFIX + k: v for k, v in model.state_dict().items()
                         if k != "layers.1.mlp.gate_proj.weight"}
                packed = {k: v for k, v in tensors.items() if ".gate_proj." in k}
                save_file(plain | packed, self.root / "model.safetensors")
                # Discovery uses full model metadata. Exercise the reader with tiny layers.
                root = {"text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64,
                                        "hidden_size": 5120}, "quantization_config": quant}
                (self.root / "config.json").write_text(json.dumps(root))
                weights = text._reader(self.root, config)
                self.assertIsInstance(weights, qwen_int4.Int4Weights)
                actual = text._stream(config, weights, ids, 3, "cpu", lambda: None, feature_layer=1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_reject_incompatible_metadata(self):
        config, tensors, _ = _fixture("awq")
        self.write(config, tensors)
        for option in (dict(bits=8), dict(version="gemv"), dict(zero_point=False), dict(group_size=0)):
            with self.subTest(option=option), self.assertRaises(ValueError):
                qwen_int4.Int4Weights(self.root, config | option)

    def test_reject_bad_packing_or_act_order(self):
        config, tensors, _ = _fixture("gptq", permute=True)
        for suffix in ("qweight", "scales", "qzeros", "g_idx"):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, suffix):
                key = text.PREFIX + "layers.1.mlp.gate_proj." + suffix
                corrupt = tensors[key][:-1] if suffix != "g_idx" else tensors[key] + 4
                self.write(config, tensors | {key: corrupt})
                qwen_int4.Int4Weights(self.root, config).layer(1, _module(), "cpu")


if __name__ == "__main__":
    unittest.main()
