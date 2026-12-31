"""Layer-streamed Qwen FP8 checks using synthetic local safetensors."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from backend.qwen_packed import PackedWeights
from backend.text import PREFIX


QUANT = {"quant_method": "fp8", "weight_block_size": [128, 128]}
WEIGHT = PREFIX + "layers.0.weight"


class PackedWeightsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.config = {"quantization_config": QUANT}
        (self.path / "config.json").write_text(json.dumps(self.config))

    def test_fp8_layer_split_between_shards(self):
        ids = torch.tensor([[2, 1, 2]])
        embeddings = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
        weight = torch.randn(256, 384, generator=torch.Generator().manual_seed(7)).to(torch.float8_e4m3fn)
        scale = torch.tensor([[0.1, 0.6, 1.03], [2.4, 3.8, 0.06]], dtype=torch.bfloat16)
        bias = torch.arange(256, dtype=torch.float32)
        files = {
            "model.safetensors-00001-of-00002.safetensors": {
                PREFIX + "embed_tokens.weight": embeddings,
                WEIGHT: weight,
            },
            "model.safetensors-00002-of-00002.safetensors": {
                PREFIX + "layers.0.bias": bias,
                WEIGHT + "_scale_inv": scale,
            },
        }
        mapping = {PREFIX + "layers.1.weight": "unused.safetensors"}
        for filename, tensors in files.items():
            save_file(tensors, self.path / filename)
            mapping.update(dict.fromkeys(tensors, filename))
        (self.path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))

        # A text-only config lacks the top-level quantization settings.
        source = PackedWeights(self.path, SimpleNamespace())
        torch.testing.assert_close(source.embeddings(ids, "cpu"), embeddings[ids])
        layer = torch.nn.Linear(384, 256, device="meta")
        source.layer(0, layer, "cpu")
        expanded = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        expected = (weight.float() * expanded.float()).bfloat16()
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(layer.bias, bias.bfloat16(), rtol=0, atol=0)

    def test_single_file_and_unquantized_matrix(self):
        weight = torch.arange(48, dtype=torch.bfloat16).reshape(6, 8)
        save_file({WEIGHT: weight}, self.path / "model.safetensors")
        layer = torch.nn.Linear(8, 6, bias=False, device="meta")
        PackedWeights(self.path, QUANT).layer(0, layer, "cpu")
        torch.testing.assert_close(layer.weight, weight)

    def test_malformed_fp8_does_not_silently_load(self):
        weight = torch.zeros(256, 128, dtype=torch.float8_e4m3fn)
        layer = torch.nn.Linear(128, 256, bias=False, device="meta")
        for extras in ({}, {WEIGHT + "_scale_inv": torch.ones(1, 2)}):
            save_file({WEIGHT: weight, **extras}, self.path / "model.safetensors")
            with self.assertRaisesRegex(ValueError, "weight_scale_inv"):
                PackedWeights(self.path, self.config).layer(0, layer, "cpu")
            self.assertTrue(layer.weight.is_meta)
        with self.assertRaisesRegex(ValueError, "128x128"):
            PackedWeights(self.path, {**QUANT, "weight_block_size": [64, 128]})


if __name__ == "__main__":
    unittest.main()
