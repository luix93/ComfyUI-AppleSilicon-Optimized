"""CPU checks for streaming Qwen. No downloads or complete checkpoints required."""

import json
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest.mock import Mock

import torch
from safetensors.torch import save_file

from backend import text


try:
    has_qwen = version("transformers") == text.TRANSFORMERS_VERSION
except PackageNotFoundError:
    has_qwen = False


class TextTests(unittest.TestCase):
    def test_chat_suffix(self):
        tokenizer = Mock()
        # The template originally merged the delimiter and trimmed the prompt.
        tokenizer.apply_chat_template.return_value = {"input_ids": torch.tensor([[2, 5, 6, 90, 8, 11]])}
        tokenizer.encode.side_effect = lambda value, **kw: {
            text.LABEL: [5, 6], "\n": [11], "\nTest ": [11, 42, 3],
        }[value]
        tokenizer.convert_tokens_to_ids.return_value = 8
        ids, start = text._tokens(tokenizer, "\nTest ")
        self.assertEqual(ids.tolist(), [[2, 5, 6, 11, 11, 42, 3, 8, 11]])
        self.assertEqual(start, 4)
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["add_generation_prompt"])

    def test_token_limit(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [0] * (text.MAX_PROMPT_TOKENS + 1)
        with self.assertRaisesRegex(ValueError, "16384"):
            text._tokens(tokenizer, "x" * 17000)
        tokenizer.apply_chat_template.assert_not_called()

    @unittest.skipUnless(has_qwen, "Requires MAGI-2's optional Qwen dependencies")
    def test_stream_matches_dense_and_drops_layers(self):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        config = Qwen3_5TextConfig(
            vocab_size=96, hidden_size=24, intermediate_size=32, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
            linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * 2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                             "mrope_section": [1, 1, 1], "partial_rotary_factor": 0.25},
            attn_implementation="sdpa",
        )
        torch.manual_seed(5)
        model = Qwen3_5TextModel(config).eval().bfloat16()
        ids = torch.randint(0, 96, (1, 25))
        with torch.inference_mode():
            result = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False, output_hidden_states=[1])
        expected = result.hidden_states[-3][0, 3:]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Omit unused weights. Split each active layer across two files.
            required = {text.PREFIX + k: v for k, v in model.state_dict().items()
                        if k.startswith(("embed_tokens.", "layers.0.", "layers.1."))}
            mapping = {}
            for i in range(2):
                name = f"model-{i}.safetensors"
                keys = list(required)[i::2]
                save_file({k: required[k] for k in keys}, root / name)
                mapping.update(dict.fromkeys(keys, name))
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))

            loaded = []
            weights = text._Weights(root)
            load = weights.layer

            def check_layers(i, layer, device):
                self.assertTrue(all(p.is_meta for old in loaded for p in old.parameters()))
                self.assertTrue(all(p.is_meta for p in layer.parameters()))
                load(i, layer, device)
                loaded.append(layer)

            weights.layer = check_layers
            interrupt = Mock()
            actual = text._stream(config, weights, ids, 3, "cpu", interrupt, feature_layer=1)
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            self.assertEqual(interrupt.call_count, 2)
            self.assertTrue(all(p.is_meta for old in loaded for p in old.parameters()))


if __name__ == "__main__":
    unittest.main()
