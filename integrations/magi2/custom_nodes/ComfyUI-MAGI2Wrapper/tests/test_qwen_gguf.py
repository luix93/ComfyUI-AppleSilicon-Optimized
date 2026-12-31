"""Small, offline checks for the Qwen3.5 GGUF reader and streaming path."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from backend import qwen_gguf, text

try:
    import gguf
except ImportError:
    gguf = None

try:
    import transformers
except ImportError:
    transformers = None


def _ggml_tensor(name, weight, config):
    """Simulate llama.cpp's forward conversion using explicit V-head indices."""
    w = weight.detach().float()
    if name.endswith("norm.weight") and name != "ssm_norm.weight":
        w = w + 1
    if name == "ssm_a":
        w = -w.exp()

    keys, values = config.linear_num_key_heads, config.linear_num_value_heads
    ratio = values // keys
    order = [k * ratio + v for v in range(ratio) for k in range(keys)]
    width = config.linear_value_head_dim
    channels = [v * width + d for v in order for d in range(width)]
    if name in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"):
        w = w[order]
    elif name in ("ssm_conv1d.weight", "attn_qkv.weight"):
        qk = 2 * keys * config.linear_key_head_dim
        w = w[list(range(qk)) + [qk + c for c in channels]]
        if name == "ssm_conv1d.weight":
            w = w.squeeze(1)
    elif name == "attn_gate.weight":
        w = w[channels]
    elif name == "ssm_out.weight":
        w = w[:, channels]
    return w.contiguous().numpy()


def _write(path, model, merged):
    writer = gguf.GGUFWriter(path, "qwen35")
    q8 = gguf.GGMLQuantizationType.Q8_0
    embedding = gguf.quantize(model.embed_tokens.weight.detach().float().numpy(), q8)
    writer.add_tensor("token_embd.weight", embedding, raw_dtype=q8)
    with torch.no_grad():
        model.embed_tokens.weight.copy_(torch.from_numpy(gguf.dequantize(embedding, q8)))

    for i, layer in enumerate(model.layers[:2]):
        tensors = {qwen_gguf._NAMES[k]: _ggml_tensor(qwen_gguf._NAMES[k], v, model.config)
                   for k, v in layer.state_dict().items()}
        if merged and i == 0:
            tensors["attn_qkv_gate.weight"] = np.concatenate(
                [tensors.pop("attn_qkv.weight"), tensors.pop("attn_gate.weight")])
            tensors["ssm_beta_alpha.weight"] = np.concatenate(
                [tensors.pop("ssm_beta.weight"), tensors.pop("ssm_alpha.weight")])
        for name, array in tensors.items():
            writer.add_tensor(f"blk.{i}.{name}", array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@unittest.skipUnless(gguf, "Requires gguf")
class QwenGGUFTest(unittest.TestCase):
    def test_weight_index_keeps_tensor_offsets_and_other_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "words.gguf"
            w = gguf.GGUFWriter(path, "qwen35")
            w.add_token_list(["rain", "夜", " a", "", "⚔"])
            w.add_token_scores([-1.0, -0.5, 0.0, 0.2, 0.5])
            w.add_token_types([1, 1, 1, 1, 1])
            w.add_token_merges(["r ai", "rai n"])
            w.add_array("control.values", [1, 4, 5])
            w.add_tensor("blk.0.test", np.arange(64, dtype=np.float32).reshape(4, 16))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            before = gguf.GGUFReader(path, mode="r")
            after = qwen_gguf._tensor_reader(gguf)(path, mode="r")
            self.assertEqual(after.get_field("general.architecture").contents(), "qwen35")
            self.assertEqual(after.get_field("control.values").contents(), [1, 4, 5])
            self.assertEqual(before.data_offset, after.data_offset)
            self.assertEqual(before.tensors[0].data_offset, after.tensors[0].data_offset)
            np.testing.assert_array_equal(before.tensors[0].data, after.tensors[0].data)

    def test_weight_index_rejects_bad_token_length(self):
        cls = qwen_gguf._tensor_reader(gguf)
        if cls is gguf.GGUFReader:
            self.skipTest("GGUF reader shortcut unavailable")
        import struct

        obj = object.__new__(cls)
        kind = gguf.GGUFValueType
        key = b"tokenizer.ggml.tokens"
        buf = struct.pack("<Q", len(key)) + key + struct.pack("<I", kind.ARRAY)
        for payload in (b"", struct.pack("<IQ", kind.STRING, 4),
                        struct.pack("<IQQ", kind.STRING, 1, 500),
                        struct.pack("<IQ", kind.FLOAT32, 99)):
            obj.data = np.frombuffer(buf + payload, dtype=np.uint8)
            with self.assertRaises(ValueError):
                obj._get_field_parts(len(buf), kind.ARRAY)

    def test_layer_read_bounds(self):
        def part(n, kind="Q4_K"):
            return SimpleNamespace(
                shape=(3, 5), tensor_type=SimpleNamespace(name=kind), data_offset=34391,
                n_bytes=n, data=SimpleNamespace(nbytes=n, flags=SimpleNamespace(c_contiguous=True)),
            )
        mib = 1024**2
        values = {"blk.0.a": part(200*mib), "blk.0.b": part(200*mib),
                  "blk.0.c": part(mib), "blk.0.d": part(mib-1), "blk.0.e": part(mib, "F32"),
                  "blk.1.c": part(4*mib)}
        spans = qwen_gguf._stage_ranges(values, 0)
        self.assertEqual([x[0] for x in spans], ["blk.0.a", "blk.0.c"])
        self.assertLessEqual(sum(span[-1] for span in spans), 320*mib)
        for name, pos, pad, n in spans:
            self.assertEqual(pos + pad, values[name].data_offset)
            self.assertEqual(n - pad, values[name].n_bytes)

    def test_reader_cancellation_is_prompt_local(self):
        weights = object.__new__(qwen_gguf.GGUFWeights)
        weights.path = Path("unused")
        seen = []

        def schedule(obj, i, device, pool, stop):
            seen.append((i, stop))
            return {}, [pool.submit(lambda: 1)]

        with (
            patch("backend.apple_memory.vm_stats", return_value=(40 * 1024**3, 0, 0)),
            patch.object(torch.mps, "_host_alias_storage", create=True),
            patch.object(torch.mps, "compile_shader", create=True),
            patch.object(torch.mps, "synchronize"),
            patch.object(qwen_gguf, "_queue_layer", schedule),
            patch.object(weights, "layer") as call,
        ):
            with self.assertRaises(InterruptedError), weights.layer_reader("mps", 3) as read:
                read(0, None, "mps")
                raise InterruptedError
            call.assert_called_once_with(0, None, "mps", staged={})
            self.assertEqual([i for i, stop in seen], [0, 1])
            self.assertTrue(all(stop.is_set() for i, stop in seen))
            with weights.layer_reader("cpu", 3) as read:
                self.assertIs(read, call)

    def compare_blocks(self, device):
        rng = np.random.default_rng(42)
        for name in sorted(qwen_gguf._FAST):
            qtype = gguf.GGMLQuantizationType[name]
            _, size = gguf.GGML_QUANT_SIZES[qtype]
            raw = rng.integers(0, 256, (33, size), dtype=np.uint8)
            # Finite FP16 scales. The remaining bytes exercise every bit plane.
            if name == "Q6_K":
                raw[:, -2:] = [31, 29]
            else:
                raw[:, :2] = [127, 48]
                if name != "Q8_0":
                    raw[:, 2:4] = [101, 34]
            expected = gguf.dequantize(raw, qtype)
            actual = qwen_gguf._unpack(torch.from_numpy(raw).to(device), name)
            torch.testing.assert_close(actual.cpu(), torch.from_numpy(expected), rtol=0, atol=0)

    def test_packed_cpu(self):
        self.compare_blocks("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_packed_cuda(self):
        self.compare_blocks("cuda")

    @unittest.skipUnless(transformers and transformers.__version__ == text.TRANSFORMERS_VERSION,
                         "Requires MAGI-2's Qwen dependencies")
    def test_matches_hf_with_split_and_merged_projections(self):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        config = Qwen3_5TextConfig(
            vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=8,
            linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * 2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                             "mrope_section": [1, 1, 1], "partial_rotary_factor": 0.25},
            attn_implementation="sdpa",
        )
        for merged in (False, True):
            with self.subTest(merged=merged), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(167)
                model = Qwen3_5TextModel(config).eval().requires_grad_(False).bfloat16()
                model.layers[0].linear_attn.dt_bias.normal_(std=0.1)
                model.layers[0].linear_attn.norm.weight.uniform_(0.7, 1.1)
                model.layers[1].self_attn.q_norm.weight.normal_(std=0.1)
                path = Path(tmp) / "qwen.gguf"
                _write(path, model, merged)
                loader = qwen_gguf.GGUFWeights(path, config)
                ids = torch.tensor([[10, 4, 33, 88, 4, 41, 74, 30, 42, 0]])
                # Read only requested token rows and decoder blocks 0 and 1.
                expected = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 use_cache=False, output_hidden_states=[1]).hidden_states[-3][0, 3:]
                with patch.object(qwen_gguf, "_CHUNK_ELEMENTS", 512):
                    actual = text._stream(config, loader, ids, 3, "cpu", lambda: None, feature_layer=1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                del loader


if __name__ == "__main__":
    unittest.main()
