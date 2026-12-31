"""Small full-model checks. No external weights, ComfyUI or GPU needed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import magi2 as m
from backend.magi2_config import ModelConfig, MoEConfig
from backend.sampler import lengths
from backend.stream import StreamingTransformer
from backend.weights import BankReader, HostCache, Matrix, Swap, inspect_checkpoint, unpack, rotate


class StreamTest(unittest.TestCase):
    def test_cache(self):
        from unittest.mock import patch, Mock
        reader = Mock()
        reader.get_tensor.side_effect = lambda name: torch.full((512,512), float(name))
        cache = HostCache(2 / 1024)
        with patch("psutil.virtual_memory", return_value=Mock(available=16*1024**3)):
            one = cache.get(reader, "1")
            cache.get(reader, "2")
            cache.get(reader, "3")
            self.assertEqual(len(cache.tensors), 2)
            self.assertIs(cache.get(reader, "1"), one)
            self.assertEqual(cache.remaining, 0)
        cache = HostCache(1)
        with patch("psutil.virtual_memory", return_value=Mock(available=1024**3)):
            cache.get(reader, "1")
            self.assertTrue(cache.frozen)
            self.assertFalse(cache.tensors)

    def test_vram_cache_limits(self):
        from unittest.mock import patch, Mock
        with self.assertRaises(ValueError):
            Swap(vram_cache_gb=-1)
        self.assertEqual(HostCache(0, 8, "cpu").vram_remaining, 0)
        gib = 1024**3
        with (patch("torch.cuda.mem_get_info", return_value=(18*gib, 24*gib)),
              patch("torch.cuda.memory_reserved", return_value=4*gib),
              patch("torch.cuda.memory_allocated", return_value=3*gib),
              patch("torch.cuda.get_per_process_memory_fraction", return_value=1, create=True)):
            cache = HostCache(0, 24, "cuda")
            self.assertEqual(cache.vram_remaining, 11*gib)
            value = Mock(nbytes=gib)
            handle = Mock()
            handle.get_tensor.return_value = value
            cached = cache.get(handle, "weights")
            self.assertIs(cached, cache.get(handle, "weights"))
            self.assertEqual(cache.vram_remaining, 10*gib)
            value.to.side_effect = torch.cuda.OutOfMemoryError()
            self.assertIs(cache.get(handle, "other"), value)
            self.assertEqual(cache.vram_remaining, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cached_device_banks(self):
        from unittest.mock import Mock
        from backend.weights import _copy_stream
        handle = Mock()
        handle.keys.return_value = ["bank"]
        values = torch.randn(4, 512, 512, dtype=torch.bfloat16)
        handle.get_tensor.return_value = values
        cache = HostCache(0)
        cache.device = torch.device("cuda:0")
        cache.vram_remaining = values.nbytes
        matrix = Matrix(handle, "bank", values.shape, cache)
        self.assertTrue(matrix.parts[0].is_cuda)
        with BankReader(matrix, matrix, cache.device, True) as reader:
            self.assertIs(reader.stream, _copy_stream(cache.device))
            for i, (g, d) in enumerate(reader.batches([(0,2), (2,4)])):
                torch.testing.assert_close(g[0].cpu(), values[2*i:2*i+2])
                torch.testing.assert_close(d[0], g[0])

    def test_int8_modality_and_empty_bank(self):
        # The published INT8 files have one scale per output row.
        from unittest.mock import Mock
        handle = Mock()
        codes = torch.randint(-127, 128, (768, 256), dtype=torch.int8)
        scales = torch.rand(768, 1)
        data = {"proj.weight": codes, "proj.weight_scale": scales,
                "proj.comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise"}'))}
        handle.keys.return_value = data.keys()
        handle.get_tensor.side_effect = data.__getitem__
        matrix = Matrix(handle, "proj.weight", codes.shape)
        torch.testing.assert_close(matrix.materialize(512, 768, "cpu"),
                                   (codes[512:].float() * scales[512:]).bfloat16())
        with BankReader(matrix, matrix, "cpu", True) as reader:
            self.assertEqual(list(reader.batches([])), [])

    def test_schedule(self):
        self.assertEqual(lengths(5, 12.5), (17, 224))
        self.assertEqual(lengths(10, 25), (63, 431))

    def test_packing(self):
        x = torch.randn(4, 512)
        torch.testing.assert_close(x, rotate(rotate(x)), atol=3e-6, rtol=2e-6)
        payload = torch.tensor([[-15, 103]], dtype=torch.int8)
        out = unpack('convrot_w4a4', [payload, torch.tensor([2.])])
        self.assertEqual(out.tolist(), [[2, -2, 14, 12]])
        code = torch.full((2,128,32), 0x2a, dtype=torch.uint8)
        scale = torch.ones(2,128,4).to(torch.float8_e4m3fn)
        nv = unpack("nvfp4",[code, scale, torch.tensor([1.,2.])])
        self.assertEqual(nv[1,0,:4].tolist(), [2.,-2.,2.,-2.])
        code = torch.full((2,128,32), 0x31, dtype=torch.int8)
        w4 = unpack("asym_w4a8_int8",[code,scale,torch.ones(2,128),torch.arange(16).float()])
        self.assertEqual(w4[1,0,:4].tolist(), [1.,3.,1.,3.])

    @torch.inference_mode()
    def test_forward(self):
        torch.manual_seed(55)
        cfg = ModelConfig(num_layers=2, hidden_size=64, head_dim=16,
                          num_heads_q=4, num_heads_kv=2, text_in_channels=32,
                          intermediate_size=128, mm_layers=[0],
                          moe_config=MoEConfig(num_experts=5, top_k=2, num_heads=2,
                                              moe_layers=[1], expert_intermediate_size=32,
                                              shared_expert_intermediate_size=128,
                                              modality_specific_expert_intermediate_size=96))
        model = m.Magi2Transformer(cfg).eval()
        for name, v in model.named_parameters():
            if 'norm' not in name:
                v.normal_(0, .04)
        data = model.state_dict()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            index = {}
            for i in range(-1, 2):
                keep = {k:v for k,v in data.items() if k.startswith(
                    ('pre_adapter.', 'post_adapter.') if i == -1 else f'block.layers.{i}.')}
                file = f'weights-{i+1}.safetensors'
                save_file(keep, root / file)
                index.update(dict.fromkeys(keep, file))
            (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': index}))
            steps = []
            swap = Swap(3, 5, False, False)
            streamed = StreamingTransformer(root, swap, 'cpu', lambda:steps.append(1), lambda:None, cfg)
            n = 21
            mods = torch.tensor([0,2,1]*7)
            args = (torch.randn(n,64),torch.randn(7,32),torch.ones(n,10),
                    mods,torch.randn(n,16),n)
            reference = model(*args)
            got = streamed(*args)
            self.assertEqual(len(steps), 2)
            torch.testing.assert_close(got, reference, rtol=.025, atol=.02)
            (root/file).unlink()
            with self.assertRaises(FileNotFoundError):
                inspect_checkpoint(root, 2)

    @torch.inference_mode()
    def test_int8_convrot_forward_parity(self):
        """Verify INT8 ConvRot end-to-end streaming (pre-rotated MLP, upfront head routing, grouped_mm_int8, swiglu7_rotate)."""
        torch.manual_seed(77)
        cfg = ModelConfig(
            num_layers=2, hidden_size=256, head_dim=64,
            num_heads_q=4, num_heads_kv=2, text_in_channels=32,
            intermediate_size=256, mm_layers=[0],
            moe_config=MoEConfig(
                num_experts=4, top_k=2, num_heads=1, moe_layers=[1],
                expert_intermediate_size=256,
                shared_expert_intermediate_size=256,
                modality_specific_expert_intermediate_size=256,
            ),
        )
        model = m.Magi2Transformer(cfg).eval()
        for name, v in model.named_parameters():
            if "norm" not in name:
                v.normal_(0, 0.04)

        def quantize_convrot_int8(w):
            # Store W_rot = W @ H in int8 with per-row FP32 scales and replace model param with exact dequantized W.
            w_rot = rotate(w.float())
            scale = (w_rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
            q = (w_rot / scale).round().clamp(-127, 127).to(torch.int8)
            deq = rotate((q.float() * scale).bfloat16().float()).bfloat16()
            return q, scale, deq

        meta_bytes = torch.tensor(list(b'{"format":"int8_tensorwise","convrot_groupsize":256}'), dtype=torch.uint8)
        meta_bank = torch.tensor(
            list(b'{"format":"int8_tensorwise","convrot_groupsize":256,"num_experts":4}'),
            dtype=torch.uint8,
        )
        raw = model.state_dict()
        stored = {}
        for k, v in raw.items():
            if k.startswith(("pre_adapter.", "post_adapter.")) or v.dtype != torch.bfloat16:
                stored[k] = v
                continue
            q, s, deq = quantize_convrot_int8(v)
            raw[k].copy_(deq)
            if k.endswith(("W_gate_up", "W_down")):
                stored[k + ".weight"] = q
                stored[k + ".weight_scale"] = s
                stored[k + ".comfy_quant"] = meta_bank.clone()
            else:
                prefix = k.removesuffix(".weight")
                stored[k] = q
                stored[prefix + ".weight_scale"] = s
                stored[prefix + ".comfy_quant"] = meta_bytes.clone()

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            index = {}
            for i in range(-1, 2):
                keep = {k: v for k, v in stored.items() if k.startswith(
                    ("pre_adapter.", "post_adapter.") if i == -1 else f"block.layers.{i}.")}
                file = f"weights-{i+1}.safetensors"
                save_file(keep, root / file)
                index.update(dict.fromkeys(keep, file))
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            swap = Swap(2, 7, False, True)
            streamed = StreamingTransformer(root, swap, "cpu", lambda: None, lambda: None, cfg)
            n = 15
            mods = torch.tensor([0, 2, 1] * 5)
            args = (torch.randn(n, 64), torch.randn(5, 32), torch.ones(n, 10),
                    mods, torch.randn(n, 16), n)
            reference = model(*args)
            got = streamed(*args)
            streamed.close()
            # Compare against dense unrotated reference (BF16 rotation rounding accumulates across 2 layers).
            rel = (got - reference).norm() / reference.norm()
            self.assertLess(float(rel), 0.015)
            torch.testing.assert_close(got, reference, rtol=0.05, atol=0.05)
            # Fast and portable paths must agree closely on CPU.
            portable = StreamingTransformer(root, Swap(2, 7, False, False), "cpu", lambda: None, lambda: None, cfg)
            got_portable = portable(*args)
            portable.close()
            torch.testing.assert_close(got, got_portable, rtol=0, atol=0)

    @torch.inference_mode()
    def test_low_vram_and_non_int8_keep_one_head_path(self):
        from unittest.mock import Mock, patch
        from backend import stream

        torch.manual_seed(31)
        moe = m.MultiHeadMoE(512, MoEConfig(num_experts=4, top_k=2, num_heads=2, expert_intermediate_size=256))
        moe.router.weight.normal_(0, 0.05)
        moe.router.expert_bias.zero_()
        E, H, d, f = moe.num_experts, moe.num_heads, moe.d_head, moe.d_expert
        qg = torch.randint(-127, 128, (H * E, 2 * f, d), dtype=torch.int8)
        sg = torch.rand(H * E, 2 * f, 1) * 0.01
        qd = torch.randint(-127, 128, (H * E, d, f), dtype=torch.int8)
        sd = torch.rand(H * E, d, 1) * 0.01
        meta = torch.tensor(
            list(f'{{"format":"int8_tensorwise","convrot_groupsize":256,"num_experts":{H*E}}}'.encode()),
            dtype=torch.uint8,
        )
        data = {
            "g.weight": qg, "g.weight_scale": sg, "g.comfy_quant": meta.clone(),
            "d.weight": qd, "d.weight_scale": sd, "d.comfy_quant": meta.clone(),
        }
        handle = Mock()
        handle.keys.return_value = data.keys()
        handle.get_tensor.side_effect = data.__getitem__
        moe.source_W_gate_up = Matrix(handle, "g", qg.shape)
        moe.source_W_down = Matrix(handle, "d", qd.shape)

        x = torch.randn(13, 512, dtype=torch.bfloat16)
        opts = Swap(2, 5, False, True)
        # Compare low-VRAM one-head path vs high-VRAM INT8 path directly.
        with BankReader(moe.source_W_gate_up, moe.source_W_down, "cpu", False) as reader:
            routing = moe.router.weight.view(H, E, d)
            bias = moe.router.expert_bias.view(H, E)
            low_out = stream._heads(
                moe, opts, lambda: None, reader, x.clone().view(13, H, d),
                torch.empty(13, H, d, dtype=x.dtype), routing, bias,
            )
            high_out = stream._heads_int8_high_vram(
                moe, opts, lambda: None, reader, x.clone().view(13, H, d),
                torch.empty(13, H, d, dtype=x.dtype), routing, bias,
            )
        torch.testing.assert_close(high_out, low_out, rtol=0, atol=0)

        # Verify dispatch gating: 5 GiB / 8 GiB cap stays on _heads; non-INT8 stays on _heads even at 80 GiB.
        with (patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda self: True)),
              patch.object(stream, "BankReader") as br,
              patch.object(stream, "_heads", return_value=x) as low_fn,
              patch.object(stream, "_heads_int8_high_vram", return_value=x) as high_fn):
            br.return_value.__enter__.return_value = Mock()
            with patch.object(stream, "_cuda_headroom", return_value=5 * 1024**3):
                stream._experts(moe, x, opts, lambda: None)
            self.assertEqual(low_fn.call_count, 1)
            self.assertEqual(high_fn.call_count, 0)

            with patch.object(stream, "_cuda_headroom", return_value=8 * 1024**3):
                stream._experts(moe, x, opts, lambda: None)
            self.assertEqual(low_fn.call_count, 2)
            self.assertEqual(high_fn.call_count, 0)

            with patch.object(stream, "_cuda_headroom", return_value=20 * 1024**3):
                stream._experts(moe, x, opts, lambda: None)
            self.assertEqual(high_fn.call_count, 1)

            moe.source_W_gate_up.fmt = "nvfp4"
            with patch.object(stream, "_cuda_headroom", return_value=80 * 1024**3):
                stream._experts(moe, x, opts, lambda: None)
            self.assertEqual(low_fn.call_count, 3)
            self.assertEqual(high_fn.call_count, 1)


if __name__ == "__main__":
    unittest.main()
