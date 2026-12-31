"""Run directly with Python; no Comfy or third-party test runner needed."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

spec = importlib.util.spec_from_file_location("attention", Path(__file__).resolve().parents[1] / "backend" / "attention.py")
attn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attn)


def reference(q, k, v, sinks, valid):
    """Explicit sink column with zero value, for small inputs only."""
    ratio = q.shape[1] // k.shape[1]
    qh = q[:valid].float().transpose(0, 1)
    kh, vh = (x[:valid].float().transpose(0, 1).repeat_interleave(ratio, 0) for x in (k, v))
    scores = (qh @ kh.transpose(1, 2)) * q.shape[-1]**-0.5
    probs = torch.cat((scores, sinks[:, None, None].expand(-1, valid, 1)), -1).softmax(-1)
    result = torch.zeros_like(q)
    result[:valid] = (probs[..., :-1] @ vh).transpose(0, 1)
    return result


class AttentionTests(unittest.TestCase):
    def check_attention(self, device, dtype):
        torch.manual_seed(19)
        for heads, kv_heads, dim in [(64, 8, 128), (2, 2, 5), (8, 1, 16)]:
            # Like QKV projections, these views have non-contiguous strides.
            t = torch.randn(19, heads + 2 * kv_heads, dim, device=device, dtype=dtype)
            t[17:] = float("nan")
            q, k, v = t.split([heads, kv_heads, kv_heads], dim=1)
            sinks = torch.linspace(-10, 15, heads, device=device)
            expected = reference(q, k, v, sinks, 17)
            atol = {torch.float32: 1e-5, torch.float16: 0.002, torch.bfloat16: 0.016}[dtype]
            with patch.object(attn, "_FUSED_ELEMENTS", 5 * dim * heads):
                out = attn.attention_with_sinks(q, k, v, sinks, 17)
            torch.testing.assert_close(out, expected, rtol=atol, atol=atol)
            self.assertTrue(out.is_contiguous())
            self.assertEqual(torch.count_nonzero(out[17:]).item(), 0)
            with patch.object(attn, "_fused", return_value=False), \
                 patch.object(attn, "_QUERY_ROWS", 35), patch.object(attn, "_KEY_ROWS", 5):
                tiled = attn.attention_with_sinks(q, k, v, sinks, 17)
            torch.testing.assert_close(tiled, expected, rtol=atol, atol=atol)

    def test_cpu(self):
        for dtype in (torch.float32, torch.bfloat16):
            self.check_attention("cpu", dtype)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        for dtype in (torch.float16, torch.bfloat16):
            self.check_attention("cuda", dtype)

    def test_sink_and_padding(self):
        q = torch.zeros(4, 2, 4)
        k = torch.zeros(4, 1, 4)
        v = torch.ones_like(k)
        sinks = torch.tensor([1000., -1000.])
        for valid in (0, 1, 4):
            expected = reference(q, k, v, sinks, valid)
            torch.testing.assert_close(attn.attention_with_sinks(q, k, v, sinks, valid), expected)
        with self.assertRaises(ValueError):
            attn.attention_with_sinks(q, k, v, sinks, 5)


if __name__ == "__main__":
    unittest.main()
