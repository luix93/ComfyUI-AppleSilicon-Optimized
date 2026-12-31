"""Fused MAGI-2 decode checks. Compare FP32 PyTorch rules including rounding."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import unpack as kernels
from backend import weights


def fixtures(shape):
    *prefix, k = shape
    q = torch.arange(torch.Size(shape).numel(), dtype=torch.int32).reshape(shape).to(torch.int8)
    s = torch.rand(prefix)
    yield "convrot_w4a4", (q, s)
    yield "int8_tensorwise", (q, s[..., None])
    # Include every finite E4M3FN scale, shuffled to exercise the tile mapping.
    fp8 = torch.randint(0, 127, (*prefix, k // 8), dtype=torch.uint8).view(torch.float8_e4m3fn)
    yield "nvfp4", (q.view(torch.uint8), fp8, torch.rand(q.shape[:-2]))
    lut = torch.arange(-8, 8, dtype=torch.float32) * 0.5
    yield "asym_w4a8_int8", (q, fp8, s, lut)


class UnpackTest(unittest.TestCase):
    def test_cpu_uses_portable(self):
        for fmt, data in fixtures((128, 256)):
            self.assertIsNone(kernels.fast_unpack(fmt, data))

    @unittest.skipUnless(torch.cuda.is_available() and kernels.triton is not None, "needs CUDA and Triton")
    def test_cuda_output_bits(self):
        if torch.cuda.get_device_capability()[0] < 8 or torch.version.hip:
            self.skipTest("requires NVIDIA Ampere or newer")
        torch.manual_seed(585)
        for shape in ((256, 256), (2, 4096, 256), (3, 512, 1024)):
            for fmt, cpu in fixtures(shape):
                with self.subTest(fmt=fmt, shape=shape):
                    data = [v.cuda() for v in cpu]
                    with patch.object(kernels, "fast_unpack", return_value=None), \
                         patch.object(weights, "fast_unpack", return_value=None, create=True):
                        ref = weights.unpack(fmt, data)
                    got = kernels.fast_unpack(fmt, data)
                    self.assertIsNotNone(got)
                    self.assertEqual(got.dtype, torch.bfloat16)
                    self.assertEqual(got.shape, ref.shape)
                    self.assertTrue(torch.equal(got.view(torch.uint16), ref.view(torch.uint16)))
                    self.assertIsNone(kernels.fast_unpack(fmt, [data[0], data[1][:-1], *data[2:]]))


if __name__ == "__main__":
    unittest.main()
