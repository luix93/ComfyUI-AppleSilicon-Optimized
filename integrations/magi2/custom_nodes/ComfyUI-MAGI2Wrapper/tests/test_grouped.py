import unittest

import torch
import torch.nn.functional as F

from backend import grouped


class GroupedTest(unittest.TestCase):
    def compare(self, device, dtype, n, k, counts, *, fast=True):
        x = torch.randn((sum(counts), k), device=device, dtype=dtype)
        w = torch.empty((len(counts), n, k), device=device, dtype=dtype).normal_(std=k**-0.5)
        # Check against an FP32 reference. cuBLAS may use a reduced BF16
        # reduction for long inputs, where even a correct FP32 accumulator
        # will produce different low bits.
        expected = torch.cat([F.linear(a.float(), b.float()) for a, b in zip(x.split(counts), w)])
        result = grouped.grouped_mm(x, w, counts, fast=fast)
        self.assertEqual(result.shape, (len(x), n))
        self.assertEqual(result.dtype, dtype)
        if dtype == torch.bfloat16 and result.numel():
            relative = (result.float() - expected).norm() / expected.norm()
            self.assertLess(float(relative), 0.003)
            torch.testing.assert_close(result.float(), expected, rtol=0.005, atol=0.001)
        else:
            torch.testing.assert_close(result.float(), expected)

    def test_portable(self):
        for fast in [False, True]:
            self.compare("cpu", torch.float32, 13, 19, [3, 0, 7, 0, 2], fast=fast)
            self.compare("cpu", torch.bfloat16, 128, 64, [0, 0, 0], fast=fast)

    def test_bad_counts(self):
        for counts in ([1, 2], [1], [-1, 3]):
            with self.assertRaises(ValueError):
                grouped.grouped_mm(torch.zeros(2, 4), torch.zeros(2, 5, 4), counts)

    def test_strided_input(self):
        x = torch.randn(4, 3).T
        w = torch.randn(3, 4, 5).transpose(1, 2)
        actual = grouped.grouped_mm(x, w, [1, 0, 2])
        torch.testing.assert_close(actual, torch.cat([x[:1] @ w[0].T, x[1:] @ w[2].T]))

    def check_swiglu(self, device):
        x = torch.linspace(-12, 12, 3 * 410, device=device, dtype=torch.bfloat16).reshape(3, 410)
        g, u = x.float().chunk(2, -1)
        g = g.clamp(max=7)
        ref = (g * torch.sigmoid(1.702 * g) * (u.clamp(-7, 7) + 1)).bfloat16()
        torch.testing.assert_close(grouped.swiglu7(x, fast=False), ref, rtol=0, atol=0)
        # A different FP32 sigmoid implementation can round to a neighboring BF16.
        torch.testing.assert_close(grouped.swiglu7(x), ref, rtol=0.008, atol=1e-8)

    def check_chain(self, device):
        counts = [2, 0, 61, 8]
        groups = grouped.prepare_groups(counts)
        x = torch.randn(sum(counts), 128, device=device, dtype=torch.bfloat16)
        gw = torch.randn(4, 512, 128, device=device, dtype=x.dtype) * 0.1
        dw = torch.randn(4, 128, 256, device=device, dtype=x.dtype) * 0.1
        pair = grouped.grouped_mm(x, gw, groups)
        table = groups.table
        hidden = grouped.swiglu7(pair)
        out = grouped.grouped_mm(hidden, dw, groups)
        self.assertIs(groups.table, table)
        if device == "cpu":
            self.assertIsNone(table)
        elif grouped.triton is not None and torch.cuda.get_device_capability()[0] >= 8:
            self.assertIsNotNone(table)
            self.assertFalse(grouped._failed_swiglu)
        torch.testing.assert_close(out, grouped.grouped_mm(hidden, dw, counts), rtol=0, atol=0)

    def test_swiglu_portable(self):
        self.check_swiglu("cpu")
        self.check_chain("cpu")
        with self.assertRaises(ValueError):
            grouped.swiglu7(torch.empty(2, 3))

    def check_int8(self, device, n, k, counts):
        torch.manual_seed(17)
        x = torch.randn((sum(counts), k), device=device, dtype=torch.bfloat16)
        q = torch.randint(-127, 128, (len(counts), n, k), device=device, dtype=torch.int8)
        scale = torch.rand((len(counts), n, 1), device=device, dtype=torch.float32) * (k**-0.5)
        w_ref = (q.float() * scale).bfloat16()
        expected = torch.cat([F.linear(a.float(), b.float()) for a, b in zip(x.split(counts), w_ref)])
        groups = grouped.prepare_groups(counts)
        for s in (scale, scale.squeeze(-1)):
            result = grouped.grouped_mm_int8(x, q, s, groups)
            self.assertEqual(result.shape, (len(x), n))
            self.assertEqual(result.dtype, torch.bfloat16)
            if result.numel():
                relative = (result.float() - expected).norm() / expected.norm()
                self.assertLess(float(relative), 0.003)
                # The packed kernel scales the dot product before rounding.
                # Compare individual elements to that formulation, and compare
                # aggregate error above to the original BF16 weight path.
                reference = expected
                if grouped.can_use_int8_grouped_mm(x.device, (q, s)):
                    reference = torch.cat([
                        F.linear(a.float(), b.float()) * row_scale.T
                        for a, b, row_scale in zip(x.split(counts), q, scale)
                    ])
                torch.testing.assert_close(result.float(), reference, rtol=0.005, atol=0.002)

    def check_swiglu_rotate(self, device):
        from backend.weights import rotate
        torch.manual_seed(23)
        for d in (256, 512, 2048):
            pair = torch.randn((19, 2 * d), device=device, dtype=torch.bfloat16) * 3.0
            ref = rotate(grouped.swiglu7(pair, fast=False))
            got = grouped.swiglu7_rotate(pair)
            self.assertEqual(got.shape, (19, d))
            self.assertEqual(got.dtype, torch.bfloat16)
            torch.testing.assert_close(got.float(), ref.float(), rtol=0.008, atol=0.01)
        # Non-256-aligned width falls back to separate swiglu7 + rotate when divisible by 256.
        with self.assertRaises(ValueError):
            grouped.swiglu7_rotate(torch.empty(2, 3, device=device, dtype=torch.bfloat16))

    def test_int8_and_swiglu_rotate_portable(self):
        self.check_int8("cpu", 128, 64, [3, 0, 7, 2])
        self.check_int8("cpu", 128, 64, [0, 0])
        self.check_swiglu_rotate("cpu")
        with self.assertRaises(ValueError):
            grouped.grouped_mm_int8(
                torch.zeros(2, 64, dtype=torch.bfloat16),
                torch.zeros(2, 128, 64, dtype=torch.bfloat16),
                torch.ones(2, 128, 1),
                [1, 1],
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_swiglu_cuda(self):
        self.check_swiglu("cuda")
        self.check_swiglu_rotate("cuda")
        self.check_chain("cuda")
        if grouped.triton is not None and torch.cuda.get_device_capability()[0] >= 8:
            self.assertFalse(grouped._failed_swiglu_rot)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        for n, k in [(4096, 512), (512, 2048)]:
            for counts in ([1, 0, 7, 33, 0], [1, 0, 99, 253, 2], [0, 1581, 1, 0]):
                self.compare("cuda", torch.bfloat16, n, k, counts)
                self.check_int8("cuda", n, k, counts)
        if grouped.triton is not None and torch.cuda.get_device_capability()[0] >= 8:
            self.assertFalse(grouped._failed_devices)
            self.assertFalse(grouped._failed_int8_devices)


if __name__ == "__main__":
    unittest.main()
