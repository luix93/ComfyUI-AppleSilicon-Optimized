"""Unweighted torch.bincount on MPS through the CPU.

PyTorch's MPS bincount costs about 4.4 microseconds per element (2.14.1 and
2.15.0): 27 s for 6.3 million indices, where the CPU takes 8 ms. Trellis 2 /
Pixal3D call it on every voxel batch index (the shape decode spent 81 of 88 s
there), and the mesh post-processing nodes call it on faces and vertices.

Unweighted counts are integers, so computing them on the CPU and moving the
[bins] result back is exact. Weighted calls keep PyTorch's path (a float sum's
order could differ).

Kill switch: ASFP8_BINCOUNT_CPU=0.
"""
import functools
import os

import torch

TAG = "[AppleSilicon-Optimized/bincount]"
_installed = False
_calls = 0


def install():
    global _installed
    if _installed or os.environ.get("ASFP8_BINCOUNT_CPU", "1") != "1":
        return
    if not torch.backends.mps.is_available():
        return
    original = torch.bincount
    original_method = torch.Tensor.bincount

    def _cpu(fn, input, weights, minlength):
        global _calls
        _calls += 1
        return fn(input.cpu(), minlength=minlength).to(input.device)

    @functools.wraps(original)
    def bincount(input, weights=None, minlength=0):
        if weights is None and type(input) is torch.Tensor and input.device.type == "mps":
            return _cpu(original, input, weights, minlength)
        return original(input, weights=weights, minlength=minlength)

    @functools.wraps(original_method)
    def bincount_method(self, weights=None, minlength=0):
        if weights is None and type(self) is torch.Tensor and self.device.type == "mps":
            return _cpu(original, self, weights, minlength)
        return original_method(self, weights=weights, minlength=minlength)

    torch.bincount = bincount
    torch.Tensor.bincount = bincount_method
    _installed = True
    print(f"{TAG} unweighted MPS bincount computed on the CPU (exact; MPS is ~4 us/element).")
