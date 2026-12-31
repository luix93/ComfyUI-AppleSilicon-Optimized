"""Precision choices must stay local to the ImageSR diffusion call."""

import pytest

from _patches import imagesr_mps as sr


def test_stock_math_scoped_across_errors():
    weight = sr.int8_linear_kernel_mps.stand_down
    attention = sr.attn_router_mps.stock_default
    a = weight.set(False)
    b = attention.set(False)
    try:

        def run(x, *, fail=False):
            assert weight.get()
            assert attention.get()
            if fail:
                raise RuntimeError("cancelled")
            return x

        assert sr._stock_math(run, 17) == 17
        with pytest.raises(RuntimeError, match="cancelled"):
            sr._stock_math(run, 17, fail=True)
        assert not weight.get() and not attention.get()
        outer = weight.set(True)
        try:
            assert sr._stock_math(run, 8) == 8
            assert weight.get() and not attention.get()
        finally:
            weight.reset(outer)
    finally:
        weight.reset(a)
        attention.reset(b)
