"""Safety boundary for large ComfyUI subquadratic score tiles, without allocating them."""

from types import SimpleNamespace
import inspect
import pytest
import torch

from _patches import attn_router_mps as patch


def tensors(heads=56, queries=4096, keys=30720, backend="mps"):
    return (
        SimpleNamespace(shape=(heads, queries, 128), device=torch.device(backend)),
        SimpleNamespace(shape=(heads, 128, keys)),
        object(),
    )


@pytest.mark.parametrize(
    "heads,queries,keys,rows,kv,minimum,expected",
    [
        (56, 4096, 30720, 4096, 30720, None, 2048),
        (56, 30720, 30720, 4096, 30720, None, 2048),
        (56, 4224, 19200, 4096, 19200, None, 2048),
        (56, 4096, 18432, 4096, 18432, None, 4096),
        (56, 4096, 30720, 2048, 30720, None, 2048),
        (56, 2048, 30720, 4096, 30720, None, 4096),
        (56, 4096, 30720, 4096, 8192, None, 4096),
        (56, 4096, 30720, 4096, None, 8192, 4096),
        (56, 4096, 30720, 4096, None, 30720, 2048),
        (56, 4096, 30720, 4096, None, None, 4096),
        (112, 8192, 30720, 4096, 30720, None, 1024),
        (64, 4096, 16384, 4096, 16384, None, 2048),  # exactly 2**32
        (64, 4096, 16383, 4096, 16383, None, 4096),
        (80, 9999, 65000, 3584, 65000, None, 512),
        (64, 1, 200000, 4096, 200000, None, 4096),
        (4, 0, 0, 100, 0, None, 100),
    ],
)
def test_rows(heads, queries, keys, rows, kv, minimum, expected):
    q, k, _ = tensors(heads, queries, keys)
    assert patch._mps_query_rows(q, k, rows, kv, minimum) == expected


def modules():
    def original(
        query,
        key_t,
        value,
        query_chunk_size=1024,
        kv_chunk_size=None,
        kv_chunk_size_min=None,
        use_checkpoint=True,
        upcast_attention=False,
        mask=None,
        **kwargs,
    ):
        return (
            query,
            key_t,
            value,
            query_chunk_size,
            kv_chunk_size,
            kv_chunk_size_min,
            use_checkpoint,
            upcast_attention,
            mask,
            kwargs,
        )

    return (
        SimpleNamespace(efficient_dot_product_attention=original),
        SimpleNamespace(efficient_dot_product_attention=original),
        original,
    )


def test_scoped_chunking_preserves_call_surface(monkeypatch):
    monkeypatch.delenv("ASFP8_SUBQUAD_GUARD", raising=False)
    a, s, raw = modules()
    assert patch._guard_subquad(a, s)
    fn = a.efficient_dot_product_attention
    assert fn is s.efficient_dot_product_attention
    assert fn.__wrapped__ is raw and inspect.signature(fn) == inspect.signature(raw)
    assert not patch._guard_subquad(a, s) and fn is a.efficient_dot_product_attention
    q, k, v = tensors()
    mask = object()
    want = raw(q, k, v, 2048, 30720, None, False, True, mask, extra=7)
    assert fn(q, k, v, 4096, 30720, None, False, True, mask, extra=7) == want
    assert (
        fn(
            query=q,
            key_t=k,
            value=v,
            query_chunk_size=4096,
            kv_chunk_size=30720,
            use_checkpoint=False,
            upcast_attention=True,
            mask=mask,
            extra=7,
        )
        == want
    )
    assert fn(q, k, v) == raw(q, k, v)


@pytest.mark.parametrize("backend", ["cpu", "cuda", "meta"])
def test_other_devices_unchanged(monkeypatch, backend):
    monkeypatch.setenv("ASFP8_SUBQUAD_GUARD", "1")
    a, s, raw = modules()
    assert patch._guard_subquad(a, s)
    inp = (*tensors(backend=backend), 4096, 30720)
    assert a.efficient_dot_product_attention(*inp) == raw(*inp)


def test_disabled_and_unknown_helpers(monkeypatch):
    a, s, raw = modules()
    monkeypatch.setenv("ASFP8_SUBQUAD_GUARD", "0")
    assert not patch._guard_subquad(a, s)
    assert a.efficient_dot_product_attention is s.efficient_dot_product_attention is raw
    monkeypatch.delenv("ASFP8_SUBQUAD_GUARD")
    a.efficient_dot_product_attention = lambda *args: args
    assert not patch._guard_subquad(a, s)
    assert s.efficient_dot_product_attention is raw
    s.efficient_dot_product_attention = a.efficient_dot_product_attention
    assert not patch._guard_subquad(a, s)
    assert not patch._guard_subquad(SimpleNamespace(), SimpleNamespace())


def test_unrepresentable_single_row_is_rejected():
    q, k, _ = tensors(65536, 1, 65536)
    with pytest.raises(RuntimeError, match="one query row"):
        patch._mps_query_rows(q, k, 1024, 65536, None)
