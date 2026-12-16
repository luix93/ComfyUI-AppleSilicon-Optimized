"""VSA2 for PAN2 on MPS against comfy_kitchen's eager definition."""
import importlib

import pytest
import torch


def _available():
    try:
        from _patches import torch_mpp_qcache as mpp
        importlib.import_module("comfy_kitchen.backends.eager.vsa2_attn")
    except Exception:
        return False
    return torch.backends.mps.is_available() and mpp._torch_build_supported() and mpp._hardware()


needs_metal = pytest.mark.skipif(not _available(), reason="requires comfy_kitchen's VSA2 and a validated PyTorch build on matrix-unit hardware")


@pytest.fixture
def vsa(monkeypatch):
    from _patches import pan2_vsa2
    reference = importlib.import_module("comfy_kitchen.backends.eager.vsa2_attn")
    monkeypatch.setattr(pan2_vsa2, "_reference", reference)
    return pan2_vsa2, reference


def _inputs(thw, text_len, heads, dtype, batch=1, gate=True, seed=0):
    generator = torch.Generator().manual_seed(seed)
    tokens = text_len + thw[0] * thw[1] * thw[2]
    shape = (batch, tokens, heads, 128)
    # a few shared directions make the router's scores well separated
    basis = torch.randn(6, 128, generator=generator)
    pick = torch.randint(0, 6, shape[:3], generator=generator)
    q = (basis[pick] * 1.5 + torch.randn(shape, generator=generator) * 0.5)
    k = (basis[torch.randint(0, 6, shape[:3], generator=generator)] * 1.5 + torch.randn(shape, generator=generator) * 0.5)
    v = torch.randn(shape, generator=generator)
    g = torch.randn((batch, tokens - text_len, heads, 128), generator=generator) if gate else None
    return [None if t is None else t.to("mps", dtype) for t in (q, k, v, g)]


def test_key_lists_keep_ascending_tiles():
    from _patches import pan2_vsa2
    select = torch.zeros(2, 5, 5, dtype=torch.bool)
    select[0, 0, [4, 1]] = True
    select[0, 3, [0, 2, 3]] = True
    select[1, 4, 4] = True
    indices, counts = pan2_vsa2.key_lists(select)
    assert indices.shape == (2, 5, 3) and indices.dtype == torch.int32
    assert counts.tolist() == [[2, 0, 0, 3, 0], [0, 0, 0, 0, 1]]
    assert indices[0, 0, :2].tolist() == [1, 4]
    assert indices[0, 3].tolist() == [0, 2, 3]
    assert indices[1, 4, :1].tolist() == [4]


def test_supported_declines_other_inputs(monkeypatch):
    from _patches import pan2_vsa2
    q = torch.empty(1, 256, 4, 128, dtype=torch.bfloat16)
    assert not pan2_vsa2.supported(q, q, q, None)                            # not on MPS
    if torch.backends.mps.is_available():
        with torch.inference_mode():
            m = q.to("mps")
            monkeypatch.setenv("ASFP8_PAN2_VSA2", "0")
            assert not pan2_vsa2.supported(m, m, m, None)
            monkeypatch.delenv("ASFP8_PAN2_VSA2")
            assert not pan2_vsa2.supported(m.float(), m.float(), m.float(), None)   # FP32 stays on the definition
            assert not pan2_vsa2.supported(m, m[:, :128], m, None)                   # cross-attention
            assert not pan2_vsa2.supported(m, m, m, m.float())                       # gate in another dtype


@needs_metal
def test_fine_kernel_source_edits_apply():
    from _patches import pan2_vsa2
    source = pan2_vsa2._fine_source("bfloat")
    assert "device float* O [[buffer(3)]]," in source
    assert "const bool video_query = query_tile >= global_tiles;" in source
    assert "selected < global_tiles ? selected" in source


@needs_metal
@pytest.mark.parametrize("thw,text_len,heads,dtype,batch,gate,flip", [
    ((4, 4, 8), 23, 4, torch.bfloat16, 1, True, True),          # one full tile
    ((8, 8, 16), 23, 4, torch.bfloat16, 1, True, True),         # 8 full tiles
    ((5, 6, 9), 130, 3, torch.bfloat16, 1, True, True),         # short tiles on every axis, two text blocks
    ((7, 9, 17), 5, 2, torch.float16, 1, True, False),          # FP16, raster order
    ((6, 8, 16), 0, 2, torch.bfloat16, 1, True, True),          # no caption
    ((5, 8, 12), 64, 2, torch.bfloat16, 2, True, True),         # batch of two
    ((5, 8, 12), 64, 2, torch.bfloat16, 1, False, True),        # no coarse branch
])
def test_metal_matches_the_eager_definition(vsa, thw, text_len, heads, dtype, batch, gate, flip):
    module, reference = vsa
    q, k, v, g = _inputs(thw, text_len, heads, dtype, batch, gate)
    device = q.device
    video = thw[0] * thw[1] * thw[2]
    order = None
    if flip:   # the node's order: video rows first, frames last to first, then the caption
        frames = torch.arange(video, dtype=torch.int32, device=device).view(*thw).flip(0).flatten() + text_len
        order = torch.cat([frames, torch.arange(text_len, dtype=torch.int32, device=device)])
    else:      # raster order needs the gate rows to be the first rows: give it the whole sequence
        g = None if g is None else torch.cat([torch.zeros_like(q[:, :text_len]), g], 1)
    tiles = reference.layout(tuple(thw), text_len, device).video_tiles
    topk = max(1, tiles // 4)
    with torch.inference_mode():
        out = module.attention(q, k, v, g, list(thw), text_len, topk, None, order)
        lay = reference.layout(tuple(thw), text_len, device)
        scale = 128 ** -0.5
        pos = lay.token_pos if order is None else lay.token_pos[order.long()]
        expected = torch.empty_like(out)
        for b in range(batch):
            ql, kl, vl = (reference.to_layout(x[b:b + 1], pos, lay) for x in (q, k, v))
            mine = module.to_layout(q[b], k[b], v[b], pos, lay)
            assert all(torch.equal(a, r[0]) for a, r in zip(mine, (ql, kl, vl)))
            scores = module.router_scores(mine[0], mine[1], lay, scale)
            assert torch.allclose(scores, reference.router_scores(ql, kl, lay, scale)[0], rtol=1e-4, atol=1e-7)
            # the definition's own fine and coarse branches on the selection these scores give
            keep = reference.block_keep(reference.top_pairs(scores.unsqueeze(0), topk), lay)
            ref = reference._fine_branch(ql, kl, vl, keep, lay, scale)
            if g is not None:
                reference.add_gated_coarse_(ref, reference.to_layout(g[b:b + 1], pos, lay).float(),
                                            reference.coarse_branch(ql, kl, vl, lay, scale), lay)
            expected[b] = ref[0, pos].to(dtype)
    assert out.shape == q.shape and out.dtype == dtype
    assert torch.isfinite(out.float()).all()
    difference = (out.float() - expected.float()).abs()
    # one rounding of the same FP32 value: at most a couple of units in the last place
    ulp = 2.0 ** (-7 if dtype == torch.bfloat16 else -10)
    assert bool((difference <= expected.float().abs() * 2 * ulp + 1e-3).all())
    # FP16 keeps three more bits, so the FP32 summation order shows in the last one more often
    assert float((out == expected).float().mean()) > (0.85 if dtype == torch.bfloat16 else 0.3)


@needs_metal
def test_wrapper_routes_and_falls_back(vsa, monkeypatch):
    module, reference = vsa
    calls = []

    def original(*args):
        calls.append(args[0].dtype)
        return torch.zeros_like(args[0])
    monkeypatch.setattr(module, "_original_attn", original)
    monkeypatch.setattr(module, "_original_available", lambda device=None: False)
    q, k, v, g = _inputs((4, 4, 8), 16, 2, torch.bfloat16)
    with torch.inference_mode():
        out = module._vsa2_attn(q, k, v, g, [4, 4, 8], 16, 1)
        assert not calls and float(out.float().abs().sum()) > 0
        module._vsa2_attn(q.float(), k.float(), v.float(), g.float(), [4, 4, 8], 16, 1)
    assert calls == [torch.float32]
    assert module._is_available(torch.device("mps"))
    assert not module._is_available(torch.device("cpu")) and not module._is_available(None)
    monkeypatch.setenv("ASFP8_PAN2_VSA2", "0")
    assert not module._is_available(torch.device("mps"))
    with torch.inference_mode():
        module._vsa2_attn(q, k, v, g, [4, 4, 8], 16, 1)
    assert calls == [torch.float32, torch.bfloat16]


@needs_metal
def test_a_failing_kernel_disables_the_route(vsa, monkeypatch):
    module, reference = vsa
    seen = []
    monkeypatch.setattr(module, "_original_attn", lambda *args: seen.append("eager") or torch.zeros_like(args[0]))
    monkeypatch.setattr(module, "_original_available", lambda device=None: False)
    monkeypatch.setattr(module, "_dead", False)

    def broken(*args, **kwargs):
        raise RuntimeError("compile failed")
    monkeypatch.setattr(module, "fine_branch", broken)
    q, k, v, g = _inputs((4, 4, 8), 16, 2, torch.bfloat16)
    with torch.inference_mode():
        module._vsa2_attn(q, k, v, g, [4, 4, 8], 16, 1)
    assert seen == ["eager"] and module._dead
    assert not module._is_available(torch.device("mps"))      # the node keeps dense attention from here on
