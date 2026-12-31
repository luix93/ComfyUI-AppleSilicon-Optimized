"""Spark never runs by default. Set H3_SPARK_GPU=1 for live M5 shader tests."""

import math
import os
from types import SimpleNamespace
import pytest
import torch

from _patches import h3_sol_mps as sol, h3_spark_mps as spark
from _patches import minimax_h3_presets as presets, minimax_h3_sparse as sparse
from _patches import minimax_h3_unified as unified
from dev import h3_spark_reference as ref

m5 = pytest.mark.skipif(
    os.environ.get("H3_SPARK_GPU") != "1" or not sol.supported(), reason="opt-in M5 shader check"
)


@pytest.mark.parametrize("begin", [0, 1, 63, 64, 65, 127, 128, 129])
@pytest.mark.parametrize("tail", [0, 1, 63])
def test_inward_alignment(begin, tail):
    lo = math.ceil(begin / 64) * 64
    n = lo + 7 * 64 + tail
    assert spark.span(n, begin, 0.2) == (lo, n - tail, 2)
    assert spark.span(n, begin, 0.001)[2] == 1
    assert spark.span(n, begin, 0.99)[2] == 7


@pytest.mark.parametrize(
    "shape",
    [
        (127, 0, 0.1),
        (128, 1, 0.1),
        (256, 0, 0),
        (256, 0, 1),
        (256, 0, float("nan")),
        (262145, 0, 0.2),
        (128, -1, 0.3),
    ],
)
def test_bad_span(shape):
    with pytest.raises(ValueError):
        spark.span(*shape)


@pytest.mark.parametrize("grid", [(1, 1, 1), (3, 7, 5), (2, 2, 2), (37, 15, 27)])
def test_hilbert_coverage(grid):
    idx = spark.grid_order(grid)
    assert torch.equal(idx.sort().values, torch.arange(math.prod(grid)))
    if grid == (2, 2, 2):
        xyz = torch.stack(torch.unravel_index(idx, grid), dim=-1)
        assert torch.all(xyz.diff(dim=0).abs().sum(dim=-1) == 1)


@pytest.mark.parametrize("ntiles", [1, 2, 3, 7, 8, 17])
def test_balanced_permutation_including_tied_scores(ntiles):
    n = ntiles * 64
    features = torch.randn(2, n, 16, generator=torch.Generator().manual_seed(10))
    features[0].zero_()
    ids = ref.balanced_order(features)
    assert torch.equal(ids[0], torch.arange(n))
    assert torch.equal(ids.sort(dim=1).values, torch.arange(n).repeat(2, 1))
    assert torch.all(ids.reshape(2, -1, 64).diff(dim=-1) > 0)
    assert torch.equal(ids, ref.balanced_order(features))


def test_reference_endpoints_and_anchor_identity():
    gen = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn((2, 337, 16), generator=gen, dtype=torch.double) for _ in range(3)]
    begin = 5
    order = ref.full_order(q, k, begin, grid=(4, 1, 83))
    idx = [0, 5, 63, 64, 139, 220, 319, 320, 336]
    scale = 0.173
    dense = torch.nn.functional.scaled_dot_product_attention(q[:, idx], k, v, scale=scale)
    results = ref.evaluate(q, k, v, begin, order, idx, [0, 1, 4], scale=scale)
    for key in ["plain", "weighted"]:
        torch.testing.assert_close(results[(4, key)]["output"], dense)
        torch.testing.assert_close(
            results[(0, key)]["output"][:, [0, 1, 2, -1, -2]], dense[:, [0, 1, 2, -1, -2]]
        )
    # At the chosen anchor, a single weighted tuple per tile preserves
    # both the numerator and denominator of softmax for ANY selection.
    q[:] = q[:, :1].clone()
    out = ref.evaluate(q, k, v, begin, order, idx, [0, 1, 2], scale=scale)
    for b in (0, 1, 2):
        torch.testing.assert_close(
            out[(b, "weighted")]["output"], out["dense"], rtol=1e-12, atol=1e-12
        )
    q.zero_()
    out = ref.evaluate(q, k, v, begin, order, idx, [0])
    torch.testing.assert_close(out[(0, "weighted")]["output"], out[(0, "plain")]["output"])


def test_summary_extreme_logits():
    k = torch.zeros(1, 2, 64, 8, dtype=torch.float64)
    k[0, 0, 4, 0] = 1e4
    x, y, bias = ref.representatives(torch.ones(1, 8, dtype=k.dtype), k, k, 0.5)
    assert x.isfinite().all() and y.isfinite().all()
    torch.testing.assert_close(bias.exp(), torch.tensor([[1.0, 64.0]], dtype=k.dtype))


def test_minimum_and_budget(monkeypatch):
    assert sparse.H3SparseHolder(backend="spark", min_sequence_tokens=0).min_sequence_tokens == 12288
    assert sparse.H3SparseHolder(backend="spark").topk_ratio == 0.20
    assert sparse.H3SparseHolder().backend == "bf16"
    for kwargs in (
        {"mode": "oracle"},
        {"block_size": 128},
        {"temporal_taps": 1},
        {"topk_ratio": 1.0},
        {"approximate_references": True},
    ):
        with pytest.raises(ValueError):
            sparse.H3SparseHolder(backend="spark", **kwargs)
    monkeypatch.setattr(sol, "workspace_budget", lambda _: (100, 100))
    with pytest.raises(sol.WorkspaceBudgetExceeded):
        spark.check_workspace(15549, 56, 0)
    assert spark.scratch_bytes(44691, 56) > sol.scratch_bytes(44691, 56)


@pytest.mark.parametrize("pct", [10, 12.5, 20])
def test_preset_clone_and_schedule(pct):
    label = f"Spark Metal · {pct}% experimental"
    cfg = presets.resolve_presets("Off", label, "Off", True)
    assert cfg["sparse_backend"] == "spark" and cfg["sparse_topk_ratio"] == pct / 100
    assert cfg["sparse_min_sequence_tokens"] == 12288 and cfg["sparse_dense_layers"] == "0,1,33,34,35"
    h = sparse.H3SparseHolder(
        backend="spark",
        topk_ratio=pct / 100,
        window_mode="step_fraction",
        dense_layers=cfg["sparse_dense_layers"],
        start_percent=0.2,
        end_percent=0.9,
    )
    active = h.clone().prepare_timesteps(None, torch.linspace(1.0, 0.0, 21))
    assert active.step_range == (4, 18, 20)
    assert active.stats is not h.stats and active.topk_ratio == pct / 100
    for cache, tokens in (
        ("MotionCache · balanced", "Off"),
        ("Off", next(t for t in presets.TOKEN_PRESETS if t != "Off")),
    ):
        with pytest.raises(ValueError, match="Off"):
            unified.apply_h3_acceleration(object(), **presets.resolve_presets(cache, label, tokens))


def example():
    h = sparse.H3SparseHolder(backend="spark", topk_ratio=0.125)
    h.start_sigma, h.end_sigma = 1.0, 0.0
    h.begin_evaluation(
        torch.empty(1, 24, 37, 30, 54, device="meta"), torch.empty(1, 8, 2, 207, device="meta"), 0.5
    )
    opts = dict(
        block_index=2,
        minimax_h3_layout=SimpleNamespace(
            signature=(150, 37, 30, 54, 207),
            seq_len=15549,
            segments=[(0, 150, "text"), (150, 564, "audio"), (564, 15549, "video")],
        ),
    )
    q = torch.empty((1, 56, 15549, 128), device="meta", dtype=torch.bfloat16)
    return h, opts, q


def test_policy_excludes_unverified_layouts():
    h, opts, q = example()
    kwargs = dict(skip_reshape=True, transformer_options=opts)

    def why(**updates):
        return sparse._eligible(h, q, q, q, dict(kwargs, **updates))

    assert why() == "not_mps"
    assert why(mask=True) == "masked_attention"
    for item in (
        dict(attn_mask=True),
        dict(is_causal=True),
        dict(enable_gqa=True),
        dict(dropout_p=0.1),
    ):
        assert why(**item) == "spark_attention_options"
    assert why(scale=float("nan")) == "spark_scale"
    for key in [*spark.CONFLICTS, "seamless_tiling", "torus"]:
        assert why(transformer_options=dict(opts, **{key: True})) == "spark_incompatible_patch"
    assert why(transformer_options=dict(opts, block_index=None)) == "spark_block_index"
    assert why(transformer_options=dict(opts, minimax_h3_layout=None)) == "spark_layout"
    assert sparse._eligible(h, q, q[:, :1], q, kwargs) == "cross_attention"
    assert sparse._eligible(h, q, q, q.detach().requires_grad_(), kwargs) == "training_tensor"
    layout = opts["minimax_h3_layout"]
    layout.segments.insert(1, (150, 150, "ref_img"))
    assert why() == "spark_segments"
    layout.signature = (150, 37, 54, 30, 207)
    assert why() == "spark_signature"
    h.begin_evaluation(None, None, 0.4)
    assert h.video_grid is None and why() == "unknown_layout"


def unpack(x, kind):
    """Invert the 16x32 matrix operand layout in ordinary CPU indexing."""
    row = torch.arange(64)[:, None]
    col = torch.arange(128)[None, :]
    if kind == "k":
        y, z, strips = row, col, 8
    else:
        y, z, strips = col, row, 4
    lane = (y % 8 // 4) * 16 + (y % 4) * 2 + z % 16 // 8 * 8 + z % 8 // 4
    idx = 512 * (y // 32 * strips + z // 16) + (y // 8 % 4) * 128 + 4 * lane + z % 4
    assert torch.equal(idx.flatten().sort().values, torch.arange(8192))
    return x.view(x.shape[0], -1, 8192)[:, :, idx].float()


def check_fused(store, out, n, begin, ratio, scale):
    """CPU replay of the emitted route, selected INT8 terms and FP16 tail.

    Compute two partition functions independently and merge at a common
    maximum. This does not reproduce the shader's online traversal order.
    """
    lo, hi, budget = spark.span(n, begin, ratio)
    s = {key: x.cpu() for key, x in store.items() if isinstance(x, torch.Tensor)}
    qi, ki, vi = [x.cpu() for x in store["qkv"]]
    qi = qi.view(qi.shape[0], -1, 64, 128).float()
    ki, vi = unpack(ki, "k"), unpack(vi, "v")
    routed = s["routes"].bool()
    bits = s["bits"].long()
    b = torch.arange(routed.shape[-1])
    assert torch.equal(routed, ((bits[:, :, b // 32] >> (b % 32)) & 1).bool())
    assert torch.equal(s["counts"], routed.sum(-1))
    u = slice(lo // 64, hi // 64)
    assert routed[:, : lo // 64].all() and routed[:, hi // 64 :].all()
    assert routed[:, :, : lo // 64].all() and routed[:, :, hi // 64 :].all()
    assert (routed[:, u, u].sum(-1) == budget).all()
    y = out[0].cpu().float()
    outputs = []
    expected = []
    for h in range(y.shape[0]):
        ids = s["order"][h].long() + lo
        assert torch.equal(ids.sort().values, torch.arange(lo, hi))
        for j in sorted({lo // 64, (lo + hi) // 128, hi // 64 - 1}):
            q = qi[h, j]
            g = s["qs"][h, 4 * j : 4 * j + 4].repeat_interleave(16)[:, None] * scale
            keep, skip = [torch.nonzero(t).flatten() for t in (routed[h, j], ~routed[h, j])]
            # Exact integer dots followed by per-tile scaling.
            z = (q @ ki[h, keep].flatten(0, 1).T).reshape(64, -1, 64)
            z = z * g[:, :, None] * s["ks"][h, keep][None, :, None]
            z.masked_fill_((keep[:, None] * 64 + torch.arange(64)) >= n, -math.inf)
            a = z.amax(-1)
            pp = (z - a[:, :, None]).exp()
            quant_p = (127 * pp).round()
            v = (quant_p.permute(1, 0, 2) @ vi[h, keep]).permute(1, 0, 2)
            v *= s["vs"][h, keep][None, :, None] / 127
            if len(skip):
                groups = skip // 64
                logits = (q @ s["ki"][h, skip].float().T) * g * s["kcs"][h, groups]
                m = logits.amax(-1, keepdim=True)
                pw = (logits - m).exp() * s["mass"][h, skip]
                av = pw.half().float() @ (s["vh"][h, skip].float() * s["vcs"][h, groups, None])
                a = torch.cat((a, m), dim=1)
                v = torch.cat((v, av[:, None, :]), dim=1)
                den = torch.cat((pp.sum(-1), pw.sum(-1, keepdim=True)), dim=1)
            else:
                den = pp.sum(-1)
            factors = (a - a.amax(-1, keepdim=True)).exp()
            result = (v * factors[:, :, None]).sum(1) / (den * factors).sum(1, keepdim=True) + s[
                "vm"
            ][h]
            expected.append(result)
            outputs.append(y[h, ids[j * 64 - lo : j * 64 - lo + 64]])
    # Account for the final BF16 store, half summary PV and rounded ties.
    diff = torch.cat(outputs) - torch.cat(expected)
    assert diff.abs().max().item() < 0.006
    assert (diff.norm() / torch.cat(expected).norm()).item() < 0.004


@m5
@pytest.mark.parametrize(
    "n,beg,ratio", [(327, 3, 0.25), (327, 3, 0.99), (1651, 70, 0.20), (8192, 0, 0.125)]
)
@torch.inference_mode()
def test_gpu_merged_attention(n, beg, ratio):
    gen = torch.Generator().manual_seed(7)
    q, k, v = [
        torch.randn((1, n, 2, 128), dtype=torch.bfloat16, generator=gen).to("mps").transpose(1, 2)
        for _ in range(3)
    ]
    scale = 0.076
    trace = {}
    opts = dict(video_start=beg, grid=(1, n - beg, 1), scale=scale, topk_ratio=ratio)
    y, c, total = spark.attention(q, k, v, **opts, _inspect=trace)
    assert y.shape == q.shape and torch.isfinite(y).all() and total == 2 * math.ceil(n / 64) ** 2
    lo, hi, budget = spark.span(n, beg, ratio)
    for begin, end in ((0, lo), (hi, n)):
        if end > begin:
            exact = sol.protected_attention(q[:, :, begin:end], k, v, scale)
            assert torch.equal(y[:, :, begin:end], exact)
    ids = trace["order"].cpu().long() + lo
    kh, vh = [x[0].cpu().float()[torch.arange(2)[:, None], ids].view(2, -1, 64, 128) for x in (k, v)]
    anchor = q[0].cpu().float()[:, beg:].mean(1)
    wk, wv, logmass = ref.representatives(anchor, kh, vh, scale)
    u = slice(lo // 64, hi // 64)
    torch.testing.assert_close(trace["anchor"].cpu(), anchor, rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(trace["mass"].cpu()[:, u], logmass.exp(), rtol=3e-5, atol=1e-4)
    torch.testing.assert_close(trace["wk"].cpu()[:, u].float(), wk, rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(
        trace["wv"].cpu()[:, u], wv - v[0].float().cpu().mean(1)[:, None], rtol=1e-5, atol=3e-6
    )
    score = trace["qmean"].cpu()[:, u] @ trace["kmean"].cpu()[:, u].float().transpose(1, 2)
    order = score.argsort(dim=2, descending=True, stable=True)
    assert torch.equal(trace["routes"].cpu()[:, u, u].bool(), order.argsort(2) < budget)
    check_fused(trace, y, n, beg, ratio, scale)
    again, counts, _ = spark.attention(q, k, v, **opts)
    assert torch.equal(y, again) and torch.equal(c, counts)


@m5
@torch.inference_mode()
def test_gpu_canary_constant_ties_and_budget():
    assert spark.verify_device()
    q = torch.zeros((1, 2, 327, 128), device="mps", dtype=torch.bfloat16)
    v = torch.ones_like(q) * 3
    opt = dict(video_start=3, grid=(1, 1, 324), topk_ratio=0.25)
    trace = {}
    y, c, total = spark.attention(q, q, v, **opt, _inspect=trace)
    assert torch.equal(y, v)
    assert torch.equal(trace["order"].cpu(), torch.arange(256).repeat(2, 1))
    assert trace["routes"].cpu()[:, 1:5, 1].all() and not trace["routes"].cpu()[:, 1:5, 2:5].any()
    assert torch.equal(trace["mass"].cpu()[:, 1:5], torch.full((2, 4), 64.0))
    with pytest.raises(sol.WorkspaceBudgetExceeded):
        spark.attention(q, q, v, **opt, memory_budget_gib=1e-9)
    with pytest.raises(ValueError):
        spark.attention(q.float(), q, v, **opt)
    stats = sparse._RunStats()
    stats.add_selected(c, total)
    stats.add_spark_status(trace["info"])
    assert stats.spark_metrics()[0] == pytest.approx(2 / 3)


def test_budget_retry_latch_and_extra_blocks(monkeypatch):
    holder, options, _ = example()
    options[sparse.STATE_KEY] = holder
    # Force just dispatch on CPU to test lifecycle, without disabling the
    # ordinary policy checks in separate tests.
    monkeypatch.setattr(sparse, "_eligible", lambda h, *a: "latched_off" if h.disabled else None)
    monkeypatch.setattr(sparse, "_dense", lambda fn, q, k, v, h, kwargs: q)
    x = torch.zeros(1, 56, 2, 128)
    attempts = []

    def run(holder, q, k, v, scale):
        attempts.append(holder.core_block)
        if len(attempts) == 1:
            raise sparse._SparseBudgetExceeded("temporary")
        if len(attempts) == 3:
            raise sparse._SparseUnavailable("unsupported")
        holder.stats.add_spark_status(torch.tensor([0], dtype=torch.int32))
        return q[0] + 1, torch.tensor([5]), 10

    monkeypatch.setattr(sparse, "_run_sparse", run)
    for index, value in [(2, 0), (3, 1), (3, 0), (4, 0), (5, 0)]:
        options["block_index"] = index
        y = sparse.sparse_attention_override(
            None,
            x,
            x,
            x,
            56,
            skip_reshape=True,
            skip_output_reshape=True,
            transformer_options=options,
        )
        assert torch.equal(y, x + value)
    assert attempts == [2, 3, 4] and holder.disabled
    assert holder.stats.patch_block_calls == 1 and holder.stats.sparse_calls == 1
    assert holder.stats.dense_calls == 4 and "individual_tile_pairs=50.00%" in holder.summary()
    child = holder.clone()
    assert not child.disabled and child.stats.spark_degenerate is None and child.video_grid is None


@pytest.mark.parametrize("fail_at", ["sample", "summary", "none"])
def test_scoped_cleanup_even_on_cancellation(monkeypatch, fail_at):
    from types import ModuleType
    import sys

    package = ModuleType("comfy")
    patcher = ModuleType("comfy.model_patcher")
    patcher.create_model_options_clone = lambda options: dict(
        transformer_options=dict(options["transformer_options"])
    )
    package.model_patcher = patcher
    monkeypatch.setitem(sys.modules, "comfy", package)
    monkeypatch.setitem(sys.modules, "comfy.model_patcher", patcher)
    h = sparse.H3SparseHolder(backend="spark", window_mode="step_fraction", verbose=False)
    options = {"transformer_options": {sparse.STATE_KEY: h}}
    guider = SimpleNamespace(
        model_options=options,
        model_patcher=SimpleNamespace(model=SimpleNamespace(model_sampling=None)),
    )

    def interrupted():
        raise RuntimeError("cancelled")

    def execute(**kw):
        active = guider.model_options["transformer_options"][sparse.STATE_KEY]
        assert active is not h
        assert (
            guider.model_options["transformer_options"]["optimized_attention_override"]
            is sparse.sparse_attention_override
        )
        if fail_at == "sample":
            interrupted()
        if fail_at == "summary":
            active.summary = interrupted
        return 42

    execute.class_obj = guider

    def invoke():
        return sparse.h3_sparse_sample_wrapper(execute, sigmas=torch.linspace(1.0, 0.0, 21))

    if fail_at == "none":
        assert invoke() == 42
    else:
        with pytest.raises(RuntimeError, match="cancelled"):
            invoke()
    assert guider.model_options is options
    assert list(options["transformer_options"]) == [sparse.STATE_KEY]
    assert not h.disabled and h.stats.routed_calls == 0


def test_gate_rejects_vsa_and_preexisting_cache_before_clone(monkeypatch):
    model = type("MiniMaxH3Model", (), {"__module__": "comfy.ldm.minimax.model"})()
    model.blocks = [SimpleNamespace(attn=SimpleNamespace(to_gate_compress=None)) for i in range(50)]
    current = {}
    patcher = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=model),
        model_options={"transformer_options": current},
        clone=lambda: pytest.fail("unexpected clone"),
    )
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(sol, "supported", lambda: True)
    cfg = presets.resolve_presets("Off", "Spark Metal · 12.5% experimental", "Off")
    model.blocks[-1].attn.to_gate_compress = object()
    with pytest.raises(ValueError, match="VSA gates"):
        unified.apply_h3_acceleration(patcher, **cfg)
    model.blocks[-1].attn.to_gate_compress = None
    for conflict in spark.CONFLICTS:
        current[conflict] = object()
        with pytest.raises(ValueError, match="cache"):
            unified.apply_h3_acceleration(patcher, **cfg)
        current.clear()
