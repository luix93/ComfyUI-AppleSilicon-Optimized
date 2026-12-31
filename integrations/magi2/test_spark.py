"""Offline M5 Ultra smoke and numerical tests. No ComfyUI server, model weights or network."""

import json
import math
from pathlib import Path
import sys
from dataclasses import dataclass
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "custom_nodes"))
from MAGI2MacDense.magi2_dense import attention as dense
from MAGI2MacSpark import MAGI2SparkMetal
from MAGI2MacSpark.backend import attention
from MAGI2MacSpark.planner import grid_order, _metric


def rel(x, y):
    return float((x - y).norm() / y.norm().clamp_min(1e-8))


def reference(args, order, selected, mask, grid, density, means, summaries):
    """Independent CPU FP32 scorer in original token order for the selected/pooled mixture."""
    q, k, v, sinks = [x.cpu().float() for x in args]
    b = math.prod(grid) // 64
    n = b * 64
    keep = math.ceil(density * b)
    groups = k.size(1)
    qm, km = (x.cpu() for x in means)
    routes = selected.cpu().long()
    full = mask.cpu().bool()
    assert (full.sum(-1) == keep).all() and not full[:, :, b:].any()
    assert full.gather(2, routes).all() and (routes.diff(dim=2) > 0).all()
    assert torch.unique(full[0:8].flatten(1), dim=0).size(0) > 1
    assert order.shape == (groups, n)
    assert torch.equal(order.sort().values, torch.arange(n).expand(groups, n))
    assert not torch.equal(order[0], order[1])
    out = []
    norm = []
    scale = 128**-0.5
    for h in range(q.shape[1]):
        group = h // 8
        ids = order[group]
        ix = torch.cat((ids, torch.arange(n, len(q))))
        x = q[ix, h]
        keys = k[ix, group]
        values = v[ix, group]
        mq = x[:n].view(b, 64, 128).mean(1)
        mk = keys[:n].view(b, 64, 128).mean(1)
        torch.testing.assert_close(mq, qm[h], rtol=2e-6, atol=1e-6)
        torch.testing.assert_close(mk, km[group], rtol=2e-6, atol=1e-6)
        expected = (mq @ mk.T).argsort(dim=-1, descending=True, stable=True)[:, :keep].sort().values
        assert torch.equal(routes[h], expected), "wrong top-k or GQA grouping"
        z = (q[:n, h].mean(0) @ keys[:n].T * scale).view(b, 64)
        w = z.softmax(dim=1)
        entropy = torch.logsumexp(z, -1) - (w * z).sum(1)
        torch.testing.assert_close(summaries[h, :b, 1] * math.log(2), entropy, rtol=3e-5, atol=3e-5)

        def pool(t):
            return (t[:n].view(b, 64, 128) * w[:, :, None]).sum(1)

        logits = (x @ keys.T) * scale
        detail = full[h, :, :b].repeat_interleave(64, dim=0)
        logits[:n, :n].masked_fill_(~detail.repeat_interleave(64, dim=1), -torch.inf)
        tail = (x @ pool(keys).T) * scale + entropy
        tail[:n].masked_fill_(detail, -torch.inf)
        tail[n:] = -torch.inf
        scores = torch.cat((logits, tail), -1)
        inverse = ix.argsort()
        norm.append(scores.logsumexp(-1)[inverse])
        scores = torch.cat((scores, sinks[h].expand(len(x), 1)), -1)
        y = scores.softmax(-1)[:, :-1] @ torch.cat((values, pool(values)), dim=0)
        out.append(y[inverse])
    return torch.stack(out, dim=1), torch.stack(norm, dim=1)


def selector():
    @dataclass(frozen=True)
    class Swap:
        mps_attention: object = dense
        mps_reuse: object = None

    swap = Swap()
    node = MAGI2SparkMetal()
    assert node.select(swap, False)[0] is swap and node.select(swap, True, 100.0)[0] is swap
    for bad, val in ((Swap(None), 12.5), (Swap(dense, True), 12.5), (swap, 0), (swap, float("nan"))):
        try:
            node.select(bad, True, val)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid settings accepted")
    p = node.select(swap, True, 12.5)[0].mps_attention
    grid = (3, 24, 17)
    sizes = (1224, 64, 2)
    for i in range(40):
        f = p.for_grid(grid, sizes, 1290, True, i)
        assert (f is dense) == (i in (0, 1, 38, 39))
    for g, s, n, o in (
        (grid, sizes, 1290, False),
        (None, sizes, 1290, True),
        (grid, sizes, 1289, True),
        ((1, 8, 8), (64, 24, 3), 91, True),
        ((64, 64, 64), (262144, 1, 1), 262146, True),
    ):
        assert p.for_grid(g, s, n, o, 10) is dense
    return True


def analytical():
    # The zero sample metric is singular. Its stable order must be the identity.
    # This size includes a whole masked set of 64 summaries and a second tail.
    rows = 65 * 64 + 13
    q = torch.zeros((rows, 8, 128), dtype=torch.bfloat16)
    k = torch.ones((rows, 1, 128), dtype=torch.bfloat16) * 3
    v = torch.ones_like(k) * 1.5
    s = torch.tensor([-1000.0, -8.0, 0.0, 5.0, 8.0, 9.0, 14.0, 1000.0])
    args = [x.to("mps") for x in (q, k, v, s)]
    kw = dict(grid=(1, 65, 64), density=64 / 65)
    tape = {}
    y = attention(*args, **kw, record=tape.__setitem__).cpu()
    raw, lse = attention(*args, **kw, return_lse=True)
    assert tape["metric"].item() != 0
    assert torch.equal(tape["order"].cpu()[0], torch.arange(rows - 13))
    assert (tape["routes"][0].cpu() == torch.arange(64)).all()
    assert torch.isfinite(y).all()
    torch.testing.assert_close(
        raw.cpu(), torch.full_like(y, 1.5, dtype=torch.float32), rtol=0, atol=3e-6
    )
    torch.testing.assert_close(
        lse.cpu(), torch.full_like(y[:, :, 0], math.log(rows), dtype=torch.float32), rtol=0, atol=1e-5
    )
    # The legacy kernel caps exp2 at 110. A deliberately extreme +1000
    # sink leaves a sub-1e-28 residual where the FP32 sigmoid underflows.
    expected_y = (torch.sigmoid(math.log(rows) - s) * 1.5).bfloat16()[None, :, None].expand_as(y)
    assert torch.equal(y[:, :-1], expected_y[:, :-1])
    assert y[:, -1].abs().max() < 1e-28 and torch.equal(y[-13:], dense(*args).cpu()[-13:])
    # Nonzero center, exact logits and no suffix.
    q = q[:128].fill_(0.25)
    args = [x.to("mps") for x in (q, k[:128], v[:128], s)]
    raw, lse = attention(*args, grid=(2, 8, 8), density=0.5, return_lse=True)
    expected = math.log(128) + 0.75 * math.sqrt(128)
    torch.testing.assert_close(lse.cpu(), torch.full((128, 8), expected), rtol=0, atol=2e-5)
    return True


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    gen = torch.Generator().manual_seed(797)
    rows = 935
    grid = (3, 18, 16)
    n = math.prod(grid) // 64 * 64
    q, k, v = [torch.randn(rows, h, 128, generator=gen) for h in (16, 2, 2)]
    q += 0.34
    k += 0.58
    v += 0.18
    s = torch.linspace(0, 13, 16)
    args = [x.to(device="mps", dtype=torch.bfloat16) for x in (q, k, v)] + [s.to("mps")]
    # Use noncontiguous Q/K/V with nonzero storage offsets.
    args[:3] = [torch.cat([x, x], 1)[:, x.size(1) :] for x in args[:3]]
    cfg = dict(grid=grid, density=0.25)
    tape = {}
    got = attention(*args, **cfg, record=tape.__setitem__)
    assert got.is_contiguous() and got.data_ptr() != args[0].data_ptr()
    assert torch.equal(got[n:], dense(*args)[n:])
    assert torch.equal(got, attention(*args, **cfg))
    raw, lse = attention(*args, **cfg, return_lse=True)
    raw, lse = raw.cpu(), lse.cpu()
    corrected = raw * torch.sigmoid(lse - s)[:, :, None]
    order = tape["order"].cpu().long()
    assert not torch.count_nonzero(tape["metric"]).item()
    ref, norm = reference(
        args, order, *tape["routes"], grid, cfg["density"], tape["means"], tape["summaries"].cpu()
    )
    a = rel(got.float().cpu(), corrected)
    b = rel(got.float().cpu(), ref)
    c = float((norm - lse).abs().mean())
    assert a < 0.003 and b < 0.065 and c < 0.025, (a, b, c)
    assert torch.equal(grid_order(grid).sort().values, torch.arange(math.prod(grid)))
    # Changing the last query of group 0 must not change group 1's metric.
    a0 = _metric(args[0], 2, grid, 64)[0]
    z = args[0].clone()
    z[:, 7].mul_(4)
    a1 = _metric(z, 2, grid, 64)[0]
    assert not torch.equal(a0[0], a1[0]) and torch.equal(a0[1], a1[1])
    return dict(
        device=torch.backends.mps.get_name(),
        torch=torch.__version__,
        selector=selector(),
        analytical=analytical(),
        topk_per_head=True,
        group_order=True,
        dense_suffix=True,
        replay_equal=True,
        fused_vs_external_sink_rel=a,
        vs_fp32_sparse_rel=b,
        lse_mae=c,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
