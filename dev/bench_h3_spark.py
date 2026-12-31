"""Replay a local H3 Q/K/V capture on M5. No sampler, model weights or network.

Accepts a weights-only .pt tuple/list of three BF16 tensors [1,H,T,128]
plus --start and --grid T H W, or a dict with qkv, start, grid and scale.
Use --ablate for matched four-way grouping and reweighting comparisons.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _patches import h3_sol_mps as sol, h3_spark_mps as spark  # noqa: E402


@torch.inference_mode()
def measure(a):
    if not sol.supported():
        raise ValueError("This benchmark requires M5 Metal tensor operations")
    data = torch.load(a.capture, weights_only=True, map_location="cpu", mmap=True)
    spec = data if isinstance(data, dict) else {"qkv": data}
    grid = a.grid if a.grid is not None else spec.get("grid")
    start = a.start if a.start is not None else spec.get("start")
    scale = a.scale if a.scale is not None else spec.get("scale")
    scale = 128**-0.5 if scale is None else float(scale)
    if grid is None or start is None or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Supply the capture's --start, --grid and (if nonstandard) --scale")
    qkv = spec["qkv"]
    if len(qkv) != 3 or any(
        x.ndim != 4
        or x.shape[0] != 1
        or x.shape[-1] != 128
        or x.shape != qkv[0].shape
        or x.dtype != torch.bfloat16
        for x in qkv
    ):
        raise ValueError("Expected three matching BF16 [1,H,T,128] tensors")
    heads, n = qkv[0].shape[1:3]
    if math.prod(grid) != n - start:
        raise ValueError("The latent patch grid must cover the complete video suffix")
    lo, hi, _ = spark.span(n, start, 0.125)
    q, k, v = [x.to("mps") for x in qkv]
    size = spark.check_workspace(n, heads, a.memory_gib)
    spark.verify_device()
    # Limit reference memory to a few evenly spaced video rows. No square
    # attention map, and no repeated control workflow, is needed.
    count = min(a.rows, hi - lo)
    rows = lo + ((2 * torch.arange(count) + 1) * (hi - lo)) // (2 * count)
    idx = rows.to(device="mps", dtype=torch.int32)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.index_select(2, idx), k, v, scale=scale
    ).float()
    if not torch.isfinite(ref).all():
        raise ValueError("Non-finite reference")
    cases = {}
    if a.sol:
        cases["sol_fast"] = None
    for ratio in a.ratios:
        for name, identity, uniform in (
            ("spark", False, False),
            ("weighted_only", True, False),
            ("grouped_only", False, True),
            ("plain", True, True),
        ):
            cases[f"{name}_{ratio:g}"] = dict(
                topk_ratio=ratio, _identity=identity, _uniform=uniform, _rank=a.rank
            )
            if not a.ablate:
                break

    def call(mode):
        kwargs = dict(video_start=start, scale=scale, memory_budget_gib=a.memory_gib)
        if cases[mode] is None:
            return sol.attention(q, k, v, tau=1.30, **kwargs)
        return spark.attention(q, k, v, grid=grid, **kwargs, **cases[mode])

    def timed(mode):
        torch.mps.synchronize()
        tic = time.perf_counter()
        vals = call(mode)
        torch.mps.synchronize()
        return (time.perf_counter() - tic) * 1000, vals

    result = dict(
        device=torch.backends.mps.get_name(),
        torch=str(torch.__version__),
        shape=list(q.shape),
        start=start,
        grid=grid,
        scale=scale,
        rank=a.rank,
        workspace_ceiling_bytes=size,
        reference_queries=count,
        interior=[lo, hi],
        runs={},
    )
    for mode in cases:
        ms, (y, counts, total) = timed(mode)
        if not torch.isfinite(y).all():
            raise ValueError(f"{mode} has non-finite rows")
        err = y.index_select(2, idx).float() - ref
        relative = (err.norm(dim=(2, 3)) / ref.norm(dim=(2, 3)).clamp_min(1e-10)).flatten().cpu()
        for b, e in ((0, lo), (hi, n)):
            if e > b and (b == 0 or cases[mode] is not None):
                exact = sol.protected_attention(q[:, :, b:e], k, v, scale)
                if not torch.equal(y[:, :, b:e], exact):
                    raise RuntimeError(f"{mode} changed protected queries")
        if cases[mode] is not None:
            keep = spark.span(n, start, cases[mode]["topk_ratio"])[2]
            expected = (n + 63) // 64 - (hi - lo) // 64 + keep
            if not (counts[:, lo // 64 : hi // 64] == expected).all():
                raise RuntimeError(f"{mode} failed tile budget")
        result["runs"][mode] = dict(
            first_ms=ms,
            ms=[],
            mean_head_l2=relative.mean().item(),
            p95_head_l2=relative.quantile(0.95).item(),
            global_l2=(err.norm() / ref.norm().clamp_min(1e-10)).item(),
            individual_tile_pairs=counts.float().sum().item() / total,
        )
        del y, counts
    rng = random.Random(533)
    for _ in range(a.rounds):
        names = list(cases)
        rng.shuffle(names)
        for mode in names:
            ms, values = timed(mode)
            result["runs"][mode]["ms"].append(ms)
            del values
    for row in result["runs"].values():
        row["median_ms"] = statistics.median(row["ms"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--grid", type=int, nargs=3, metavar=("T", "H", "W"))
    p.add_argument("--start", type=int, help="first true video row before alignment")
    p.add_argument("--scale", type=float)
    p.add_argument("--ratios", type=float, nargs="+", default=[0.125])
    p.add_argument("--rank", type=int, choices=(16, 32, 64, 128), default=32)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--memory-gib", type=float, default=0.0)
    p.add_argument("--sol", action="store_true", help="also measure SOL fast on these tensors")
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    if not 9 <= a.rows <= 2048 or a.rounds < 1 or not all(0 < r < 1 for r in a.ratios):
        p.error("Use 9..2048 rows, positive rounds and ratios in (0,1)")
    if a.json is not None and (
        a.json.suffix.lower() != ".json" or a.json.resolve() == a.capture.resolve()
    ):
        p.error("--json must be a separate JSON path")
    data = json.dumps(measure(a), indent=2, allow_nan=False)
    if a.json is not None:
        a.json.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
