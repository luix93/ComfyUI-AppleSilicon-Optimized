"""Reproduce the macOS attention tile fault without loading a model.

Use the ComfyUI interpreter and pass --comfy /path/to/ComfyUI. Requires
a large-memory Mac. Runs one tile at H3 and Wan sizes in a private process.
No files, model downloads, application listeners or persistent patches.
"""

from pathlib import Path
import argparse
import json
import sys


def run(comfy):
    sys.path[:0] = [str(comfy), str(Path(__file__).resolve().parents[1])]
    sys.argv = [str(comfy / "main.py")]
    import psutil
    import torch
    from comfy.ldm.modules import attention as att, sub_quadratic_attention as sq
    from _patches import attn_router_mps as patch

    if not torch.backends.mps.is_available():
        raise SystemExit("An Apple GPU with MPS support is required")
    if min(psutil.virtual_memory().available, torch.mps.recommended_max_memory()) < 80 * (1 << 30):
        raise SystemExit("At least 80 GiB of available and recommended GPU memory is required")
    if not __debug__:
        raise SystemExit("Run this diagnostic without -O")
    raw = att.efficient_dot_product_attention
    assert raw is sq.efficient_dot_product_attention
    if not patch._guard_subquad(att, sq):
        raise SystemExit(
            "Unable to activate the subquadratic guard. Check ASFP8_SUBQUAD_GUARD and the installed ComfyUI version."
        )
    torch.set_num_threads(2)
    torch.manual_seed(7411)

    def test(name, heads, keys, dt):
        rows, dim = 4096, 128
        upcast = att.get_attn_precision(None, dt) == torch.float32 and dt != torch.float32

        def rand(*shape):
            return torch.randn(shape, device="mps", dtype=dt)

        q = rand(rows, heads, dim).transpose(0, 1)
        k = rand(keys, heads, dim).permute(1, 2, 0)
        if name == "H3":
            v = rand(keys, 3, heads, dim)[:, 2].transpose(0, 1)
        else:
            v = rand(keys, heads, dim).transpose(0, 1)

        def tile(fn, n):
            if psutil.virtual_memory().available < 64 * (1 << 30):
                raise SystemExit("Not enough free memory to continue")
            z = (
                fn(
                    q,
                    k,
                    v,
                    query_chunk_size=n,
                    kv_chunk_size=keys,
                    use_checkpoint=False,
                    upcast_attention=upcast,
                )
                .cpu()
                .float()
            )
            torch.mps.empty_cache()
            return z

        safe = tile(raw, 512)
        positions = [0, 315, 1211, 2174, 4064, 4095]
        scores = torch.bmm(q[:, positions].float().cpu(), k.float().cpu()) * (dim**-0.5)
        fp32 = torch.bmm(scores.softmax(-1), v.float().cpu())

        def measure(b):
            diff = b - safe
            rel = torch.linalg.vector_norm(diff, dim=(1, 2)) / torch.linalg.vector_norm(
                safe, dim=(1, 2)
            )
            return dict(
                finite=bool(torch.isfinite(b).all()),
                different=int(diff.count_nonzero()),
                maxAbs=float(diff.abs().max()),
                maxRelativeHeadRMS=float(rel.max()),
                badHeads=[i for i, x in enumerate(rel) if float(x) > 0.1],
                relativeToFP32Sample=float(
                    torch.linalg.vector_norm(b[:, positions] - fp32)
                    / torch.linalg.vector_norm(fp32)
                ),
            )

        data = dict(
            model=name,
            dtype=str(dt),
            upcastScores=upcast,
            heads=heads,
            keys=keys,
            dim=dim,
            nominalQueryRows=rows,
            effectiveRows=patch._mps_query_rows(q, k, rows, keys, None),
            scoreElements=heads * rows * keys,
            compared=safe.numel(),
        )
        data["reference512"] = measure(safe)
        data["stock4096"] = measure(tile(raw, rows))
        data["guard"] = measure(tile(att.efficient_dot_product_attention, rows))
        assert data["guard"]["finite"] and data["guard"]["maxRelativeHeadRMS"] < 0.01
        assert data["guard"]["relativeToFP32Sample"] < 0.015
        return data

    with torch.inference_mode():
        return dict(
            torch=str(torch.__version__),
            device=torch.backends.mps.get_name(),
            reference="512 rows at the same precision and sampled CPU FP32 on six rows per head. The inputs are synthetic and match one tile of the full score calculation.",
            cases=[test("Wan", 40, 32760, torch.float16), test("H3", 56, 33085, torch.bfloat16)],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True, help="ComfyUI core checkout")
    args = parser.parse_args()
    core = args.comfy.resolve()
    if not (core / "comfy/ldm/modules/sub_quadratic_attention.py").is_file():
        parser.error("Provide the core checkout containing comfy/ldm/modules.")
    print(json.dumps(run(core), indent=2, allow_nan=False))
