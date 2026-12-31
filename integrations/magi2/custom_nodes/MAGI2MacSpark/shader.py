"""Version-checked specialization of the packaged INT8 tile kernel.

Keep the trained sink, Hadamard, value correction, weighted summaries and
packed fragment products in one source of truth. No live module is patched.
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import torch

HERE = Path(__file__).parent
PINS = {
    "tiles/attention.metal": "3675110ef453613025a2046a1d0740f59bae8e905c7075dec460b7593dbcfbe0",
    "magi2_kv.metal": "70bbf58f26ffe445035bc066cb04791cda78ce2ba0cc9afcbd9418d9edcc44ea",
}


def source(dense_dir, return_lse=False):
    def checked(filename):
        raw = (dense_dir / filename).read_bytes()
        if sha256(raw).hexdigest() != PINS[filename]:
            raise RuntimeError(f"MAGI-2 Spark requires its matching MAGI2MacDense/{filename}")
        return raw.decode()

    shader = checked("tiles/attention.metal")

    def sub(marker, replacement):
        nonlocal shader
        if shader.count(marker) != 1:
            raise RuntimeError(f"Unrecognized MAGI-2 Spark Metal hook {marker!r}")
        shader = shader.replace(marker, replacement)

    sub('#include "magi2_kv.metal"', checked("magi2_kv.metal"))
    # P[17] is the number of permuted rows, [18:20] bounds the query
    # tiles in this dispatch. A second dispatch uses original KV packing
    # for the small dense suffix. Strides and K/V centering stay unchanged.
    pos = "// 16 query rows per threadgroup;"
    sub(
        pos,
        """
inline uint spark_row(device const uint* order, device const long* P, uint kh, uint row) {
  const uint n = uint(P[17]);
  return row < n ? order[kh*n+row] : row;
}
"""
        + pos,
    )
    for end, slot in [
        ("device float* SB [[buffer(6)]],", 7),
        ("device short* VBLK [[buffer(9)]],", 10),
        ("constant uint &V [[buffer(9)]],", 10),
        ("constant uint &keep [[buffer(19)]],", 20),
    ]:
        sub(end, end + f"\n    device const uint *order [[buffer({slot})]],")
    sub("Q + i8a_index(P, 0, bh, n)", "Q + i8a_index(P, 0, bh, spark_row(order,P,bh/uint(P[16]),n))")
    for x, i in [("K", 1), ("V", 2)]:
        sub(
            f"{x} + i8a_index(P, {i}, bh, n)", f"{x} + i8a_index(P, {i}, bh, spark_row(order,P,bh,n))"
        )
    sub("K+i8a_index(P,1,kh,block*64+r)", "K+i8a_index(P,1,kh,spark_row(order,P,kh,block*64+r))")
    sub(
        "const uint qg = group.x % QG, bh = group.x / QG;",
        "const uint qg = uint(P[18]) + group.x % uint(P[19]), bh = group.x / uint(P[19]);",
    )
    sub("O + i8a_index(P, 3, bh, r)", "O + i8a_index(P, 3, bh, spark_row(order,P,kvh,r))")
    if return_lse:
        # Diagnostic contract: output FP32 *before* the zero-value sink,
        # natural-log LSE in the original (uncentered) logit domain. The
        # on-device mass counts 255 units per tile maximum, not one.
        sub("#define OUT_T bfloat", "#define OUT_T float")
        sub(
            "device const uint *order [[buffer(20)]],",
            """device const uint *order [[buffer(20)]],
            device float *lse [[buffer(21)]],""",
        )
        # Reuse SB to store the exact centering shift in this diagnostic.
        # This keeps the unsunk result independent even of very large sinks.
        sub(
            "device const float* sinks [[buffer(5)]], device float* SB [[buffer(6)]],",
            "device float* SB [[buffer(5)]],",
        )
        sub("device const uint *order [[buffer(7)]],", "device const uint *order [[buffer(6)]],")
        sub(
            "(sinks[bh] - shift * 0.08838834764831845f) * 1.4426950408889634f",
            "shift * 0.08838834764831845f",
        )
        sub(
            "const float bias = SB[bh * LQP + r] - *M.map_iterator(O0.get_iterator(i));",
            "const float m = *M.map_iterator(O0.get_iterator(i));",
        )
        sub(
            "const float inverse = 1.0f / (mass + TILE_LEVELS * fast::exp2(min(110.0f, bias)));",
            """const float inverse = 1.0f / mass;
      if (idx[0] == 0) {
        const float centered = fast::log2(mass / TILE_LEVELS) + m;
        lse[spark_row(order,P,kvh,r) * I8A_H + bh] = centered * 0.6931471805599453f + SB[bh * LQP + r];
      }""",
        )
    return shader + "\n" + (HERE / "route.metal").read_text()


@lru_cache(maxsize=2)
def library(dense_dir, return_lse):
    return torch.mps.compile_shader(source(dense_dir, return_lse))
