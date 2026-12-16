#include <metal_stdlib>
using namespace metal;
#ifndef REAL
#define REAL half
#endif
#pragma clang fp contract(off)
// Kitchen's eager apply_rope1 for FP16 or BF16 [B, N, H, D] with FP32 frequencies [N, D/2, 2, 2]: the pair (x0, x1) of a
// token becomes (f00 * x0 + f01 * x1, f10 * x0 + f11 * x1). Each product and the sum are rounded in FP32 (no FMA),
// then rounded once to the input type, as the eager chain does. One thread per pair; z selects q or k.
kernel void rope_pairs(device const REAL* q, device const REAL* k, device const float* pe,
    device REAL* oq, device REAL* ok, constant uint& H, constant uint& P, constant uint& N,
    uint2 id [[thread_position_in_grid]]) {
  const uint i = id.x;
  const uint p = i % P;
  const uint n = (i / (P * H)) % N;
  device const float* f = pe + (ulong(n) * P + p) * 4;
  device const REAL* x = (id.y == 0 ? q : k) + ulong(i) * 2;
  device REAL* o = (id.y == 0 ? oq : ok) + ulong(i) * 2;
  const float x0 = float(x[0]), x1 = float(x[1]);
  const float a0 = f[0] * x0, b0 = f[1] * x1;
  const float a1 = f[2] * x0, b1 = f[3] * x1;
  o[0] = REAL(a0 + b0);
  o[1] = REAL(a1 + b1);
}

// Row copies of the window attention, four 2-byte values at a time. `gather`: token order[n] of q, k and v becomes row n.
// W = heads * dim / 4 units per token; R = units between two tokens of the source (all heads of the layer).
kernel void gather(device const ushort4* q, device const ushort4* k, device const ushort4* v, device const long* order,
    device ushort4* oq, device ushort4* ok, device ushort4* ov, constant uint& W, constant uint& R, constant uint& N,
    uint3 id [[thread_position_in_grid]]) {
  const ulong from = (ulong(id.z) * N + ulong(order[id.y])) * R + id.x, to = (ulong(id.z) * N + id.y) * W + id.x;
  oq[to] = q[from]; ok[to] = k[from]; ov[to] = v[from];
}
// `scatter`: one window's result [B, H, length, D] goes to its tokens in out [B, N, heads, D]. P = D / 4.
kernel void scatter(device const ushort4* r, device const long* order, device ushort4* out, constant uint& P, constant uint& H,
    constant uint& length, constant uint& R, constant uint& N, uint3 id [[thread_position_in_grid]]) {
  const uint h = id.x / P, d = id.x % P;
  out[(ulong(id.z) * N + ulong(order[id.y])) * R + id.x] = r[((ulong(id.z) * H + h) * length + id.y) * P + d];
}
