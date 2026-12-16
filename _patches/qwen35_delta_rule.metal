// The two loops of Qwen3.5's chunked gated-delta rule, with the bytes of the PyTorch operations they replace
// (see qwen35_delta_rule.py).
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// attn[i, :i] = row + (row[:, None] * attn[:i, :i]).sum(-2) for i = 1..63. One threadgroup per 64 x 64 matrix, one thread per
// column. PyTorch reduces the middle axis with eight accumulators taken in turn, added in order (reduction_outer_small_dim).
kernel void solve(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                  uint g [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) {
  threadgroup float t[64][64];
  device const float* row = a + ulong(g) * 4096;
  device float* o = out + ulong(g) * 4096;
  t[0][j] = row[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 1; i < 64; i++) {
    float v = row[i * 64 + j];
    if (j < i) {
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (uint m = j + 1; m < i; m++) acc[m & 7] += row[i * 64 + m] * t[m][j];     // above the diagonal attn is zero
      float s = acc[0];
      for (uint c = 1; c < 8; c++) s += acc[c];
      v = v + s;
    }
    t[i][j] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0; i < 64; i++) o[i * 64 + j] = t[i][j];
}

// The recurrence over T chunks of one head, for 32 state columns. Every product is a fused multiply-add chain in index
// order, as MPS computes them. NSG simdgroups share the 64 rows of a chunk and the 128 rows of the state.
//   v_new = v - K S;  out = Q S + A v_new;  S = S * decay + D^T v_new
// K, Q, A come transposed ([channel, row]) so that four rows are one load.
#ifndef NSG
#define NSG 16
#endif
constant uint R4 = 16 / NSG, S4 = 32 / NSG;        // rows and state rows per simdgroup, in fours
kernel void recurrence(device const float4* K [[buffer(0)]],     // [H, T, 128, 64]
                       device const float4* Q [[buffer(1)]],     // [H, T, 128, 64]
                       device const float4* A [[buffer(2)]],     // [H, T, 64, 64]
                       device const float4* D [[buffer(3)]],     // [H, T, 64, 128]
                       device const float* V [[buffer(4)]],             // [H, T, 64, 128]
                       device const float* decay [[buffer(5)]],         // [H, T]
                       device float* out [[buffer(6)]],                 // [H, T, 64, 128]
                       device float* state [[buffer(7)]],               // [H, 128, 128]
                       constant uint& T [[buffer(8)]],
                       uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float S[128][32], N[64][32];
  const uint h = g.y, c = g.x * 32 + lane;
  device float* st = state + (ulong(h) * 128) * 128 + c;
  const uint k0 = sg * S4 * 4, r0 = sg * R4 * 4;
  for (uint k = k0; k < k0 + S4 * 4; k++) S[k][lane] = st[k * 128];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < T; t++) {
    const ulong at = ulong(h) * T + t;
    device const float4* k4 = K + at * 2048 + sg * R4;
    device const float4* q4 = Q + at * 2048 + sg * R4;
    device const float4* a4 = A + at * 1024 + sg * R4;
    device const float4* d4 = D + at * 2048 + sg * S4;
    device const float* v = V + at * 8192 + c;
    device float* o = out + at * 8192 + c;
    float4 n[R4], q[R4], w[S4];
    for (uint i = 0; i < R4; i++) n[i] = q[i] = 0;
    for (uint k = 0; k < 128; k++) {
      const float s = S[k][lane];
      for (uint i = 0; i < R4; i++) {
        n[i] = fma(k4[k * 16 + i], s, n[i]);
        q[i] = fma(q4[k * 16 + i], s, q[i]);
      }
    }
    for (uint i = 0; i < R4; i++) for (uint j = 0; j < 4; j++) {
      const uint r = r0 + i * 4 + j;
      N[r][lane] = v[r * 128] - n[i][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < R4; i++) n[i] = 0;
    for (uint i = 0; i < S4; i++) w[i] = 0;
    for (uint m = 0; m < 64; m++) {
      const float x = N[m][lane];
      if (m < r0 + R4 * 4) for (uint i = 0; i < R4; i++) n[i] = fma(a4[m * 16 + i], x, n[i]);      // A is triangular
      for (uint i = 0; i < S4; i++) w[i] = fma(d4[m * 32 + i], x, w[i]);
    }
    for (uint i = 0; i < R4; i++) for (uint j = 0; j < 4; j++) o[(r0 + i * 4 + j) * 128] = q[i][j] + n[i][j];
    const float e = decay[at];
    for (uint i = 0; i < S4; i++) for (uint j = 0; j < 4; j++) {
      const uint k = k0 + i * 4 + j;
      S[k][lane] = S[k][lane] * e + w[i][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint k = k0; k < k0 + S4 * 4; k++) st[k * 128] = S[k][lane];
}
