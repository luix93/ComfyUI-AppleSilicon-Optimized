// krea2_ext's norm + modulation and gated residual for several modulation vectors in one pass: batches, and edit mode
// where the reference tokens (from `split` on) use the timestep-zero vector. Same arithmetic and rounding per element;
// the RMS reduction follows PyTorch's RMSNorm.metal (see THIRD_PARTY_NOTICES.md).
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
inline bfloat rte(float f) {
  uint u = as_type<uint>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return as_type<bfloat>(ushort(u >> 16));
}
// vectors are [B or 2B, D]: rows of image b use vector b, its reference tokens vector B + b
inline uint vector_of(uint row, uint S, uint B, uint split) { return row / S + (row % S >= split ? B : 0); }

kernel void norm_mod_rows(device const bfloat* x, device const float* weight, device const bfloat* sc, device const bfloat* sh,
                          device bfloat* out, constant uint& D, constant float& eps, constant uint& S, constant uint& B,
                          constant uint& split, uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sums[32], inv;
  device const bfloat* v = x + ulong(row) * D;
  float acc = 0;
  for (uint r = tid * 4; r < D; r += nt * 4)
    for (uint j = 0; j < 4; j++) if (r + j < D) { const float a = float(v[r + j]); acc += a * a; }
  acc = simd_sum(acc);
  if (sg == 0) sums[lane] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) sums[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    acc = simd_sum(sums[lane]);
    if (lane == 0) inv = precise::rsqrt(acc / float(D) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong g = ulong(vector_of(row, S, B, split)) * D;
  for (uint r = tid * 4; r < D; r += nt * 4)
    for (uint j = 0; j < 4; j++) if (r + j < D) {
      const uint d = r + j;
      const bfloat n = rte((1.0f + weight[d]) * (float(v[d]) * inv));
      out[ulong(row) * D + d] = rte(float(rte(float(n) * float(rte(1.0f + float(sc[g + d]))))) + float(sh[g + d]));
    }
}

kernel void gate_rows(device const bfloat* x, device const bfloat* gate, device const bfloat* residual, device bfloat* out,
                      constant uint& D, constant uint& S, constant uint& B, constant uint& split, uint2 at [[thread_position_in_grid]]) {
  const ulong i = ulong(at.y) * D + at.x;
  out[i] = rte(float(rte(float(x[i]) * float(gate[ulong(vector_of(at.y, S, B, split)) * D + at.x]))) + float(residual[i]));
}
