#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
inline bfloat rte_bfloat(float f) {uint u=as_type<uint>(f);u+=0x7fffu+((u>>16)&1u);return as_type<bfloat>(ushort(u>>16));}
inline half rte_half(float f) {return half(f);}
#define RTE rte_DTYPE

// Channelwise RMS_norm (+ optional SiLU) over [B, C, S]: wan_ext's chan_rms arithmetic (serial FP32 sum over C per
// spatial value, then normalize -> *scale -> *gamma, each rounded to the dtype), with one spatial value per thread
// and 256 per group. wan_ext gives each thread 32 values, which leaves most of the GPU idle when S is small and C
// is large (the 512- and 1024-channel stages of the Wan decoders). Same bytes.
kernel void chan_rms_fine(
    device const DTYPE* x, device const DTYPE* gamma, device DTYPE* out,
    constant uint& C, constant uint& S, constant uint& B, constant float& scale, constant float& eps,
    constant uint& silu,
    uint tgid [[threadgroup_position_in_grid]], ushort lid [[thread_index_in_threadgroup]]) {
  const uint nblk = (S + 255u) / 256u;
  const uint b = tgid / nblk;
  if (b >= B) return;
  const uint off = (tgid % nblk) * 256u + lid;
  if (off >= S) return;
  const ulong base = (ulong)b * C * S + off;
  float acc = 0.0f;
  for (uint c = 0; c < C; c++) {
    const float v = float(x[base + (ulong)c * S]);
    acc += v * v;
  }
  acc = precise::divide(1.0f, max(precise::sqrt(acc), eps));
  for (uint c = 0; c < C; c++) {
    const ulong i = base + (ulong)c * S;
    const DTYPE n0 = RTE(float(x[i]) * acc);
    const DTYPE n1 = RTE(float(n0) * scale);
    float y = float(RTE(float(n1) * float(gamma[c])));
    if (silu != 0u) y = y / (1.0f + precise::exp(-y));
    out[i] = RTE(y);
  }
}
