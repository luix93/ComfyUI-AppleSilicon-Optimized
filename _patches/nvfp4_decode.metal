// NVFP4 weight decode: FP4 (E2M1) codes in pairs, one FP8 (E4M3) scale per 16 columns stored in cuBLAS's tiled
// layout, one scale per tensor. Same arithmetic as comfy_kitchen's eager decode: the two scales are multiplied and
// rounded to the output type first, then the code value is multiplied and rounded.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline bfloat rte(float f) {
  uint u = as_type<uint>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return as_type<bfloat>(ushort(u >> 16));
}
inline float to_type(float f, device bfloat*) { return float(rte(f)); }
inline float to_type(float f, device float*) { return f; }
inline float e4m3(uchar b) {
  const uint m = b & 0x7f;
  if (m == 0x7f) return as_type<float>(0x7fc00000u | (uint(b & 0x80) << 24));
  const float v = m < 8 ? float(m) * 0x1p-9f : as_type<float>((m << 20) + (120u << 23));
  return (b & 0x80) ? -v : v;
}
constant float E2M1[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

// One thread per block of 16 columns
template <typename T>
kernel void nvfp4(device const uchar* codes [[buffer(0)]], device const uchar* scales [[buffer(1)]], device T* out [[buffer(2)]],
                  constant float& tensor_scale [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& hi_first [[buffer(5)]],
                  uint2 at [[thread_position_in_grid]]) {
  const uint block = at.x, row = at.y, tiles = (K / 16 + 3) / 4, r = row % 128;
  // from_blocked: tiles of 128 rows x 4 scales; inside, 4 scales, then 4 groups of 32 rows, then the row in its group
  const ulong s = (ulong(row / 128) * tiles + block / 4) * 512 + (r % 32) * 16 + (r / 32) * 4 + block % 4;
  const float scale = to_type(tensor_scale * e4m3(scales[s]), out);
  device const uchar* c = codes + ulong(row) * (K / 2) + block * 8;
  device T* o = out + ulong(row) * K + block * 16;
  for (uint i = 0; i < 8; i++) {
    const float hi = to_type(E2M1[c[i] >> 4] * scale, out), lo = to_type(E2M1[c[i] & 15] * scale, out);
    o[2 * i] = T(hi_first ? hi : lo);
    o[2 * i + 1] = T(hi_first ? lo : hi);
  }
}
template [[host_name("nvfp4_bfloat")]] kernel void nvfp4<bfloat>(device const uchar*, device const uchar*, device bfloat*, constant float&, constant uint&, constant uint&, uint2);
template [[host_name("nvfp4_float")]] kernel void nvfp4<float>(device const uchar*, device const uchar*, device float*, constant float&, constant uint&, constant uint&, uint2);
