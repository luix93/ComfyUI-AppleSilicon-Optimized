#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Router pooling. One thread per (head, query window): the softmax of its score row over the live key
// windows, summed over each key tile's 16 windows. Dead query windows write zeros.
kernel void router_pool(
    device const float* scores, device const int* live, device float* out,
    constant float& scale, constant uint& W,
    uint2 id [[thread_position_in_grid]]) {
  const uint tiles = W / 16;
  device const float* row = scores + (ulong(id.y) * W + id.x) * W;
  device float* o = out + (ulong(id.y) * W + id.x) * tiles;
  if (!live[id.x]) {
    for (uint t = 0; t < tiles; ++t) o[t] = 0.0f;
    return;
  }
  float m = -INFINITY;
  for (uint i = 0; i < W; ++i) {
    if (live[i]) m = max(m, row[i]);
  }
  float z = 0.0f;
  for (uint t = 0; t < tiles; ++t) {
    float s = 0.0f;
    for (uint g = 0; g < 16; ++g) {
      const uint i = t * 16 + g;
      if (live[i]) s += exp((row[i] - m) * scale);
    }
    o[t] = s;
    z += s;
  }
  const float r = 1.0f / z;
  for (uint t = 0; t < tiles; ++t) o[t] *= r;
}

// Layout gather: input rows (T, H, 128) to their layout rows of a zeroed (S, H, 128), one thread per
// layout element. `src` holds the input row of each layout row, -1 for padding.
kernel void to_layout3(
    device const DTYPE* q, device const DTYPE* k, device const DTYPE* v, device const int* src,
    device DTYPE* ql, device DTYPE* kl, device DTYPE* vl, constant uint& HD,
    uint id [[thread_position_in_grid]]) {
  const uint row = id / HD;
  const int s = src[row];
  if (s < 0) {
    ql[id] = DTYPE(0); kl[id] = DTYPE(0); vl[id] = DTYPE(0);
    return;
  }
  const ulong from = ulong(s) * HD + (id - row * HD);
  ql[id] = q[from]; kl[id] = k[from]; vl[id] = v[from];
}

// Fine result (fp32, layout rows) plus gate * coarse on the video rows, rounded once to the activation
// dtype and written back in input row order.
kernel void merge_scatter(
    device const float* fine, device const DTYPE* gate, device const float* coarse, device const long* pos,
    device DTYPE* out, constant uint& H, constant uint& blocks, constant uint& gate_rows,
    constant uint& prefix_rows,
    uint id [[thread_position_in_grid]]) {
  const uint d = id % 128;
  const uint h = (id / 128) % H;
  const uint r = id / (128 * H);
  const ulong slot = ulong(pos[r]);
  float x = fine[(slot * H + h) * 128 + d];
  if (r < gate_rows && slot >= prefix_rows) {
    const float g = float(gate[id]);
    const float c = coarse[(ulong(h) * blocks + slot / 128) * 128 + d];
    const float gc = g * c;
    x = x + gc;
  }
  out[id] = DTYPE(x);
}
