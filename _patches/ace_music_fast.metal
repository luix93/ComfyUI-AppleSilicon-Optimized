// ACE Music Flash language model: one token through the looped Qwen3.5 stack, with the bytes of the PyTorch
// operations ComfyUI issues (see ace_music_fast.py).
//
// Orders reproduced (PyTorch 2.15 kernels/ReduceOps.metal, unless noted):
//   sum over a middle axis of 128 : 32 workers of 4 rows in sequence, then the halves are folded: 16, 8, 4, 2, 1 apart
//   mean over a last axis of 128  : 32 lanes of 4 in sequence, simd_sum
//   sum over one row of 2048      : 256 threads of 8 in sequence, simd_sum, simd_sum
//   einsum "bhk,bhkv->bhv", K 128 : 64 lanes, lane j = fma(a[j+64], b[j+64], a[j]*b[j]), adjacent tree (measured)
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline bfloat rte(float f) {
  uint u = as_type<uint>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return as_type<bfloat>(ushort(u >> 16));
}
inline float log1p_torch(float x) {
  const float xp1 = 1.0f + x;
  if (xp1 == 1.0f) return x;
  float rc = precise::log(xp1);
  if (x > -.5f && x < .5f) rc *= x / (xp1 - 1.0f);
  return rc;
}
inline float clamp_min(float x) { return x < 1e-12f ? 1e-12f : x; }
inline float tree16(thread const float4* t) {
  const float2 a = t[0].xz + t[0].yw, b = t[1].xz + t[1].yw, c = t[2].xz + t[2].yw, d = t[3].xz + t[3].yw;
  return ((a.x + a.y) + (b.x + b.y)) + ((c.x + c.y) + (d.x + d.y));
}
inline float fold(float v) {                       // ReduceOps' shared-memory halving tree over 32 workers
  for (ushort off = 16; off > 0; off >>= 1) v += simd_shuffle_down(v, off);
  return simd_broadcast_first(v);
}

// The gated-delta layer between its input and output projections: causal conv, gates, delta rule, RMS norm, gate.
// One threadgroup per head, one thread per state column. The state is committed at once: nothing is ever rolled back.
kernel void delta_step(device const bfloat* proj,        // [3 * H * 128 + H * 128]: q, k, v channels, then the gate z
                       device bfloat* conv_state,        // [3 * H * 128, 3], oldest first
                       device const bfloat* conv_w,      // [3 * H * 128, 4]
                       device const bfloat* ab,          // [2 * H]: decay logits, beta logits
                       device const float* dt_bias, device const float* g_decay,
                       device float* state,              // [H, 128, 128]
                       device const bfloat* norm_w, device const bfloat* lut_conv, device const bfloat* lut_sigmoid,
                       device const bfloat* lut_silu, device bfloat* out,
                       constant float& scale, constant float& eps, constant float& zero, constant uint& H,
                       uint h [[threadgroup_position_in_grid]], uint v [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qq[128], kk[128], rows[128];
  const uint KD = H * 128;
  float val = 0;
  for (uint part = 0; part < 3; part++) {
    const uint c = part * KD + h * 128 + v;
    const bfloat p = proj[c], w0 = conv_state[c * 3], w1 = conv_state[c * 3 + 1], w2 = conv_state[c * 3 + 2];
    const float4 w = float4(bfloat4(*((device const packed_bfloat4*)(conv_w + c * 4))));
    const float acc = (float(p) * w.w + float(w2) * w.z) + (float(w1) * w.y + float(w0) * w.x);
    conv_state[c * 3] = w1; conv_state[c * 3 + 1] = w2; conv_state[c * 3 + 2] = p;
    const float o = float(lut_conv[as_type<ushort>(rte(acc))]);
    if (part == 0) qq[v] = o; else if (part == 1) kk[v] = o; else val = o;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint y = lane * 4;
  float sq = 0, sk = 0;
  for (uint i = 0; i < 4; i++) { sq += qq[y + i] * qq[y + i]; sk += kk[y + i] * kk[y + i]; }
  const float nq = clamp_min(precise::sqrt(fold(sq))), nk = clamp_min(precise::sqrt(fold(sk)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  qq[v] = qq[v] / nq * scale;
  kk[v] = kk[v] / nk;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float aa = float(ab[h]) + dt_bias[h];
  const float sp = aa > 20.0f ? aa : log1p_torch(precise::exp(aa));
  const float dec = precise::exp(g_decay[h] * sp);
  const float bet = float(lut_sigmoid[as_type<ushort>(ab[H + h])]);
  device float* col = state + h * 128 * 128 + v;
  threadgroup const float4* K = (threadgroup const float4*)kk;
  threadgroup const float4* Q = (threadgroup const float4*)qq;
  float4 t[4];
  for (uint i = 0; i < 16; i++) {
    device float* a = col + i * 512;
    device float* b = a + 64 * 128;
    const float4 sa = float4(a[0], a[128], a[256], a[384]) * dec, sb = float4(b[0], b[128], b[256], b[384]) * dec;
    const float4 l = fma(K[i + 16], sb, K[i] * sa);
    t[i >> 2][i & 3] = (l.x + l.y) + (l.z + l.w);
  }
  const float delta = (val - tree16(t)) * bet;
  for (uint i = 0; i < 16; i++) {
    device float* a = col + i * 512;
    device float* b = a + 64 * 128;
    const float4 na = float4(a[0], a[128], a[256], a[384]) * dec + K[i] * delta;
    const float4 nb = float4(b[0], b[128], b[256], b[384]) * dec + K[i + 16] * delta;
    const float4 l = fma(Q[i + 16], nb, Q[i] * na);
    t[i >> 2][i & 3] = (l.x + l.y) + (l.z + l.w);
    for (uint j = 0; j < 4; j++) { a[j * 128] = na[j] + zero; b[j * 128] = nb[j] + zero; }
  }
  rows[v] = float(rte(tree16(t)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float a0 = rows[lane], a1 = rows[lane + 32], a2 = rows[lane + 64], a3 = rows[lane + 96];
  const float mean = simd_sum(((a0 * a0 + a1 * a1) + a2 * a2) + a3 * a3) / 128.0f;
  const float rstd = 1.0f / precise::sqrt(mean + eps);
  const bfloat yv = rte(rows[v] * rstd * float(norm_w[v]));
  const bfloat gate = lut_silu[as_type<ushort>(proj[3 * KD + h * 128 + v])];
  out[h * 128 + v] = rte(float(yv) * float(gate));
}

// Token and loop-position rows
kernel void rows(device const bfloat* table, device const long* token, device const bfloat* initial, device const int* pos,
                 device bfloat* x, device bfloat* loop_in, constant uint& K, uint i [[thread_position_in_grid]]) {
  x[i] = table[ulong(token[0]) * K + i];
  loop_in[i] = initial[ulong(pos[0]) * K + i];
}

// What a pass of the loop adds at its start: value - projection of value onto write, plus write
inline float reduce2048(threadgroup float* shared, float v, uint sg, uint lane) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) shared[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v = simd_sum(lane < 8 ? shared[lane] : 0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return v;
}
kernel void inject(device bfloat* x, device const bfloat* proj, device const bfloat* scale, device const bfloat* loop_in,
                   device const bfloat* decay, device bfloat* write, device float* norm, constant uint& first,
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float shared[8];
  const uint at = tid * 8;
  float w[8], val[8], acc = 0, n;
  if (first) {
    for (uint i = 0; i < 8; i++) {
      const bfloat t = rte(float(proj[at + i]) * float(scale[at + i]));
      write[at + i] = t;
      w[i] = float(t);
      acc = i == 0 ? w[i] * w[i] : acc + w[i] * w[i];
    }
    n = reduce2048(shared, acc, sg, lane) + 1e-6f;
    if (tid == 0) norm[0] = n;
  } else {
    for (uint i = 0; i < 8; i++) w[i] = float(write[at + i]);
    n = norm[0];
  }
  device const bfloat* source = first ? loop_in : (device const bfloat*)x;
  for (uint i = 0; i < 8; i++) {
    val[i] = float(rte(float(source[at + i]) * float(decay[at + i])));
    acc = i == 0 ? val[i] * w[i] : acc + val[i] * w[i];
  }
  const float ratio = reduce2048(shared, acc, sg, lane) / n;
  for (uint i = 0; i < 8; i++) x[at + i] = rte(float(rte(val[i] - ratio * w[i])) + w[i]);
}

// ---- gated attention, one query token (8 query heads, 2 key/value heads, 256 channels) ----
// Kitchen's stand-in works in FP32 over the whole cache with a mask. Only keys below `pos` + 1 contribute, but the
// sums keep the layout PyTorch picks for the full capacity.

// q/k RMS norm, RoPE on the first 64 channels, key/value write. One threadgroup per head: 8 q, 2 k, 2 v.
kernel void attention_in(device const bfloat* qkv, device const bfloat* qw, device const bfloat* kw, device const float* rope,
                         device const int* pos, device bfloat* q, device bfloat* key, device bfloat* value,
                         constant float& eps, constant uint& cap,
                         uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float shared[2], rot[64];
  const uint d = tid * 4, at = uint(pos[0]);
  device const bfloat* x = head < 8 ? qkv + head * 512 : qkv + 4096 + (head - 8) * 256;
  if (head >= 10) {
    device bfloat* out = value + (ulong(head - 10) * cap + at) * 256;
    for (uint j = 0; j < 4; j++) out[d + j] = x[d + j];
    return;
  }
  device const bfloat* w = head < 8 ? qw : kw;
  device bfloat* out = head < 8 ? q + head * 256 : key + (ulong(head - 8) * cap + at) * 256;
  float sum = 0;
  for (uint j = 0; j < 4; j++) { const float a = float(x[d + j]); sum = fma(a, a, sum); }
  sum = simd_sum(sum);
  if (lane == 0) shared[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::rsqrt(simd_sum(lane < 2 ? shared[lane] : 0.0f) / 256.f + eps);
  float n[4];
  for (uint j = 0; j < 4; j++) {
    n[j] = float(rte((float(x[d + j]) * inv) * float(w[d + j])));
    if (d < 64) rot[d + j] = n[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float* R = rope + ulong(at) * 128;
  for (uint j = 0; j < 4; j++) {
    const uint i = d + j, c = i % 32;
    if (i >= 64) { out[i] = bfloat(n[j]); continue; }
    const bool first = i < 32;
    const float pa = rot[c] * R[c * 4 + (first ? 0 : 2)], pb = rot[c + 32] * R[c * 4 + (first ? 1 : 3)];
    out[i] = rte(pa + pb);
  }
}

// Q x K^T / 16: 32 lanes, lane b = dot4 of channels 4b.. + dot4 of channels 128 + 4b.., adjacent tree
kernel void attention_scores(device const bfloat* q, device const bfloat* key, device float* scores, device const int* pos,
                             constant uint& cap, uint2 at [[thread_position_in_grid]]) {
  const uint j = at.x, hk = at.y;
  if (j > uint(pos[0])) return;
  device const packed_bfloat4* k = (device const packed_bfloat4*)(key + (ulong(hk) * cap + j) * 256);
  device const packed_bfloat4* Q = (device const packed_bfloat4*)(q + hk * 1024);
  float4 l[4][8];
  for (uint b = 0; b < 32; b++) {
    const float4 k0 = float4(bfloat4(k[b])), k1 = float4(bfloat4(k[b + 32]));
    for (uint r = 0; r < 4; r++) {
      const float4 s = float4(bfloat4(Q[r * 64 + b])) * k0, t = float4(bfloat4(Q[r * 64 + b + 32])) * k1;
      l[r][b >> 2][b & 3] = (((s.x + s.y) + s.z) + s.w) + (((t.x + t.y) + t.z) + t.w);
    }
  }
  for (uint r = 0; r < 4; r++)
    scores[ulong(hk * 4 + r) * cap + j] = (tree16(l[r]) + tree16(l[r] + 4)) * 0.0625f;
}

// log-sum-exp over the cache: one value per query head. 512 threads.
kernel void attention_lse(device const float* scores, device float* lse, device const int* pos, constant uint& cap,
                          constant uint& segs, constant uint& seg_len,
                          uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[1024];
  device const float* s = scores + ulong(head) * cap;
  const uint L = uint(pos[0]) + 1;
  float top = -INFINITY;
  for (uint j = tid; j < L; j += 512) top = max(top, s[j]);
  top = simd_max(top);
  if (lane == 0) part[sg] = top;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  top = simd_max(lane < 16 ? part[lane] : -INFINITY);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = segs > 1 ? segs : cap;
  if (segs > 1) {       // first pass: `segs` partial sums of seg_len values, folded 16, 8, 4, 2, 1 apart
    for (uint g = sg; g < segs; g += 16) {
      const uint begin = g * seg_len, end = min(begin + seg_len, L);
      float v = 0;
      for (uint j = begin + lane; j < end; j += 32) v += precise::exp(s[j] - top);
      for (ushort off = 16; off > 0; off >>= 1) v += simd_shuffle_down(v, off);
      if (lane == 0) part[g] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0) {        // 32 lanes of 8 chains
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint whole = (n / 256) * 256;
    for (uint b = lane * 8; b < whole; b += 256)
      for (uint i = 0; i < 8; i++) {
        const uint j = b + i;
        acc[i] += segs > 1 ? part[j] : j < L ? precise::exp(s[j] - top) : 0.0f;
      }
    for (uint j = whole + lane; j < n; j += 32) acc[0] += segs > 1 ? part[j] : j < L ? precise::exp(s[j] - top) : 0.0f;
    float v = acc[0];
    for (uint i = 1; i < 8; i++) v += acc[i];
    v = simd_sum(v);
    if (lane == 0) lse[head] = precise::log(v) + top;
  }
}

// P x V and the sigmoid gate. Per output channel: 512 interleaved chains over the keys, simd_sum, the 16 partials in order.
// One threadgroup of 512 threads per (head, 64 channels).
kernel void attention_out(device const float* scores, device const float* lse, device const bfloat* value, device const bfloat* qkv,
                          device const bfloat* lut_sigmoid, device bfloat* out, device const int* pos, constant uint& cap,
                          constant uint& lanes,
                          uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[16][64];
  const uint head = g.y, c0 = g.x * 64, L = uint(pos[0]) + 1;
  device const float* s = scores + ulong(head) * cap;
  device const bfloat* v = value + ulong(head / 4) * cap * 256 + c0;
  const float norm = lse[head];
  float4 acc[16];
  for (uint b = 0; b < 16; b++) acc[b] = 0;
  for (uint j = tid < lanes ? tid : L; j < L; j += lanes) {
    const float p = precise::exp(s[j] - norm);
    device const packed_bfloat4* r = (device const packed_bfloat4*)(v + ulong(j) * 256);
    for (uint b = 0; b < 16; b++) acc[b] = fma(float4(bfloat4(r[b])), p, acc[b]);
  }
  for (uint b = 0; b < 16; b++) {
    const float4 t = simd_sum(acc[b]);
    if (lane == b) for (uint i = 0; i < 4; i++) sums[sg][b * 4 + i] = t[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 64) {
    float t = sums[0][tid];
    for (uint i = 1; i < lanes / 32; i++) t += sums[i][tid];
    const bfloat gate = lut_sigmoid[as_type<ushort>(qkv[head * 512 + 256 + c0 + tid])];
    out[head * 256 + c0 + tid] = rte(float(rte(t)) * float(gate));
  }
}

// Audio decoder activation on FP16: x + beta * sin(alpha * x)^2, each operation rounded to FP16 as the five torch calls do.
// `lut` holds sin(p)^2 for every FP16 p. The channel of element i is (i / inner) % width.
kernel void snake(device const half* x, device const half* alpha, device const half* beta, device const half* lut, device half* y,
                  constant uint& inner, constant uint& width, uint i [[thread_position_in_grid]]) {
  const uint c = (i / inner) % width;
  const half v = x[i], p = v * alpha[c];
  const half s = lut[as_type<ushort>(p)] * beta[c];
  y[i] = s + v;
}
