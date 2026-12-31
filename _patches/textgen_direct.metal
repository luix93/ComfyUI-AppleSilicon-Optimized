// Single-token decode directly from INT8 ConvRot weights, with the bytes of the BF16 path
// (see textgen_direct.py for what is matched and how it was established).
//
//   weight decode      : PyTorch's value is bfloat(sequential fp32 sum of q*s*H). The integer Hadamard here gives
//                        bfloat(float(sum q*H) * s), equal on ~99.92% of weights; `ex` lists the others per row.
//   matrix x vector    : PyTorch 2.15 `gemv_nt<bfloat, _, 8>`: lane l owns 8 values of every 256, strides of 1024
//                        are interleaved by 4, one fma chain per lane, simd_sum, one rounding.
//   RMS norm           : PyTorch's `rms_single_row` / `rms_looped` reduction and single rounding.
//   attention          : see query_keys and softmax_values.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline bfloat rte(float f) {
  uint u = as_type<uint>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return as_type<bfloat>(ushort(u >> 16));
}

#ifdef GROUP
constant float NORM = GROUP == 256 ? 0.0625f : GROUP == 64 ? 0.125f : 0.25f;
inline float4 round_bf(float4 v) { return float4(bfloat4(v)); }

// y = x @ H with H = H4 (x) H4 ..., H4[i][j] = j == 3 - i ? -1 : 1, over a block laid out 8 values per lane.
// One digit: p = x_i + x_(i^1), d = x_i - x_(i^1), y_i = p_i + d_(i^2).
template <typename T> inline void hadamard(thread T& a, thread T& b) {
  a = (a.x + a.y + a.z + a.w) - 2 * a.wzyx;
  b = (b.x + b.y + b.z + b.w) - 2 * b.wzyx;
  { const T p = a + b, d = simd_shuffle_xor(a - b, 1); a = p + d; b = p - d; }
#if GROUP >= 64
  { const T u = simd_shuffle_xor(a, 2), v = simd_shuffle_xor(b, 2);
    a = (a + u) + simd_shuffle_xor(a - u, 4); b = (b + v) + simd_shuffle_xor(b - v, 4); }
#endif
#if GROUP >= 256
  { const T u = simd_shuffle_xor(a, 8), v = simd_shuffle_xor(b, 8);
    a = (a + u) + simd_shuffle_xor(a - u, 16); b = (b + v) + simd_shuffle_xor(b - v, 16); }
#endif
}

#ifdef PLAIN
// A BF16 matrix: same product, no decode
typedef device const bfloat* Row;
inline Row row_at(Row w, ulong row, uint K) { return w + row * K; }
inline void blocks2(Row r, device const uchar*, device const float*, float, const uint c, const bool have0, const bool have1, thread float4* w, const uint K) {
  w[0] = have0 ? float4(*((device const packed_bfloat4*)(r + c))) : 0; w[1] = have0 ? float4(*((device const packed_bfloat4*)(r + c + 4))) : 0;
  w[2] = have1 ? float4(*((device const packed_bfloat4*)(r + c + 256))) : 0; w[3] = have1 ? float4(*((device const packed_bfloat4*)(r + c + 260))) : 0;
}
#elif defined(W4) || defined(W3)
// Grouped 3-bit and 4-bit codes: Kitchen decodes int8 = round(clamp(book[code] * s_rel)), rounds int8 * s_channel to
// BF16, then multiplies by H with fp32 accumulation. Sums of 256 such values (8 significant bits over 7 binades) are exact
// in fp32 in any order, so the fast transform gives the same numbers. `book` follows the N channel scales in `scale`.
typedef device const uchar* Row;
inline float e4m3(uint b) { const uint m = b & 0x7f; return m < 8 ? float(m) * 0x1p-9f : as_type<float>((m << 20) + (120u << 23)); }
#ifdef W3
inline Row row_at(Row w, ulong row, uint K) { return w + row * ((K / 8) * 3); }
inline float4 unpack3(const uint low, const uint high, device const float* book) {
  // Eight levels. Per group of four codes, low has four two-bit fields and
  // high supplies one extra bit to each field in increasing column order.
  const uint4 shift = uint4(0, 1, 2, 3);
  const uint4 code = ((uint4(low) >> (2u * shift)) & 3u) | (((uint4(high) >> shift) & 1u) << 2u);
  return float4(book[code.x], book[code.y], book[code.z], book[code.w]);
}
#else
inline Row row_at(Row w, ulong row, uint K) { return w + row * (K / 2); }
#endif
inline void block(Row r, device const uchar* rel, device const float* book, const float s, const uint c, const bool have, const uint K,
                  thread float4& lo, thread float4& hi) {
  lo = hi = 0;
  if (have) {
    const float g = e4m3(rel[c / 16]);
#ifdef W3
    // K/4 bytes of low bits then K/8 bytes of high bits. No W4 repack.
    const uint high = r[K / 4 + c / 8];
    const float4 p = unpack3(r[c / 4], high, book) * g;
    const float4 q = unpack3(r[c / 4 + 1], high >> 4, book) * g;
#else
    const uchar4 b = uchar4(*((device const packed_uchar4*)(r + c / 2)));
    const float4 p = float4(book[b.x & 15], book[b.x >> 4], book[b.y & 15], book[b.y >> 4]) * g;
    const float4 q = float4(book[b.z & 15], book[b.z >> 4], book[b.w & 15], book[b.w >> 4]) * g;
#endif
    lo = round_bf(clamp(rint(p), -127.0f, 127.0f) * s);
    hi = round_bf(clamp(rint(q), -127.0f, 127.0f) * s);
  }
  hadamard(lo, hi);
  lo = round_bf(lo * NORM); hi = round_bf(hi * NORM);
}
inline void blocks2(Row r, device const uchar* rel, device const float* book, const float s, const uint c, const bool have0, const bool have1,
                    thread float4* w, const uint K) {
  block(r, rel, book, s, c, have0, K, w[0], w[1]);
  block(r, rel, book, s, c + 256, have1, K, w[2], w[3]);
}
#else
// INT8 codes. Every int holds two weights, P = lo + 65536 * hi with |lo|, |hi| <= 127 * 256: adds act on both exactly.
typedef device const char* Row;
inline Row row_at(Row w, ulong row, uint K) { return w + row * K; }
inline float4 low(int4 p) { return float4(short4(p)); }
inline float4 high(int4 p) { return float4((p + 0x8000) >> 16); }
inline int4 load4(device const char* p) { return int4(*((device const packed_char4*)p)); }
inline void blocks2(Row r, device const uchar*, device const float*, float s, const uint c, const bool have0, const bool have1,
                    thread float4* w, const uint K) {
  s *= NORM;
  int4 lo = 0, hi = 0;
  if (have0) { lo = load4(r + c); hi = load4(r + c + 4); }
  if (have1) { lo += load4(r + c + 256) << 16; hi += load4(r + c + 260) << 16; }
  hadamard(lo, hi);
  w[0] = round_bf(low(lo) * s); w[1] = round_bf(low(hi) * s);
  w[2] = round_bf(high(lo) * s); w[3] = round_bf(high(hi) * s);
}
#endif

// One row: bfloat-rounded dot product, identical to gemv_nt on the BF16 weight. All 32 lanes call it together.
inline float row_dot(Row r, device const uchar* rel, device const float* book, device const bfloat* x, const float s,
                     device const uint* ex, uint e, const uint end, const uint K, const uint lane) {
  x += lane * 8;
  float acc = 0;
  for (uint base = 0; base < K; base += 1024, x += 1024) {
    float4 w[8];
    const uint nb = min(4u, (K - base + 255) / 256);
    const bool partial = K - base < 1024 && (K & 255) != 0;       // the last block may be short: lanes past K skip it
    for (uint b = 0; b < nb; b += 2) {
      const uint c = base + b * 256 + lane * 8;
      blocks2(r, rel, book, s, c, !partial || c < K, b + 1 < nb && (!partial || c + 256 < K), w + 2 * b, K);
    }
    for (; e < end; e++) {
      const uint v = ex[e], c = (v >> 16) - base;
      if (c >= 1024) break;
      if (((c >> 3) & 31) == lane) w[(c >> 8) * 2 + ((c >> 2) & 1)][c & 3] = float(as_type<bfloat>(ushort(v)));
    }
    if (base + 768 + lane * 8 < K) {     // gemv_nt interleaves while this lane still has four whole strides
      const float4 x0 = float4(*((device const packed_bfloat4*)x)), x1 = float4(*((device const packed_bfloat4*)(x + 4)));
      const float4 x2 = float4(*((device const packed_bfloat4*)(x + 256))), x3 = float4(*((device const packed_bfloat4*)(x + 260)));
      const float4 x4 = float4(*((device const packed_bfloat4*)(x + 512))), x5 = float4(*((device const packed_bfloat4*)(x + 516)));
      const float4 x6 = float4(*((device const packed_bfloat4*)(x + 768))), x7 = float4(*((device const packed_bfloat4*)(x + 772)));
      for (uint i = 0; i < 4; i++) {
        acc = fma(w[0][i], x0[i], acc); acc = fma(w[2][i], x2[i], acc);
        acc = fma(w[4][i], x4[i], acc); acc = fma(w[6][i], x6[i], acc);
      }
      for (uint i = 0; i < 4; i++) {
        acc = fma(w[1][i], x1[i], acc); acc = fma(w[3][i], x3[i], acc);
        acc = fma(w[5][i], x5[i], acc); acc = fma(w[7][i], x7[i], acc);
      }
    } else {
      for (uint b = 0; b < nb; b++)
        if (base + b * 256 + lane * 8 < K)
          for (uint i = 0; i < 8; i++) acc = fma(w[2 * b + (i >> 2)][i & 3], float(x[b * 256 + i]), acc);
    }
  }
  return simd_sum(acc);
}

// One weight: codes, group scales (3/4-bit only), channel scales followed by the codebook, correction offsets and entries.
#define WEIGHT(i) Row W##i, device const uchar* R##i, device const float* s##i, device const uint* o##i, device const uint* e##i
#define DOT(i, row, n) row_dot(row_at(W##i, row, K), R##i + ulong(row) * (K / 16), s##i + (n), x, s##i[row], \
                               e##i, o##i[row], o##i[(row) + 1], K, lane)
#define ROWS_ARGS constant uint& K, constant uint& N, \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// y = W x, or y = residual + W x (both values already rounded to BF16, as the two torch calls do)
kernel void gemv(WEIGHT(0), device const bfloat* x, device bfloat* y, device const bfloat* residual, constant uint& add, ROWS_ARGS) {
  const uint row = tg * nsg + sg;
  if (row >= N) return;
  const float t = DOT(0, row, N);
  if (lane == 0) {
    const bfloat o = bfloat(t);
    y[row] = add ? rte(float(residual[row]) + float(o)) : o;
  }
}

// Two or three products of one input in one dispatch; y = [0 | 1 | 2], N = N0 + N1 + N2
kernel void gemv3(WEIGHT(0), WEIGHT(1), WEIGHT(2), device const bfloat* x, device bfloat* y,
                  constant uint& N0, constant uint& N1, ROWS_ARGS) {
  const uint row = tg * nsg + sg;
  if (row >= N) return;
  const uint m = row < N0 ? 0 : row < N0 + N1 ? 1 : 2, r = row - (m == 0 ? 0 : m == 1 ? N0 : N0 + N1);
  const uint n = m == 0 ? N0 : m == 1 ? N1 : N - N0 - N1;
  Row W = m == 0 ? W0 : m == 1 ? W1 : W2;
  device const uchar* R = m == 0 ? R0 : m == 1 ? R1 : R2;
  device const float* s = m == 0 ? s0 : m == 1 ? s1 : s2;
  device const uint* o = m == 0 ? o0 : m == 1 ? o1 : o2;
  device const uint* e = m == 0 ? e0 : m == 1 ? e1 : e2;
  const float t = row_dot(row_at(W, r, K), R + ulong(r) * (K / 16), s + n, x, s[r], e, o[r], o[r + 1], K, lane);
  if (lane == 0) y[row] = bfloat(t);
}

// y = x W^T for S = 2..8 input rows (speculative decoding). PyTorch multiplies these on the matrix unit, whose additions are:
// eight accumulators, number c over channels 64 c + 512 i; in each, per 16 channels and for m = 0..3 in order,
// acc += (t[2m] + t[2m+1]) + (t[2m+8] + t[2m+9]); then the eight in order. Weights are decoded once for all rows.
// In the wide specialization each lane also contributes to row mine+8.
// Keep short blocks on the original 8-row allocation.
#ifndef VERIFY_BANKS
#define VERIFY_BANKS 1
#endif
kernel void gemm(WEIGHT(0), device const bfloat* x, device bfloat* y, constant uint& S, ROWS_ARGS) {
  threadgroup float4 share[4][8 * VERIFY_BANKS][16];
  const uint row = tg * nsg + sg;
  if (row >= N) return;
  Row r = row_at(W0, row, K);
  device const uchar* rel = R0 + ulong(row) * (K / 16);
  device const float* book = s0 + N;
  const float s = s0[row];
  uint e = o0[row];
  const uint end = o0[row + 1], group = lane / 8, mine = lane % 8;
  float acc[2 * VERIFY_BANKS] = {};
  for (uint base = 0; base < K; base += 512) {
    float4 w[4];
    const bool two = base + 256 < K;
    blocks2(r, rel, book, s, base + lane * 8, true, two, w, K);
    for (; e < end; e++) {
      const uint v = e0[e], c = (v >> 16) - base;
      if (c >= 512) break;
      if (((c >> 3) & 31) == lane) w[(c >> 8) * 2 + ((c >> 2) & 1)][c & 3] = float(as_type<bfloat>(ushort(v)));
    }
    for (uint b = 0; b < (two ? 2u : 1u); b++) {
      const uint c = base + b * 256 + lane * 8;
      for (uint i = 0; i < S; i++) {
        device const packed_bfloat4* v = (device const packed_bfloat4*)(x + i * K + c);
        const float4 t0 = w[2 * b] * float4(bfloat4(v[0])), t1 = w[2 * b + 1] * float4(bfloat4(v[1]));
        const float4 p = float4(t0.xz + t0.yw, t1.xz + t1.yw);
        const float4 q = p + simd_shuffle_xor(p, 1);
        if ((lane & 1) == 0) share[sg][i][lane / 2] = q;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint bank = 0; bank < VERIFY_BANKS; ++bank) {
        const uint i = mine + 8 * bank, slot = 2 * bank + b;
        if (i < S) for (uint j = 0; j < 4; j++) {
          const float4 q = share[sg][i][group * 4 + j];
          acc[slot] = (((acc[slot] + q.x) + q.y) + q.z) + q.w;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint bank = 0; bank < VERIFY_BANKS; ++bank) {
    const uint i = mine + 8 * bank;
    if (i < S) share[sg][i][group] = float4(acc[2 * bank], acc[2 * bank + 1], 0, 0);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < S) {
    float t = share[sg][lane][0].x;
    for (uint c = 1; c < 8; c++) t += c < 4 ? share[sg][lane][c].x : share[sg][lane][c - 4].y;
    y[ulong(lane) * N + row] = bfloat(t);
  }
}

// silu(gate) * up, the activation read from a table torch filled over all BF16 inputs
kernel void swiglu(WEIGHT(0), WEIGHT(1), device const bfloat* x, device bfloat* y, device const bfloat* lut, ROWS_ARGS) {
  const uint row = tg * nsg + sg;
  if (row >= N) return;
  const float g = DOT(0, row, N), u = DOT(1, row, N);
  if (lane == 0) y[row] = rte(float(lut[as_type<ushort>(bfloat(g))]) * float(bfloat(u)));
}

// The whole matrix with row_dot's arithmetic and no correction list: what the list is built against
kernel void decode(Row W, device const uchar* R, device const float* scale, device const float* book, device bfloat* out, constant uint& K,
                   uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint c = g.x * 256 + lane * 8;
  float4 w[4];
  blocks2(row_at(W, g.y, K), R + ulong(g.y) * (K / 16), book, scale[g.y], c, c < K, false, w, K);
  if (c >= K) return;
  const ulong at = ulong(g.y) * K + c;
  for (uint i = 0; i < 4; i++) { out[at + i] = bfloat(w[0][i]); out[at + 4 + i] = bfloat(w[1][i]); }
}
#else

// PyTorch's fused RMS norm over one row: threads of 4 values, 1024 threads looping when D > 4096
kernel void rms_row(device const bfloat* x, device const bfloat* w, device bfloat* y, constant float& eps, constant uint& D,
                    uint lid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint size [[threads_per_threadgroup]]) {
  threadgroup float inv[1];
  threadgroup float sums[32];
  float acc = 0;
  for (uint at = lid * 4; at < D; at += size * 4)
    for (uint i = 0; i < 4; i++) if (at + i < D) { const float v = float(x[at + i]); acc = fma(v, v, acc); }
  acc = simd_sum(acc);
  if (sg == 0) sums[lane] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) sums[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    acc = simd_sum(sums[lane]);
    if (lane == 0) inv[0] = precise::rsqrt(acc / float(D) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint at = lid * 4; at < D; at += size * 4)
    for (uint i = 0; i < 4; i++) if (at + i < D) y[at + i] = rte((float(x[at + i]) * inv[0]) * float(w[at + i]));
}

// q/k RMS norm + split-half RoPE; q goes to oq, k and the plain v into the key/value cache at `index`.
// One simdgroup per head: HQ query heads, then HK key heads, then HK value heads, 128 values each.
kernel void rope_write(device const bfloat* qkv, device const bfloat* qw, device const bfloat* kw, device const float* R,
                       device bfloat* oq, device bfloat* key, device bfloat* value, constant float& eps,
                       constant uint& HQ, constant uint& HK, constant uint& cap, constant uint& index,
                       uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device const bfloat* x = qkv + head * 128;
  const uint d = lane * 4;
  if (head >= HQ + HK) {
    device bfloat* out = value + (ulong(head - HQ - HK) * cap + index) * 128;
    for (uint j = 0; j < 4; j++) out[d + j] = x[d + j];
    return;
  }
  const bool isq = head < HQ;
  device const bfloat* w = isq ? qw : kw;
  device bfloat* out = isq ? oq + head * 128 : key + (ulong(head - HQ) * cap + index) * 128;
  float a[4], sum = 0;
  for (uint j = 0; j < 4; j++) { a[j] = float(x[d + j]); sum = fma(a[j], a[j], sum); }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.f + eps);
  for (uint j = 0; j < 4; j++) {
    const float n = float(rte((a[j] * inv) * float(w[d + j])));
    const float other = simd_shuffle_xor(n, 16);
    const uint c = (d + j) % 64;
    const float na = d < 64 ? n : other, nb = d < 64 ? other : n;
    // out = x * diagonal, then addcmul of the off-diagonal: fp32, one rounding at the end
    const float pa = na * R[c * 4 + (d < 64 ? 0 : 2)], pb = nb * R[c * 4 + (d < 64 ? 1 : 3)];
    out[d + j] = rte(pa + pb);
  }
}

// Q x K^T for one query row per head, scaled: sim [HQ, L], BF16. For BF16 and more than 128 keys PyTorch's product runs on
// the matrix unit, whose additions are (measured with three-term probes, see docs/kernel-reference.md):
//   per 16 channels, for m = 0..3 in order: acc += (t[2m] + t[2m+1]) + (t[2m+8] + t[2m+9])
//   channels 0-63 and 64-127 have their own accumulators, added at the end.
// Up to 128 keys it runs on the shader cores: 32 chains of 4 consecutive channels, then an adjacent tree.
// Products of two BF16 values are exact in fp32, so the order is all there is to match. `scale` is a second BF16 rounding.
constant uint MAX_GROUPS = 4;
kernel void query_keys(device const bfloat* q [[buffer(0)]], device const bfloat* key [[buffer(1)]], device bfloat* sim [[buffer(2)]],
                       constant uint& L [[buffer(3)]], constant uint& cap [[buffer(4)]], constant uint& groups [[buffer(5)]],
                       constant float& scale [[buffer(6)]], uint2 at [[thread_position_in_grid]]) {
  const uint j = at.x, hk = at.y;
  device const packed_bfloat4* k = (device const packed_bfloat4*)(key + (ulong(hk) * cap + j) * 128);
  device const packed_bfloat4* Q = (device const packed_bfloat4*)(q + ulong(hk) * groups * 128);
  if (L <= 128) {
    for (uint r = 0; r < groups; r++) {
      float l[32];
      for (uint b = 0; b < 32; b++) {
        const float4 t = float4(bfloat4(Q[r * 32 + b])) * float4(bfloat4(k[b]));
        l[b] = ((t.x + t.y) + t.z) + t.w;
      }
      for (uint n = 16; n >= 1; n >>= 1)
        for (uint i = 0; i < n; i++) l[i] = l[2 * i] + l[2 * i + 1];
      sim[(ulong(hk) * groups + r) * L + j] = rte(float(rte(l[0])) * scale);
    }
    return;
  }
  float acc[MAX_GROUPS][2];
  for (uint r = 0; r < groups; r++) acc[r][0] = acc[r][1] = 0;
  for (uint b = 0; b < 8; b++) {
    const float4 k0 = float4(bfloat4(k[b * 4])), k1 = float4(bfloat4(k[b * 4 + 1]));
    const float4 k2 = float4(bfloat4(k[b * 4 + 2])), k3 = float4(bfloat4(k[b * 4 + 3]));
    for (uint r = 0; r < groups; r++) {
      device const packed_bfloat4* qr = Q + r * 32 + b * 4;
      const float4 t0 = float4(bfloat4(qr[0])) * k0, t1 = float4(bfloat4(qr[1])) * k1;
      const float4 t2 = float4(bfloat4(qr[2])) * k2, t3 = float4(bfloat4(qr[3])) * k3;
      const float2 u = (t0.xz + t0.yw) + (t2.xz + t2.yw), v = (t1.xz + t1.yw) + (t3.xz + t3.yw);
      acc[r][b >> 2] = (((acc[r][b >> 2] + u.x) + u.y) + v.x) + v.y;
    }
  }
  for (uint r = 0; r < groups; r++)
    sim[(ulong(hk) * groups + r) * L + j] = rte(float(rte(acc[r][0] + acc[r][1])) * scale);
}

// softmax over L keys, then P x V, for one query row per head. Softmax keeps the reduction PyTorch 2.15 picks for
// [HQ, 1, L]: 32 lanes (L <= 1024), 256 lanes with a halving tree (L <= 2048), or chunks of 256 lanes combined by
// their maxima. P x V: 32, 64 or 128 interleaved chains, simd_sum over 32, the partial sums in order. 256 threads per head.
inline float group_sum(threadgroup float* shared, float v, uint sg, uint lane, uint nsg) {
  const float s = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) shared[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float t = simd_sum(lane < nsg ? shared[lane] : 0.0f);
  return t;
}
kernel void softmax_values(device const bfloat* S [[buffer(0)]], device const bfloat* value [[buffer(1)]], device bfloat* y [[buffer(2)]],
                           constant uint& L [[buffer(3)]], constant uint& cap [[buffer(4)]], constant uint& groups [[buffer(5)]],
                           constant uint& chunks [[buffer(6)]],
                           uint head [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float shared[256];
  device const bfloat* s = S + ulong(head) * L;
  float top = -INFINITY, total = 0;
  if (L <= 2048) {
    for (uint j = tid; j < L; j += 256) top = max(top, float(s[j]));
    top = simd_max(top);
    if (lane == 0) shared[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_max(lane < 8 ? shared[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (L <= 1024) {
      for (uint j = lane; j < L; j += 32) total += precise::exp(float(s[j]) - top);
      total = simd_sum(total);
    } else {
      for (uint j = tid; j < L; j += 256) total += precise::exp(float(s[j]) - top);
      shared[tid] = total;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint h = 128; h > 0; h /= 2) {
        if (tid < h) shared[tid] += shared[tid + h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      total = shared[0];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    float2 part[32];
    const uint size = (L + chunks - 1) / chunks;
    for (uint c = 0; c < chunks; c++) {
      const uint begin = c * size, end = min(begin + size, L);
      float m = -INFINITY, t = 0;
      for (uint j = begin + tid; j < end; j += 256) m = max(m, float(s[j]));
      m = simd_max(m);
      if (lane == 0) shared[sg] = m;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      m = simd_max(lane < 8 ? shared[lane] : -INFINITY);
      for (uint j = begin + tid; j < end; j += 256) t += precise::exp(float(s[j]) - m);
      part[c] = float2(m, group_sum(shared, t, sg, lane, 8));
      top = max(top, m);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    total = group_sum(shared, tid < chunks ? part[tid].y * precise::exp(part[tid].x - top) : 0.0f, sg, lane, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float norm = 1.0f / total;
  const uint c0 = (sg / 4) * 64, j0 = (sg % 4) * 32 + lane;
  device const bfloat* v = value + ulong(head / groups) * cap * 128 + c0;
  float4 acc[16];
  for (uint b = 0; b < 16; b++) acc[b] = 0;
  const uint lanes = L <= 64 ? 32 : L <= 128 ? 64 : 128;      // PyTorch spreads the keys over 1, 2 or 4 simdgroups
  for (uint j = j0 < lanes ? j0 : L; j < L; j += lanes) {
    const float p = float(rte(precise::exp(float(s[j]) - top) * norm));
    device const packed_bfloat4* r = (device const packed_bfloat4*)(v + ulong(j) * 128);
    for (uint b = 0; b < 16; b++) acc[b] = fma(float4(bfloat4(r[b])), p, acc[b]);
  }
  threadgroup float sums[8][64];
  for (uint b = 0; b < 16; b++) {
    const float4 t = simd_sum(acc[b]);
    if (lane == b) for (uint i = 0; i < 4; i++) sums[sg][b * 4 + i] = t[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg % 4 == 0) for (uint c = lane; c < 64; c += 32) {
    float t = sums[sg][c];
    for (uint i = 1; i < lanes / 32; i++) t += sums[sg + i][c];
    y[head * 128 + c0 + c] = rte(t);
  }
}

// One 32-bit checksum per row of codes (and group scales): every word has an odd multiplier, so any single change shows
kernel void checksum(device const uint* q, device const uint* rel, device const uint* scale, device uint* out, constant uint& words,
                     constant uint& rel_words, uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint h = 0;
  device const uint* r = q + ulong(tg) * words;
  for (uint i = lane; i < words; i += 32) h += r[i] * (i * 0x9e3779b2u + 1u);
  device const uint* g = rel + ulong(tg) * rel_words;
  for (uint i = lane; i < rel_words; i += 32) h += g[i] * ((i + words) * 0x9e3779b2u + 1u);
  h = simd_sum(h);
  if (lane == 0) out[tg] = h + scale[tg] * 0x85ebca6bu;
}
#endif
