// Qwen3.5 gated-delta decode step in two kernels, bit-for-bit the PyTorch operations
// ComfyUI Kitchen's stand-in issues on MPS (see qwen35_decode.py for what is matched and how).
//
// Orders and functions reproduced, each measured against the MPS op on this build:
//   einsum "bhk,bhkv->bhv", K = 128 : 64 lanes, lane j = fma(a[j+64], b[j+64], a[j]*b[j]), adjacent tree
//   mean over the last axis, 128    : 32 lanes summed in sequence, adjacent tree, / 128
//   sum over 4 taps                 : (t0 + t1) + (t2 + t3)
//   exp, log, sqrt                  : metal::precise;  rsqrt = 1 / sqrt
//   softplus                        : x > 20 ? x : log1p(exp(x)), log1p as in PyTorch's c10/metal/utils.h
//   sigmoid, silu, conv activation  : lookup tables over all BF16 inputs, filled by PyTorch itself
//   BF16 product                    : fp32 product, one round-to-nearest-even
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

inline float clamp_min(float x) { return x < 1e-12f ? 1e-12f : x; }   // keeps NaN, as torch.clamp does

inline float dot128(thread const float* a, thread const float* b) {
  float l[64];
  for (uint j = 0; j < 64; j++) l[j] = fma(a[j + 64], b[j + 64], a[j] * b[j]);
  for (uint n = 32; n >= 1; n >>= 1)
    for (uint j = 0; j < n; j++) l[j] = l[2 * j] + l[2 * j + 1];
  return l[0];
}

// One thread per channel. ctl = {pending, parity, slot[SM], parent[SM], prog[SM]}, SM = 8 or 16 slots.
kernel void conv_step(device const bfloat* proj,       // [S, C]
                      device bfloat* conv_state,       // [C, W]
                      device const bfloat* conv_w,     // [C, 4]
                      device bfloat* proj_buf,         // [2, SM, C]
                      device bfloat* qkv_buf,          // [2, C, SM]
                      device float* qk32,              // [QK, S]: fp32 copy of the q and k rows
                      device const int* ctl,
                      device const bfloat* lut,        // y / (1 + exp(-y)) by BF16 bits
                      constant uint& C, constant uint& S, constant uint& W, constant uint& QK, constant uint& SM,
                      uint c [[thread_position_in_grid]]) {
  if (c >= C) return;
  const int pending = ctl[0];
  const uint parity = uint(ctl[1]), other = 1u - parity;
  bfloat comb[19];
  for (uint j = 0; j < W; j++) comb[j] = conv_state[c * W + j];
  for (int i = 0; i < pending; i++) comb[W + uint(i)] = proj_buf[(other * SM + uint(ctl[2 + i])) * C + c];
  float win[19];
  // committed window = the last W of [conv_state, the accepted previous rows]
  for (uint j = 0; j < W; j++) {
    const bfloat b = comb[uint(pending) + j];
    conv_state[c * W + j] = b;
    win[j] = float(b);
  }
  for (uint s = 0; s < S; s++) {
    const bfloat p = proj[s * C + c];
    win[W + s] = float(p);
    proj_buf[(parity * SM + s) * C + c] = p;
  }
  for (uint s = 0; s < S; s++) {
    // tap d of row s: its own projection, then its ancestors through parent[], then the
    // committed window, newest first; the weights are applied flipped
    float t[4];
    int p = int(s), missing = 0;
    t[0] = win[W + s] * float(conv_w[c * 4u + 3u]);
    for (uint d = 1; d < 4; d++) {
      p = p >= 0 ? ctl[2 + int(SM) + p] : -1;
      if (p < 0) missing++;
      const int idx = p >= 0 ? int(W) + p : int(W) - missing;
      t[d] = win[idx] * float(conv_w[c * 4u + 3u - d]);
    }
    const float acc = (t[0] + t[1]) + (t[2] + t[3]);
    const bfloat o = lut[as_type<ushort>(rte(acc))];
    qkv_buf[(parity * C + c) * SM + s] = o;
    if (c < QK) qk32[c * S + s] = float(o);
  }
}

// One threadgroup per value head, one thread per state column (DK = DV = 128).
kernel void delta_decode(device float* state,              // [Hv, 128, 128]
                         device const bfloat* qkv_buf,     // [2, C, SM]
                         device float* gates_buf,          // [2, SM, Hv, 2]
                         device float* sumsq_buf,          // [2, SM, Hk, 2]
                         device const float* ss,           // [2 * Hk, S]: sums of squares, q heads then k heads
                         device const bfloat* a_logit,     // [S, Hv]
                         device const bfloat* b_logit,     // [S, Hv]
                         device const float* dt_bias,      // [Hv]
                         device const float* g_decay,      // [Hv]
                         device const bfloat* z,           // [S, Hv * 128]
                         device const bfloat* norm_w,      // [128]
                         device const bfloat* lut_sigmoid,
                         device const bfloat* lut_silu,
                         device const int* ctl,
                         device bfloat* out,               // [S, Hv, 128]
                         constant uint& S, constant uint& Hk, constant uint& groups,
                         constant float& scale, constant float& eps, constant float& zero, constant uint& SM,
                         uint h [[threadgroup_position_in_grid]],
                         uint v [[thread_index_in_threadgroup]]) {
  threadgroup float rows[16 * 128];
  const uint Hv = Hk * groups, KD = Hk * 128u, C = 2u * KD + Hv * 128u, hk = h / groups;
  const int pending = ctl[0];
  const uint parity = uint(ctl[1]), other = 1u - parity;
  float col[128], ncol[128], kk[128], qq[128];
  for (uint k = 0; k < 128; k++) col[k] = state[(h * 128u + k) * 128u + v];

  // replay the accepted rows of the previous step into the committed state
  for (int i = 0; i < pending; i++) {
    const uint slot = uint(ctl[2 + i]);
    const float n = clamp_min(precise::sqrt(sumsq_buf[((other * SM + slot) * Hk + hk) * 2u + 1u]));
    for (uint k = 0; k < 128; k++) kk[k] = float(qkv_buf[(other * C + KD + hk * 128u + k) * SM + slot]) / n;
    const float dec = gates_buf[((other * SM + slot) * Hv + h) * 2u];
    const float bet = gates_buf[((other * SM + slot) * Hv + h) * 2u + 1u];
    const float val = float(qkv_buf[(other * C + 2u * KD + h * 128u + v) * SM + slot]);
    for (uint k = 0; k < 128; k++) ncol[k] = col[k] * dec;
    const float delta = (val - dot128(kk, ncol)) * bet;
    for (uint k = 0; k < 128; k++) col[k] = ncol[k] + kk[k] * delta;
  }
  // a masked slot of the stand-in is state * 1 + 0 * 0: it turns -0.0 into +0.0
  if (pending < int(SM)) for (uint k = 0; k < 128; k++) col[k] = col[k] + zero;
  for (uint k = 0; k < 128; k++) state[(h * 128u + k) * 128u + v] = col[k];

  // the current rows in program order; a chain row carries its state to the rows after it
  float o[16];
  for (uint e = 0; e < S; e++) {
    const int entry = ctl[2 + 2 * int(SM) + int(e)];
    const uint row = uint(entry & 15);
    const float sq = ss[hk * S + row], sk = ss[(Hk + hk) * S + row];
    const float nq = clamp_min(precise::sqrt(sq)), nk = clamp_min(precise::sqrt(sk));
    for (uint k = 0; k < 128; k++) {
      qq[k] = float(qkv_buf[(parity * C + hk * 128u + k) * SM + row]) / nq * scale;
      kk[k] = float(qkv_buf[(parity * C + KD + hk * 128u + k) * SM + row]) / nk;
    }
    const float aa = float(a_logit[row * Hv + h]) + dt_bias[h];
    const float sp = aa > 20.0f ? aa : log1p_torch(precise::exp(aa));
    const float dec = precise::exp(g_decay[h] * sp);
    const float bet = float(lut_sigmoid[as_type<ushort>(b_logit[row * Hv + h])]);
    const float val = float(qkv_buf[(parity * C + 2u * KD + h * 128u + v) * SM + row]);
    for (uint k = 0; k < 128; k++) ncol[k] = col[k] * dec;
    const float delta = (val - dot128(kk, ncol)) * bet;
    for (uint k = 0; k < 128; k++) ncol[k] = ncol[k] + kk[k] * delta;
    o[row] = dot128(qq, ncol);
    if ((entry & 32) != 0) for (uint k = 0; k < 128; k++) col[k] = ncol[k];
    if (v == 0) {
      gates_buf[((parity * SM + row) * Hv + h) * 2u] = dec;
      gates_buf[((parity * SM + row) * Hv + h) * 2u + 1u] = bet;
    }
    if (v < 2 && h == hk * groups) sumsq_buf[((parity * SM + row) * Hk + hk) * 2u + v] = v == 0 ? sq : sk;
  }

  // A wider verify can select a different MPS reduction tree. Return the
  // rounded head values so PyTorch can finish the norm and gate in that case.
  if (S > 8) {
    for (uint r = 0; r < S; r++) out[(r * Hv + h) * 128u + v] = rte(o[r]);
    return;
  }
  // RMS norm over the head's 128 outputs (fp32, one rounding) times a BF16 silu gate
  for (uint r = 0; r < S; r++) rows[r * 128u + v] = float(rte(o[r]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < S; r++) {
    float l[32];
    for (uint j = 0; j < 32; j++) {
      const float a0 = rows[r * 128u + j], a1 = rows[r * 128u + j + 32u];
      const float a2 = rows[r * 128u + j + 64u], a3 = rows[r * 128u + j + 96u];
      l[j] = ((a0 * a0 + a1 * a1) + a2 * a2) + a3 * a3;
    }
    for (uint n = 16; n >= 1; n >>= 1)
      for (uint j = 0; j < n; j++) l[j] = l[2 * j] + l[2 * j + 1];
    const float rstd = 1.0f / precise::sqrt(l[0] / 128.0f + eps);
    const bfloat y = rte(rows[r * 128u + v] * rstd * float(norm_w[v]));
    const bfloat gate = lut_silu[as_type<ushort>(z[(r * Hv + h) * 128u + v])];
    out[(r * Hv + h) * 128u + v] = rte(float(y) * float(gate));
  }
}
