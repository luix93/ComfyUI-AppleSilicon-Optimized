// Opt-in dense INT8 attention for M5 (approximate; every key participates).
// Matrix fragments and the online-softmax structure are adapted from CCV
// NAInt8SolAttentionKernel.cpp, revision 6a611be1aab6470ae279115ae4eaf7e01bc87135
// (Liu Liu and contributors), BSD-3-Clause; full notice:
// licenses/ccv-BSD-3-Clause.txt.
// Modified on 2026-12-28 from the local ComfyUI-AppleSilicon-Optimized
// _patches/int8_attention_mps.metal, tiled variant only.
// Apply grouped query attention directly to the shared K/V heads. Include
// the MAGI-2 learned sink in the denominator after accounting for K centering.
// Mask the tail inside the final tile. Only one sequence per dispatch.
// Quantization inspired by Comfy Kitchen v0.2.38 (Apache-2.0).
// Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Copyright (c) 2010, Liu Liu. All rights reserved.
// Full notices in licenses/. See README.md for source and implementation notes.

#define IN_T bfloat
#define OUT_T bfloat
#define P_OFFSET 128
#define TILE_LEVELS 255.0f

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Params (int64): B, H, LQ, LK, q strides (b,h,n), k strides, v strides, o strides, Q:KV groups.
#define I8A_B ((uint)P[0])
#define I8A_H ((uint)P[1])
#define I8A_LQ ((uint)P[2])
#define I8A_LK ((uint)P[3])
#define I8A_STATS_ROWS 256u

inline ulong i8a_index(device const long* P, uint which, uint bh, uint n) {
  const uint b = bh / I8A_H, h = bh % I8A_H;
  return ulong(b) * ulong(P[4 + which * 3]) + ulong(h) * ulong(P[5 + which * 3]) + ulong(n) * ulong(P[6 + which * 3]);
}

// Per-channel K/V minimum/maximum over 256-token chunks.
kernel void i8a_stats(device const IN_T* K [[buffer(0)]], device const IN_T* V [[buffer(1)]],
  device float4* partial [[buffer(2)]], device float* partial_sum [[buffer(4)]], device const long* P [[buffer(3)]],
  uint d [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
  const uint chunk = group.x, bh = group.y, chunks = (I8A_LK + I8A_STATS_ROWS - 1) / I8A_STATS_ROWS;
  float kmin = INFINITY, kmax = -INFINITY, vmin = INFINITY, vmax = -INFINITY, vsum = 0;
  const uint end = min(I8A_LK, (chunk + 1) * I8A_STATS_ROWS);
  for (uint n = chunk * I8A_STATS_ROWS; n < end; ++n) {
    const float k = float(K[i8a_index(P, 1, bh, n) + d]);
    const float v = float(V[i8a_index(P, 2, bh, n) + d]);
    kmin = min(kmin, k); kmax = max(kmax, k); vmin = min(vmin, v); vmax = max(vmax, v); vsum += v;
  }
  partial[(ulong(bh) * chunks + chunk) * 128 + d] = float4(kmin, kmax, vmin, vmax);
  partial_sum[(ulong(bh) * chunks + chunk) * 128 + d] = vsum;
}

kernel void i8a_finalize(device const float4* partial [[buffer(0)]], device float* KC [[buffer(1)]],
  device float* VC [[buffer(2)]], device float* VSC [[buffer(3)]], device const long* P [[buffer(4)]],
  device const float* partial_sum [[buffer(5)]],
  uint d [[thread_index_in_threadgroup]], uint bh [[threadgroup_position_in_grid]]) {
  const uint chunks = (I8A_LK + I8A_STATS_ROWS - 1) / I8A_STATS_ROWS;
  float4 r = float4(INFINITY, -INFINITY, INFINITY, -INFINITY);
  float sum = 0;
  for (uint c = 0; c < chunks; ++c) {
    const float4 x = partial[(ulong(bh) * chunks + c) * 128 + d];
    r = float4(min(r.x, x.x), max(r.y, x.y), min(r.z, x.z), max(r.w, x.w));
    sum += partial_sum[(ulong(bh) * chunks + c) * 128 + d];
  }
  // Mean-centered V keeps probability mass lost to rounding near the
  // mean instead of an arbitrary center; this matters for diffuse attention.
  const float mean = sum / float(I8A_LK);
  KC[bh * 128 + d] = 0.5f * (r.x + r.y);
  VC[bh * 128 + d] = mean;
  const float extent = max(r.w - mean, mean - r.z);
  VSC[bh * 128 + d] = extent > 0 ? extent / 127.0f : 1.0f / 127.0f;
}

// Kitchen-numerics variant ("tiled"): randomized Hadamard Q/K rotation and
// per-key-tile probability scaling merged into FP32 accumulators. The rotation
// sign pattern and the deferred tile rescale follow the pack's Kitchen-policy
// Metal port (Comfy Kitchen v0.2.38, Apache-2.0; see licenses/).

// Randomized orthonormal 128-point Hadamard: lane holds channels lane*4..lane*4+3.
inline float4 i8a_rotate128(float4 x, uint lane) {
  const uint signs[4] = {0x1035997bu, 0x8087f5eeu, 0xee2e4e1au, 0x71132418u};
  for (uint c = 0; c < 4; ++c)
    x[c] = as_type<float>(as_type<uint>(x[c]) ^ ((((signs[lane / 8] >> ((lane % 8) * 4 + c)) & 1u) ^ 1u) << 31));
  float a = x.x + x.y, b = x.x - x.y, c = x.z + x.w, d = x.z - x.w;
  x = float4(a + c, b + d, a - c, b - d) * 0.5f;
  for (uint bit = 1; bit < 32; bit *= 2) for (uint c = 0; c < 4; ++c) {
    const float other = simd_shuffle_xor(x[c], bit);
    x[c] = (lane & bit) ? other - x[c] : x[c] + other;
  }
  return x * 0.1767766952966369f;
}

// 16 query rows per threadgroup; each SIMD group rotates 4 rows.
kernel void i8a_quant_q_rot(device const IN_T* Q [[buffer(0)]], device int8_t* QI [[buffer(1)]],
  device float* QS [[buffer(2)]], device const long* P [[buffer(3)]],
  device const float4* KC [[buffer(4)]], device const float* sinks [[buffer(5)]], device float* SB [[buffer(6)]],
  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
  uint2 group [[threadgroup_position_in_grid]]) {
  const uint block = group.x, bh = group.y, LQP = (I8A_LQ + 63) / 64 * 64;
  float4 x[4]; float m = 0;
  for (uint j = 0; j < 4; ++j) {
    const uint n = block * 16 + sg * 4 + j;
    float4 v = 0;
    if (n < I8A_LQ) { device const IN_T* src = Q + i8a_index(P, 0, bh, n) + lane * 4; v = float4(src[0], src[1], src[2], src[3]); }
    // Subtract the same Q dot K_center shift from the learned sink that
    // K centering subtracts from all the regular logits. Store in log2 units.
    const float shift = simd_sum(dot(v, KC[(bh / uint(P[16])) * 32 + lane]));
    if (lane == 0) SB[bh * LQP + n] = (sinks[bh] - shift * 0.08838834764831845f) * 1.4426950408889634f;
    x[j] = i8a_rotate128(v, lane);
    m = max(m, max(max(abs(x[j].x), abs(x[j].y)), max(abs(x[j].z), abs(x[j].w))));
  }
  threadgroup float partials[4];
  m = simd_max(m);
  if (lane == 0) partials[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = max(max(partials[0], partials[1]), max(partials[2], partials[3]));
  const float inverse = m > 0 ? 127.0f / m : 127.0f;
  if (sg == 0 && lane == 0) QS[bh * (LQP / 16) + block] = m > 0 ? m / 127.0f : 1.0f / 127.0f;
  for (uint j = 0; j < 4; ++j) {
    device int8_t* dst = QI + (ulong(bh) * LQP + block * 16 + sg * 4 + j) * 128 + lane * 4;
    for (uint c = 0; c < 4; ++c) dst[c] = int8_t(clamp(rint(x[j][c] * inverse), -127.0f, 127.0f));
  }
}

#include "magi2_kv.metal"

// 64-key block: centered, rotated K with one block scale; V as in i8a_quant_kv.
// A sum of 64 signed bytes fits in int16. The product stays int32.
// Writes per-block quantized V sums to VBLK[block] (no prefix scan needed).
kernel void i8a_quant_kv_rot(device const IN_T* K [[buffer(0)]], device const IN_T* V [[buffer(1)]],
  device int8_t* KI [[buffer(2)]], device int8_t* VI [[buffer(3)]], device float* KS [[buffer(4)]],
  device const float* KC [[buffer(5)]], device const float* VC [[buffer(6)]], device const float* VSC [[buffer(7)]],
  device const long* P [[buffer(8)]], device short* VBLK [[buffer(9)]],
  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
  uint2 group [[threadgroup_position_in_grid]]) {
  const uint block = group.x, bh = group.y, LKP = (I8A_LK + 63) / 64 * 64;
  const float4 kc = float4(KC[bh * 128 + lane * 4], KC[bh * 128 + lane * 4 + 1], KC[bh * 128 + lane * 4 + 2], KC[bh * 128 + lane * 4 + 3]);
  const float4 vc = float4(VC[bh * 128 + lane * 4], VC[bh * 128 + lane * 4 + 1], VC[bh * 128 + lane * 4 + 2], VC[bh * 128 + lane * 4 + 3]);
  const float4 vinv = 1.0f / float4(VSC[bh * 128 + lane * 4], VSC[bh * 128 + lane * 4 + 1], VSC[bh * 128 + lane * 4 + 2], VSC[bh * 128 + lane * 4 + 3]);
  float4 x[16]; float m = 0; int4 vsum = 0;
  for (uint j = 0; j < 16; ++j) {
    const uint n = block * 64 + sg * 16 + j;
    float4 k = 0;
    const ulong dst = (ulong(bh) * LKP + block * 64) * 128;
    if (n < I8A_LK) {
      device const IN_T* ks = K + i8a_index(P, 1, bh, n) + lane * 4;
      device const IN_T* vs = V + i8a_index(P, 2, bh, n) + lane * 4;
      k = float4(ks[0], ks[1], ks[2], ks[3]) - kc;
      const float4 v = (float4(vs[0], vs[1], vs[2], vs[3]) - vc) * vinv;
      for (uint c = 0; c < 4; ++c) { const int8_t q = int8_t(clamp(rint(v[c]), -127.0f, 127.0f)); VI[dst + magi_value_offset(sg*16+j, lane*4+c)] = q; vsum[c] += q; }
    } else {
      for (uint c = 0; c < 4; ++c) VI[dst + magi_value_offset(sg*16+j, lane*4+c)] = 0;
    }
    // Padded rows rotate zero to zero, preserving the exact-zero padded score.
    x[j] = i8a_rotate128(k, lane);
    m = max(m, max(max(abs(x[j].x), abs(x[j].y)), max(abs(x[j].z), abs(x[j].w))));
  }
  threadgroup float partials[4];
  threadgroup int4 sums[4][32];
  m = simd_max(m);
  if (lane == 0) partials[sg] = m;
  sums[sg][lane] = vsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = max(max(partials[0], partials[1]), max(partials[2], partials[3]));
  const float inverse = m > 0 ? 127.0f / m : 127.0f;
  if (sg == 0) {
    if (lane == 0) KS[bh * (LKP / 64) + block] = m > 0 ? m / 127.0f : 1.0f / 127.0f;
    const int4 total = sums[0][lane] + sums[1][lane] + sums[2][lane] + sums[3][lane];
    device short* out = VBLK + (ulong(bh) * (LKP / 64) + block) * 128 + lane * 4;
    out[0] = total.x; out[1] = total.y; out[2] = total.z; out[3] = total.w;
  }
  for (uint j = 0; j < 16; ++j) {
    device int8_t* dst = KI + (ulong(bh) * LKP + block * 64) * 128 + magi_key_offset(sg*16+j, lane*4);
    for (uint c = 0; c < 4; ++c) dst[c] = int8_t(clamp(rint(x[j][c] * inverse), -127.0f, 127.0f));
  }
}

// Per-tile probabilities: P = exp2(s - tile max), quantized to TILE_LEVELS
// (255 uses the P-128 encoding with exact V-sum correction), merged into FP32
// accumulators with deferred rescaling. ROUNDED_L uses the rounded sum.

// Optional video-only pooled tail. One weighted key, value and entropy
// per full video block per query head. All audio/text rows are protected.
// Reference derivation: ../../../research/2026-12-28/spark-attn-port-plan.md
kernel void magi_tail_prep(
    device const bfloat *K [[buffer(0)]], device const float4 *anchor [[buffer(1)]],
    device const char *ki [[buffer(2)]], device const char *vi [[buffer(3)]],
    device const float *ks [[buffer(4)]], device const long *P [[buffer(5)]],
    device char *ck [[buffer(6)]], device char *cv [[buffer(7)]],
    device float2 *params [[buffer(8)]], constant uint &V [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint block=group.x, head=group.y, kh=head/uint(P[16]);
    const uint inBlocks=(I8A_LK+63)/64, padded=(V+63)/64*64;
    const uint out=head*padded+block;
    const uint base=(out/64)*8192;
    const uint off_k=base+magi_key_offset(block%64,j);
    const uint off_v=base+magi_value_offset(block%64,j);
    if (block>=V) {
        ck[off_k]=cv[off_v]=0;
        if(!j) params[out]=float2(0,0);
        return;
    }
    const uint src=(kh*inBlocks+block)*64*128;
    const float4 a=anchor[head*32+lane];
    threadgroup float weights[64];
    for(uint r=sg;r<64;r+=4) {
        const device bfloat *row=K+i8a_index(P,1,kh,block*64+r)+4*lane;
        float z=simd_sum(dot(a,float4(row[0],row[1],row[2],row[3])))*0.1275174308f;
        if(!lane) weights[r]=z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg) {
        float2 z=float2(weights[lane],weights[lane+32]);
        float mx=simd_max(max(z.x,z.y));
        float2 u=fast::exp2(z-mx);
        float denom=simd_sum(u.x+u.y);
        float2 w=u/denom;
        float entropy=mx+fast::log2(denom)-simd_sum(dot(w,z));
        if(!lane) params[out]=float2(ks[kh*inBlocks+block],clamp(entropy,0.f,6.f));
        weights[lane]=w.x;
        weights[lane+32]=w.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float k=0,v=0;
    for(uint r=0;r<64;r++) {
        const float f=weights[r];
        k+=float(ki[src+magi_key_offset(r,j)])*f;
        v+=float(vi[src+magi_value_offset(r,j)])*f;
    }
    ck[off_k]=char(clamp(rint(k),-127.f,127.f));
    cv[off_v]=char(clamp(rint(v),-127.f,127.f));
}

kernel void magi_tail_sum(device const char *cv [[buffer(0)]],device short *sums [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    uint start=(i/128)*8192;
    int val=0;
    for(uint r=0;r<64;r++) val+=int(cv[start+magi_value_offset(r,i%128)]);
    sums[i]=val;
}

kernel void i8a_attention_tiled(device int8_t* QI [[buffer(0)]], device int8_t* KI [[buffer(1)]],
  device int8_t* VI [[buffer(2)]], device const float* QS [[buffer(3)]], device const float* KS [[buffer(4)]],
  device const float* VSC [[buffer(5)]], device const float* VC [[buffer(6)]], device OUT_T* O [[buffer(7)]],
  device const long* P [[buffer(8)]], constant float& g [[buffer(9)]], device const short* VBLK [[buffer(10)]],
  device const float* SB [[buffer(11)]],
  device const int *selected [[buffer(12)]],device const uchar *mask [[buffer(13)]],
  device int8_t *ck [[buffer(14)]],device int8_t *cv [[buffer(15)]],
  device const float2 *params [[buffer(16)]],device const short *sum_v [[buffer(17)]],
  constant uint &V [[buffer(18)]],constant uint &keep [[buffer(19)]],
  uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]) {
  const uint LQ = I8A_LQ, LK = I8A_LK;
  const uint QG = (LQ + 63) / 64, LQP = QG * 64, LKP = (LK + 63) / 64 * 64;
  const uint qg = group.x % QG, bh = group.x / QG;
  if (bh >= I8A_B * I8A_H) return;
  const uint kvh = bh / uint(P[16]);
  const uint row = qg * 64 + sg * 16;
  auto QT = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(QI + ulong(bh) * LQP * 128, dextents<int32_t, 2>(128, LQP));
  auto KT = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(KI + ulong(kvh) * LKP * 128, dextents<int32_t, 2>(128, LKP));
  auto VT = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(VI + ulong(kvh) * LKP * 128, dextents<int32_t, 2>(128, LKP));
  constexpr auto qk_desc = matmul2d_descriptor(16, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(16, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply);
  matmul2d<qk_desc, execution_simdgroups<1>> qk;
  matmul2d<pv_desc, execution_simdgroups<1>> pv;
  auto mq8 = QT.slice<128, 16>(0, row);
  auto mk8 = KT.slice<128, 64>(0, 0);
  auto mv8 = VT.slice<64, 64>(0, 0);
  auto S8 = qk.get_destination_cooperative_tensor<decltype(mq8), decltype(mk8), int>();
  using score_t = decltype(qk.get_destination_cooperative_tensor<decltype(mq8), decltype(mk8), float>());
  thread score_t& S = reinterpret_cast<thread score_t&>(S8);
  auto M = qk.get_row_reduction_destination_cooperative_tensor<decltype(mq8), decltype(mk8), float>();
  auto L = qk.get_row_reduction_destination_cooperative_tensor<decltype(mq8), decltype(mk8), float>();
  auto F = qk.get_row_reduction_destination_cooperative_tensor<decltype(mq8), decltype(mk8), float>();
  auto TF = qk.get_row_reduction_destination_cooperative_tensor<decltype(mq8), decltype(mk8), float>();
  auto P8 = pv.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto O8 = pv.get_destination_cooperative_tensor<decltype(P8), decltype(mv8), int>();
  auto O0 = pv.get_destination_cooperative_tensor<decltype(P8), decltype(mv8), float>();
  auto O1 = pv.get_destination_cooperative_tensor<decltype(P8), decltype(mv8), float>();
  auto CQ0 = qk.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  CQ0.load(QT.slice<128, 16>(0, row));
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < M.get_capacity(); ++i) if (M.is_valid_element(i)) { M[i] = -INFINITY; L[i] = 0; }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < O0.get_capacity(); ++i) if (O0.is_valid_element(i)) { O0[i] = 0; O1[i] = 0; }
  const float qscale = QS[bh * (LQP / 16) + row / 16] * g;
  device const float* kscales = KS + kvh * (LKP / 64);
  device const short* vblock = VBLK + ulong(kvh) * (LKP / 64) * 128;
  const bool sync_long = LK >= 32768;
  const uint tailBlocks=(V+63)/64, padded=tailBlocks*64;
  const bool limited = qg<V && keep<V;
  const uint full=limited ? keep+QG-V : QG;
  const uint nt=limited ? full+tailBlocks : full;
  const uint route=(bh*V+qg);
  for (uint turn=0;turn<nt;turn++) {
    const bool tail=turn>=full;
    const uint tile=tail ? turn-full : (!limited?turn:(turn<keep?uint(selected[route*keep+turn]):turn+V-keep));
    const uint c=tile*64;
    const ulong offset = tail ? ulong(bh)*padded*128 : ulong(kvh)*LKP*128;
    const device int8_t* keys=(tail?ck:KI)+offset+c*128;
    const device int8_t* values=(tail?cv:VI)+offset+c*128;
    magi_fragment_product<8>(CQ0, keys, S8, lane);
    if(tail) {
      #pragma clang loop unroll(full)
      for (ushort i=0;i<S.get_capacity();++i) if(S.is_valid_element(i)) {
        uint key=c+S.get_multidimensional_index(i)[0];
        float2 par=params[bh*padded+key];
        S[i]=(key>=V||mask[route*padded+key]) ? -INFINITY : float(S8[i])*(qscale*par.x)+par.y;
      }
    } else {
      const float scale=qscale*kscales[tile];
      #pragma clang loop unroll(full)
      for (ushort i=0;i<S.get_capacity();++i) if(S.is_valid_element(i)) S[i]=float(S8[i])*scale;
      if(c+64>LK) {
        #pragma clang loop unroll(full)
        for(ushort i=0;i<S.get_capacity();++i)
          if (S.is_valid_element(i)&&c+S.get_multidimensional_index(i)[0]>=LK) S[i]=-INFINITY;
      }
    }
    auto TM = qk.get_row_reduction_destination_cooperative_tensor<decltype(mq8), decltype(mk8), float>();
    reduce_rows(S, TM, reduction_operation::max, -INFINITY);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < M.get_capacity(); ++i) if (M.is_valid_element(i)) {
      if(tail && TM[i]==-INFINITY) TM[i]=-1.0e30f;
      const float next = max(M[i], TM[i]);
      F[i] = M[i] == -INFINITY ? 0.0f : fast::exp2(M[i] - next);
      TF[i] = fast::exp2(TM[i] - next);
      M[i] = next;
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < S.get_capacity(); ++i) if (S.is_valid_element(i))
      S[i] = rint(fast::exp2(S[i] - *TM.map_iterator(S.get_iterator(i))) * TILE_LEVELS);
    auto sum = qk.get_row_reduction_destination_cooperative_tensor<decltype(mq8), decltype(mk8), float>();
    reduce_rows(S, sum, reduction_operation::sum, 0.0f);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < L.get_capacity(); ++i) if (L.is_valid_element(i)) L[i] = L[i] * F[i] + sum[i] * TF[i];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < S.get_capacity(); ++i) if (S.is_valid_element(i)) P8[i] = int8_t(int(S[i]) - P_OFFSET);
    device const short* vb = (tail?sum_v+bh*tailBlocks*128:vblock) + tile * 128;
    magi_fragment_product<4>(P8, values, O8, lane);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < O8.get_capacity(); ++i) if (O8.is_valid_element(i)) {
      const uint d = O8.get_multidimensional_index(i)[0];
      O0[i] = fma(float(O8[i] + P_OFFSET * vb[d]), *TF.map_iterator(O0.get_iterator(i)), O0[i] * *F.map_iterator(O0.get_iterator(i)));
    }
    magi_fragment_product<4>(P8, values + 4096, O8, lane);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < O8.get_capacity(); ++i) if (O8.is_valid_element(i)) {
      const uint d = O8.get_multidimensional_index(i)[0] + 64;
      O1[i] = fma(float(O8[i] + P_OFFSET * vb[d]), *TF.map_iterator(O1.get_iterator(i)), O1[i] * *F.map_iterator(O1.get_iterator(i)));
    }
    if (sync_long && (turn & 1) && turn+1 < nt) threadgroup_barrier(mem_flags::mem_none);
  }
  device const float* vscale = VSC + kvh * 128;
  device const float* vcenter = VC + kvh * 128;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < O0.get_capacity(); ++i) if (O0.is_valid_element(i)) {
    const auto idx = O0.get_multidimensional_index(i);
    const uint r = row + idx[1];
    if (r < LQ) {
      // P is quantized to 255 levels. The learned sink has zero value,
      // so only the real keys contribute to the mean and to the PV sum.
      const float mass = *L.map_iterator(O0.get_iterator(i));
      const float bias = SB[bh * LQP + r] - *M.map_iterator(O0.get_iterator(i));
      const float inverse = 1.0f / (mass + TILE_LEVELS * fast::exp2(min(110.0f, bias)));
      const float gain = mass * inverse;
      device OUT_T* out = O + i8a_index(P, 3, bh, r);
      const uint d = idx[0];
      out[d] = OUT_T(O0[i] * vscale[d] * inverse + gain * vcenter[d]);
      out[d + 64] = OUT_T(O1[i] * vscale[d + 64] * inverse + gain * vcenter[d + 64]);
    }
  }
}
