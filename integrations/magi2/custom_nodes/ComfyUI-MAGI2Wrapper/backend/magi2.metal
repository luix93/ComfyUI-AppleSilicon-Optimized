#include <metal_stdlib>
using namespace metal;

// Round FP32 to nearest even. Each thread handles four packed bytes.
inline ushort4 to_bf16(float4 x) {
    uint4 bits = as_type<uint4>(x);
    return ushort4((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

kernel void magi_unpack(device const uint* packed [[buffer(0)]],
                        device const float* scales [[buffer(1)]],
                        device ushort4* output [[buffer(2)]],
                        constant uint& words [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint q = packed[i];
    float scale = scales[i / words];
    int4 lo = int4(((uint4(q) >> uint4(0, 4, 8, 12)) & 15u) ^ 8u) - 8;
    int4 hi = int4(((uint4(q) >> uint4(16, 20, 24, 28)) & 15u) ^ 8u) - 8;
    output[2 * i]     = to_bf16(float4(lo) * scale);
    output[2 * i + 1] = to_bf16(float4(hi) * scale);
}

// GGML K-quant layouts used by the local Qwen prompt encoder.
inline float half_at(device const uchar *p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}

kernel void magi_gguf(device const uchar* packed [[buffer(0)]],
                      device ushort* output [[buffer(1)]],
                      constant uint& bytes [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    uint count = bytes == 34 ? 32 : 256;
    device const uchar* p = packed + (i / count) * bytes;
    uint j = i % count;
    float val;
    if (bytes == 34) { // Q8_0
        val = half_at(p) * float(as_type<char>(p[2+j]));
    } else if (bytes == 210) { // Q6_K
        uint low = (p[(j / 128) * 64 + (j % 64)] >> ((j / 64 % 2) * 4)) & 15;
        uint high = (p[128 + (j / 128) * 32 + j % 32] >> ((j / 32 % 4) * 2)) & 3;
        float scale = half_at(p+208) * float(as_type<char>(p[192+j/16]));
        val = float(int(low + 16 * high) - 32) * scale;
    } else { // Q4_K or Q5_K
        uint g = j / 32, k = g % 4;
        uint a = p[4+k], m = p[8+k], tail = p[12+k];
        uint sc = g < 4 ? (a & 63) : ((tail & 15) | ((a >> 6) << 4));
        uint mn = g < 4 ? (m & 63) : ((tail >> 4) | ((m >> 6) << 4));
        uint lo = p[bytes - 128 + (g / 2) * 32 + j % 32];
        uint code = (lo >> (4 * (g % 2))) & 15;
        if (bytes == 176) code |= ((p[16 + j % 32] >> g) & 1) << 4;
        val = (half_at(p) * float(sc)) * float(code) - half_at(p+2) * float(mn);
    }
    output[i] = to_bf16(float4(val)).x;
}

inline float4 from_bf16(ushort4 x) {
    return as_type<float4>(uint4(x) << 16);
}

inline float4 magi_glu(device const ushort4* pair, uint width, uint i) {
    uint g = i + (i / width) * width;
    float4 gate = min(from_bf16(pair[g]), 7.0f);
    float4 up = clamp(from_bf16(pair[g+width]), -7.0f, 7.0f);
    float4 sigmoid = 1.0f / (1.0f + precise::exp(-1.702f * gate));
    return gate * sigmoid * (up + 1.0f);
}

kernel void magi_swiglu(device const ushort4* pair [[buffer(0)]],
                        device ushort4* out [[buffer(1)]],
                        constant uint& width [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = to_bf16(magi_glu(pair, width, i));
}

// The FP32 matrix contraction is already complete. Fuse only the independent
// branch product, addition and final cast, reusing the original stream buffer.
kernel void magi_finish_residual(device const float4 *mix [[buffer(0)]],
                                 device const ushort4 *branch [[buffer(1)]],
                                 device const ushort4 *post [[buffer(2)]],
                                 device ushort4 *dest [[buffer(3)]],
                                 constant uint& width [[buffer(4)]],
                                 uint i [[thread_position_in_grid]]) {
    uint token = i / width;
    uint start = i + 3 * token * width;
    float4 coeff = from_bf16(post[token]);
    float4 v = from_bf16(branch[i]);
    for (uint j=0; j<4; ++j) {
        uint at = start + j * width;
        dest[at] = to_bf16(mix[at] + v * coeff[j]);
    }
}

// Four-stream FP32 products use the pairwise order (0,2) then (1,3)
// observed on this Metal backend. Read all four lanes before writing.
kernel void mix_pre(device const ushort4 *streams [[buffer(0)]],
                    device const ushort4 *coeff [[buffer(1)]], device ushort4 *out [[buffer(2)]],
                    constant uint &width [[buffer(3)]], uint idx [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    uint row=idx/width, start=idx+3*row*width;
    float4 a=from_bf16(streams[start]);
    float4 b=from_bf16(streams[start+width]);
    float4 c=from_bf16(streams[start+2*width]);
    float4 d=from_bf16(streams[start+3*width]);
    float4 h=from_bf16(coeff[row]);
    out[idx]=to_bf16(((a*h.x+c*h.z)+(b*h.y+d*h.w)));
}

kernel void mix_post(device ushort4 *streams [[buffer(0)]],
                     device const ushort4 *branch [[buffer(1)]],
                     device const ushort4 *post [[buffer(2)]], device const ushort4 *res [[buffer(3)]],
                     constant uint &width [[buffer(4)]], uint idx [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    uint row=idx/width, start=idx+3*row*width;
    float4 a=from_bf16(streams[start]);
    float4 b=from_bf16(streams[start+width]);
    float4 c=from_bf16(streams[start+2*width]);
    float4 d=from_bf16(streams[start+3*width]);
    float4 v=from_bf16(branch[idx]), w=from_bf16(post[row]);
    for (uint j=0;j<4;++j) {
        float4 h=from_bf16(res[4*row+j]);
        float4 y=((a*h.x+c*h.z)+(b*h.y+d*h.w));
        streams[start+j*width]=to_bf16(y+v*w[j]);
    }
}

// Each token has eight routed contributions. A thread owns four output
// features and adds contributions in ascending expert order, without atomics.
kernel void magi_reduce8(device const ushort4* rows [[buffer(0)]],
                         device const int* positions [[buffer(1)]],
                         device const float* scale [[buffer(2)]],
                         device ushort4* result [[buffer(3)]],
                         constant uint& width [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint token = i / width;
    uint col = i % width;
    float4 sum = 0.0f;
    for (uint j=0; j<8; ++j) {
        uint p = uint(positions[token * 8 + j]);
        sum += from_bf16(rows[p * width + col]) * scale[p];
    }
    result[i] = to_bf16(sum);
}

// Fused Q/K normalization scale and rotary transform for identity-ordered video,
// audio and text. PyTorch computes the reciprocal RMS in FP32 before dispatch.
kernel void magi_qk_power(device const ushort4 *raw [[buffer(0)]],
                          device float4 *query [[buffer(1)]], device float4 *key [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    uint row=i/(72*32);
    uint col=i%(72*32);
    float4 v=from_bf16(raw[row*80*32+col]);
    if(col<64*32) query[row*64*32+col]=v*v;
    else key[row*8*32+(col-64*32)]=v*v;
}

kernel void magi_qk_rope(device const ushort4 *raw [[buffer(0)]],
                         device const float *norm [[buffer(1)]],
                         device const float4 *qscale [[buffer(2)]],
                         device const float4 *kscale [[buffer(3)]],
                         device const float4 *angles [[buffer(4)]],
                         device ushort4 *q [[buffer(5)]],
                         device ushort4 *k [[buffer(6)]],
                         constant uint& pairs [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    uint lane = i % 16;
    uint h = (i / 16) % 72;
    uint r = i / (72 * 16);
    uint src = (r*80 + h)*32 + lane;
    float inv = norm[i / 16];
    device const float4 *weight = h < 64 ? qscale : kscale;
    device ushort4 *dest = h < 64 ? q + (r*64 + h)*32 : k + (r*8+h-64)*32;
    // The full MAGI-2 checkpoint rotates 96 channels per 128-wide head.
    // Its trailing 32 channels are normalized and scaled, without rotation.
    if (lane >= pairs) {
        dest[lane+12] = to_bf16((from_bf16(raw[src+12]) * inv) * weight[lane+12]);
        dest[lane+16] = to_bf16((from_bf16(raw[src+16]) * inv) * weight[lane+16]);
        return;
    }
    float4 a = (from_bf16(raw[src]) * inv) * weight[lane];
    float4 b = (from_bf16(raw[src+pairs]) * inv) * weight[lane+pairs];
    float4 sn = angles[(2*r)*pairs + lane];
    float4 cs = angles[(2*r+1)*pairs + lane];
    dest[lane] = to_bf16(a*cs-b*sn);
    dest[lane+pairs] = to_bf16(b*cs+a*sn);
}

// FP32 RMS norm around the existing PyTorch reduction.
kernel void magi_power(device const ushort4 *src [[buffer(0)]],
                       device float4 *dst [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float4 f=from_bf16(src[i]);
    dst[i]=f*f;
}
kernel void magi_normalize(device const ushort4 *src [[buffer(0)]],
                           device const float *inv [[buffer(1)]],
                           device float4 *dst [[buffer(2)]],
                           constant uint& width [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    dst[i]=from_bf16(src[i])*inv[i/width];
}
kernel void magi_rescale(device const ushort4 *src [[buffer(0)]],
                         device const float *inv [[buffer(1)]],
                         device const float4 *weight [[buffer(2)]],
                         device ushort4 *dst [[buffer(3)]],
                         constant uint& width [[buffer(4)]], uint i [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    dst[i]=to_bf16((from_bf16(src[i])*inv[i/width])*weight[i%width]);
}

// MAGI-2 fixed widths. Follow the sum sequence used by the local PyTorch
// Metal backend (d0f2af8b66b20da4baa50644c0cd3f887a2eae2e). Input is
// BF16, products and sums are FP32. Outputs are row means, before rsqrt.
kernel void magi_moment(device const ushort4 *input [[buffer(0)]],
                        device float *result [[buffer(1)]],
                        constant uint &quads [[buffer(2)]],
                        uint work [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp reassociate(off) contract(off)
    const uint r = work >> 5;
    const uint start = r * quads + 2 * lane;
    float4 a(0.0f), b(0.0f);
    for (uint j = 0; j < quads; j += 64) {
        const float4 x = from_bf16(input[start + j]);
        const float4 y = from_bf16(input[start + j + 1]);
        a += x * x;
        b += y * y;
    }
    const float first = ((a.x + a.y) + a.z) + a.w;
    const float last = (((first + b.x) + b.y) + b.z) + b.w;
    const float total = simd_sum(last);
    if (lane == 0) result[r] = total / float(quads * 4);
}

kernel void magi_qk_moment(device const ushort4 *qkv [[buffer(0)]],
                           device float *result [[buffer(1)]],
                           uint work [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    // 72 Q and K heads followed by eight V heads in the source.
    const uint head = work / 8;
    const uint local = work & 7;
    const uint offset = (head + (head / 72) * 8) * 32 + local;
    float value = 0;
    for (uint j = 0; j < 32; j += 8) {
        float4 x = from_bf16(qkv[offset + j]);
        float4 sq = x * x;
        value = (((value + sq.x) + sq.y) + sq.z) + sq.w;
    }
    value += simd_shuffle_down(value, 4);
    value += simd_shuffle_down(value, 2);
    value += simd_shuffle_down(value, 1);
    if (local == 0) result[head] = value * (1.0f / 128.0f);
}

// Match contiguous [n,4,4] sums in the local PyTorch 2.15 MPS build for
// n >= 4096. Columns add serially, rows add adjacent pairs. Keep all 20 rounds.
inline float4 magi_normalize4(float4 row) {
#pragma clang fp reassociate(off) contract(off)
    float total = ((row.x + row.y) + (row.z + row.w)) + 1.0e-12f;
    return row / total;
}

kernel void magi_sinkhorn4(device const float4 *input [[buffer(0)]],
                           device float4 *out [[buffer(1)]],
                           uint tid [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off) contract(off)
    const uint base = tid * 4;
    float4 a = input[base], b = input[base + 1];
    float4 c = input[base + 2], d = input[base + 3];
    for (ushort round = 0; round < 20; ++round) {
        float4 scale = (((a + b) + c) + d) + 1.0e-12f;
        a = magi_normalize4(a / scale);
        b = magi_normalize4(b / scale);
        c = magi_normalize4(c / scale);
        d = magi_normalize4(d / scale);
    }
    out[base] = a; out[base + 1] = b;
    out[base + 2] = c; out[base + 3] = d;
}

// Preserve the two FP32 inputs to the attention gate multiplication.
// Round only at the final BF16 store. Each gate covers 128 channels.
kernel void magi_attention_gate(device const ushort4 *attended [[buffer(0)]],
                                device const float *gates [[buffer(1)]],
                                device ushort4 *out [[buffer(2)]],
                                uint idx [[thread_position_in_grid]]) {
    out[idx] = to_bf16(from_bf16(attended[idx]) * gates[idx / 32]);
}
