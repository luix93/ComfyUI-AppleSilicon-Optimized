// Experimental grouped W4A8 expert projections for the M5 Ultra.
// Modified from the local int8_ext/int8_gemm.mm (M5 Ultra schedule),
// based on Cider, Mininglamp-AI/cider, cider/kernels/w8a8_matmul.metal.
// Copyright (c) 2026 Mininglamp contributors. MIT notice in licenses/cider-MIT.txt.
// This version uses a row-to-expert table, INT4 expansion, per-output weight
// scales and activations quantized per row after the original rotation.
// Only used in a separate opt-in approximate path. See README.md.
#define ASFP8_INT8_ULTRA_SCHEDULE 1

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Deterministic round-to-nearest-even float -> bfloat. The compiler's own
// float->bfloat conversion truncates in store paths (observed at midpoints),
// which diverges from torch's RTE casts by 1 ulp. Finite values only.
inline bfloat bf16_rte(float f) {
  uint u = as_type<uint>(f);
  uint lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return as_type<bfloat>(ushort(u >> 16));
}

// ── NAXFrag layout constants ────────────────────────────────────
constant constexpr short kElemsPerFrag = 8;
constant constexpr short kElemCols = 4;
constant constexpr short kElemRowsJump = 8;

// ── NAXFrag coordinate mapping ──────────────────────────────────
inline short2 nax_get_coord(ushort lid) {
  short qid = short(lid >> 2);
  short fm = ((qid & 4) | ((short(lid) >> 1) & 3));
  short fn = ((qid & 2) | (short(lid) & 1)) * 4;
  return short2{fn, fm};
}

// ── Fragment load: device → register ────────────────────────────
template <typename T>
inline void nax_frag_load(thread T *dst, const device T *src, int ld, short2 sc,
                          short off_m = 0, short off_n = 0) {
  src += (sc.y + off_m) * ld + (sc.x + off_n);
  for (short i = 0; i < 2; i++) {
    for (short j = 0; j < kElemCols; j++) {
      dst[i * kElemCols + j] = src[(i * kElemRowsJump) * ld + j];
    }
  }
}

template <bool Enabled> struct compiler_barrier_slot {
  inline void touch() {}
};
template <> struct compiler_barrier_slot<true> {
  volatile int value;
  inline void touch() { (void)value; }
};

template <int BM, int BN, int DEFAULT_BK, int DEFAULT_SK, int WM, int WN,
          bool USE_COMPILER_BARRIER, bool IS_GATE = false, bool PACKED_INPUT = false>
bool w8a8_gemm_compute(
    const device int8_t *A, const device int8_t *B,
    thread int32_t (&c_frags)[((BM / WM) / 16) * ((BN / WN) / 16)][kElemsPerFrag],
    thread short2 &sc_out, thread uint &m_base_out, thread uint &n_base_out,
    uint M, uint N, uint K, uint swizzle_log, uint tiles_m, uint tiles_n,
    uint2 tgid, uint sgid, uint lid) {
#if ASFP8_INT8_ULTRA_SCHEDULE
  // M5 Ultra / macOS 27: one K fragment per load/compute group avoids the
  // SK=32 throughput cliff (81 -> 167 TOP/s at M=4300,K=N=6144).
  // BK=256 avoids the slower remainder loop for K=3840/5376. Two-way
  // unrolling improves Ultra scheduling without changing integer arithmetic.
  constexpr int SK = 16;
  constexpr int BK = 256;
#else
  constexpr int SK = DEFAULT_SK;
  constexpr int BK = DEFAULT_BK;
#endif
  constexpr int SM = BM / WM;
  constexpr int SN = BN / WN;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  uint tid_y = (tgid.y << swizzle_log) + (tgid.x & ((1u << swizzle_log) - 1u));
  uint tid_x = tgid.x >> swizzle_log;
  if (tid_x >= tiles_n || tid_y >= tiles_m) {
    return false;
  }

  short2 sc = nax_get_coord(ushort(lid));
  uint sg_row = sgid / WN;
  uint sg_col = sgid % WN;
  uint m_base = tid_y * BM + sg_row * SM;
  uint n_base = tid_x * BN + sg_col * SN;

  const device int8_t *sg_A = A + m_base * K;
  const device int8_t *sg_B = B + (IS_GATE ? n_base/2 : n_base) * K;

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

  auto ct_a =
      gemm_op.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b =
      gemm_op.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  // decltype on a local carries the `thread` addrspace qualifier; macOS 27
  // beta 26A5388g tightened the destination overload's enable_if so the
  // qualified type no longer satisfies __is_cooperative_tensor_type_v —
  // strip it (older headers accepted either form).
  auto ct_c =
      gemm_op.get_destination_cooperative_tensor<
          mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(ct_a)>,
          mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(ct_b)>,
          int32_t>();

  for (int f = 0; f < TM * TN; f++) {
    for (int i = 0; i < kElemsPerFrag; i++) {
      c_frags[f][i] = 0;
    }
  }

  int gemm_k_iters = int(K) / BK;
  for (int kk0 = 0; kk0 < gemm_k_iters; kk0++) {
    threadgroup_barrier(mem_flags::mem_none);
    // Each SIMD group owns 32 rows. At the end of an expert a whole
    // group can be out of range. Keep every barrier for such groups.
    if (m_base >= M) continue;
#if ASFP8_INT8_ULTRA_SCHEDULE
    #pragma unroll 2
#endif
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      int8_t a_frags[TM][TK][kElemsPerFrag];
      int8_t b_frags[TN][TK][kElemsPerFrag];
      compiler_barrier_slot<USE_COMPILER_BARRIER> compiler_barrier;

      for (short mm = 0; mm < TM; mm++) {
        for (short kk = 0; kk < TK; kk++) {
          if (PACKED_INPUT) {
            const uint ka = kk1 + kk*16;
            const uint off = mm*16*K + (ka/32)*512;
            const uint2 a = ((const device uint2*)(sg_A + off))[lid*2 + (ka/16)%2];
            const char4 a0 = as_type<char4>(a.x), a1 = as_type<char4>(a.y);
            for (short j=0; j<4; j++) {
              a_frags[mm][kk][j] = a0[j];
              a_frags[mm][kk][j+4] = a1[j];
            }
          } else {
            nax_frag_load(a_frags[mm][kk], sg_A + kk1, int(K), sc, short(mm * 16),
                          short(kk * 16));
          }
        }
      }

      for (short nn = 0; nn < TN; nn++) {
        for (short kk = 0; kk < TK; kk++) {
          // Two adjacent K fragments occupy 512 bytes. Each lane needs
          // four values at (row, col) and four more at (row + 8, col).
          const uint k0 = kk1 + kk*16;
          const uint offset = nn*(IS_GATE ? 2048 : 16)*K + (k0/32)*512;
          const uint2 b = ((const device uint2*)(sg_B + offset))[lid*2 + (k0/16)%2];
          const char4 lo = as_type<char4>(b.x), hi = as_type<char4>(b.y);
          for (short j=0; j<4; j++) {
            b_frags[nn][kk][j] = lo[j];
            b_frags[nn][kk][j+4] = hi[j];
          }
        }
      }

      for (short mm = 0; mm < TM; mm++) {
        for (short nn = 0; nn < TN; nn += 2) {
          for (short kk = 0; kk < TK; kk++) {
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_a[i] = a_frags[mm][kk][i];
            }
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_b[i] = b_frags[nn][kk][i];
              ct_b[kElemsPerFrag + i] = b_frags[nn + 1][kk][i];
            }
            short c0 = mm * TN + nn, c1 = c0 + 1;
            for (short i = 0; i < kElemsPerFrag; i++) {
              ct_c[i] = c_frags[c0][i];
              ct_c[kElemsPerFrag + i] = c_frags[c1][i];
            }
            gemm_op.run(ct_a, ct_b, ct_c);
            for (short i = 0; i < kElemsPerFrag; i++) {
              c_frags[c0][i] = ct_c[i];
              c_frags[c1][i] = ct_c[kElemsPerFrag + i];
            }
          }
        }
      }
      compiler_barrier.touch();
    }
    sg_A += PACKED_INPUT ? BK*16 : BK;
    sg_B += BK*16;
  }
  if (m_base >= M) return false;
  // Both of the expert reductions are exact multiples of 256.
  sc_out = sc;
  m_base_out = m_base;
  n_base_out = n_base;
  return true;
}

// Expand only the active bank, directly into paired 16 x 16 fragments.
// The grid covers K / 16 SIMD groups across each group of 16 output rows.
// The output has the original signed bytes, permuted into lane order.
kernel void magi_expand_i8(const device ushort *q [[buffer(0)]], device uint2 *w [[buffer(1)]],
                          uint2 p [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const uint K = grid.x / 2, block = p.x / 32, lane = p.x % 32;
  const short2 sc = nax_get_coord(lane);
  const uint offset = (p.y*16 + sc.y)*(K/4) + block*4 + sc.x/4;
  const uint4 shift = uint4(0,4,8,12);
  const char4 a = char4(((uint4(q[offset]) >> shift) & 15u) ^ 8u) - char4(8);
  const char4 b = char4(((uint4(q[offset + 2*K]) >> shift) & 15u) ^ 8u) - char4(8);
  w[p.y*grid.x + (block/2)*64 + 2*lane + block%2] = uint2(as_type<uint>(a), as_type<uint>(b));
}

// Inverse of nax_get_coord for a four-channel activation vector. Rows are
// padded only in the temporary INT8 buffer. Scales stay in token order.
inline uint fragment_index(uint row, uint c, uint quads) {
  const uint l = ((row&4u)<<2) + ((row&3u)<<1) + ((c&2u)<<2) + (c&1u);
  return (row/16)*quads*16 + (c/8)*128 + l*4 + ((c/4)%2)*2 + (row%16)/8;
}

template<bool PACKED>
inline void quantize_row(const device bfloat4 *x, device char4 *q, device float *scales, uint quads,
                         uint row, uint j, uint lane, uint sg, threadgroup float *partial) {
  const uint pos = row * quads + j;
  float m = 0;
  for (uint k = 0; k < quads; k+=128) {
    const float4 v = abs(float4(x[pos+k]));
    m = max(m, max(max(v.x,v.y), max(v.z,v.w)));
  }
  m = simd_max(m);
  if (!lane) partial[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = max(max(partial[0],partial[1]), max(partial[2],partial[3]));
  const float inv = m>0 ? 127.0f/m : 0.0f;
  if (!j) scales[row] = m/127.0f;
  for (uint k = 0; k < quads; k+=128) {
    const uint dest = PACKED ? fragment_index(row, j+k, quads) : pos+k;
    q[dest] = char4(clamp(rint(float4(x[pos+k])*inv),-127.0f,127.0f));
  }
}

kernel void magi_act_i8(const device bfloat4 *x [[buffer(0)]], device char4 *q [[buffer(1)]],
                        device float *scales [[buffer(2)]], constant uint &quads [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[4];
  quantize_row<false>(x,q,scales,quads,row,j,lane,sg,partial);
}

kernel void magi_act_paired(const device bfloat4 *x [[buffer(0)]], device char4 *q [[buffer(1)]],
                            device float *scales [[buffer(2)]], constant uint &quads [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[4];
  quantize_row<true>(x,q,scales,quads,row,j,lane,sg,partial);
}

template<uint BM, bool barrier, bool PACKED_INPUT=false>
inline void grouped_project(
    const device int8_t *X, const device int8_t *W, device bfloat* Y,
    const device float *xs, const device float *ws, const device uint *table,
    uint N, uint K, uint2 gid, uint sgid, uint lid) {
  // Adjacent experts share the activation buffer. Mask stores at the local
  // group boundary and pad the end of X to make every full tile load safe.
  const uint first = table[gid.y*3];
  const uint end = table[gid.y*3 + 1];
  const uint expert = table[gid.y*3 + 2];
  constexpr short TM=2, TN=2;
  int32_t fragments[TM*TN][kElemsPerFrag];
  short2 sc;
  uint m_base, n_base;
  const uint input_row = PACKED_INPUT ? gid.y * BM : first;
  if (!w8a8_gemm_compute<BM,128,256,16,BM/32,4,barrier,false,PACKED_INPUT>(
      X + input_row*K, W + ulong(expert)*N*K, fragments, sc, m_base, n_base,
      end-first,N,K,0,1,N/128,uint2(gid.x,0),sgid,lid)) return;
  for (short mm = 0; mm < TM; mm++) {
    for (short nn = 0; nn < TN; nn++) {
      const uint col = n_base + sc.x + nn*16;
      for (short i = 0; i < 2; i++) {
        const uint row = first + m_base + sc.y + mm*16 + i*8;
        if (row < end) {
          const float sx = xs[row];
          for (short j = 0; j < 4; j++) {
            const float sw = ws[expert*N + col+j];
            const float acc = float(fragments[mm*TN+nn][i*4+j]);
            Y[row*N+col+j] = bf16_rte(acc*(sx*sw));
          }
        }
      }
    }
  }
}

// The routed projection is always 2048 -> 512. Specializing the two
// dimensions keeps the inner K loop constant without changing linear calls.
kernel void magi_down_128(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<128,false>(X, W, Y, xs, ws, table, 512, 2048, gid, sgid, lid);
}

kernel void magi_down_paired(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<128,false,true>(X, W, Y, xs, ws, table, 512, 2048, gid, sgid, lid);
}

kernel void magi_linear_128(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]], constant uint &N [[buffer(6)]], constant uint &K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<128,false,true>(X, W, Y, xs, ws, table, N, K, gid, sgid, lid);
}

kernel void magi_grouped_128(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]], constant uint &N [[buffer(6)]], constant uint &K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<128,false>(X, W, Y, xs, ws, table, N, K, gid, sgid, lid);
}

kernel void magi_grouped_128b(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]], constant uint &N [[buffer(6)]], constant uint &K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<128,true>(X, W, Y, xs, ws, table, N, K, gid, sgid, lid);
}

kernel void magi_grouped_64(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]], constant uint &N [[buffer(6)]], constant uint &K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<64,false>(X, W, Y, xs, ws, table, N, K, gid, sgid, lid);
}

kernel void magi_grouped_64b(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]], constant uint &N [[buffer(6)]], constant uint &K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<64,true>(X, W, Y, xs, ws, table, N, K, gid, sgid, lid);
}

kernel void magi_grouped_32(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]], constant uint &N [[buffer(6)]], constant uint &K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<32,false>(X, W, Y, xs, ws, table, N, K, gid, sgid, lid);
}

kernel void magi_grouped_32b(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]], constant uint &N [[buffer(6)]], constant uint &K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  grouped_project<32,true>(X, W, Y, xs, ws, table, N, K, gid, sgid, lid);
}

// One threadgroup per 2048-channel activation, eight 256-wide rotations.
// MAGI-2 uses the fourfold tensor product of ones(4,4)-2*flip(identity(4)).
inline float4 h4(float4 a) {
    return ((a.x+a.z)+(a.y+a.w))-2.0f*a.wzyx;
}

inline float4 hshuffle(float4 a, ushort stride) {
    float4 b=simd_shuffle_xor(a,stride);
    float4 c=simd_shuffle_xor(a,ushort(2*stride));
    float4 d=simd_shuffle_xor(a,ushort(3*stride));
    return (a+c)+(b-d);
}

inline float4 hround(float4 x) {
    uint4 bits=as_type<uint4>(x);
    return as_type<float4>((bits+0x7fffu+((bits>>16)&1u))&0xffff0000u);
}

inline float4 swigated(device const bfloat4 *pair, uint pos) {
    float4 gate=min(float4(pair[pos]),7.0f);
    float4 up=clamp(float4(pair[pos+512]),-7.0f,7.0f);
    float4 x=gate*(1.0f/(1.0f + precise::exp(-1.702f*gate)))*(up+1.0f);
    return hround(x);
}

template<bool READY=false, bool PAIRED=false>
inline void gate_quantize(const device bfloat4 *pair, device char4 *q, device float *scales,
                          uint row, uint tid, uint lane, uint sg, threadgroup float *partial,
                          uint padded_row=0) {
    const uint j = sg*64+lane;
    float4 a=h4(READY ? float4(pair[row*512+j]) : swigated(pair, row*1024+j));
    float4 b=h4(READY ? float4(pair[row*512+j+32]) : swigated(pair, row*1024+j+32));
    a=hshuffle(hshuffle(a,1),4);
    b=hshuffle(hshuffle(b,1),4);
    float4 c=simd_shuffle_xor(a,16);
    float4 d=simd_shuffle_xor(b,16);
    float4 sum=a+b;
    float4 diff=c-d;
    a=(sum+diff)*0.0625f;
    b=(sum-diff)*0.0625f;
    a=hround(a);
    b=hround(b);
    const float4 v=max(abs(a),abs(b));
    float m=simd_max(max(max(v.x,v.y),max(v.z,v.w)));
    if (!lane) partial[sg]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=simd_max(partial[lane&7]);
    float inv=m>0.0f ? 127.0f/m : 0.0f;
    if(!tid) scales[row]=m/127.0f;
    q[PAIRED ? fragment_index(padded_row,j,512) : row*512+j]=char4(clamp(rint(a*inv),-127.0f,127.0f));
    q[PAIRED ? fragment_index(padded_row,j+32,512) : row*512+j+32]=char4(clamp(rint(b*inv),-127.0f,127.0f));
}

kernel void magi_glu_rotate(device const bfloat4 *pair [[buffer(0)]],device char4 *q [[buffer(1)]],
                         device float *scales [[buffer(2)]],uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    gate_quantize(pair,q,scales,row,tid,lane,sg,partial);
}


// Read sorted gate inputs without materializing a repeated BF16 tensor.
kernel void magi_take_quantized(
    device const bfloat4 *head [[buffer(0)]],
    device const long *ids [[buffer(1)]],
    device char4 *q [[buffer(2)]],
    device float *scales [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    device const uint *table [[buffer(5)]],
    uint2 block [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // All lanes in this group belong to one row, including at the short tail.
    uint dst=table[block.y*3]+block.x;
    if (dst >= table[block.y*3+1]) return;
    uint src=min(uint(ids[dst]),rows-1);
    float4 v=float4(head[src*128+j]);
    float4 a=abs(v);
    float m=simd_max(max(max(a.x,a.y),max(a.z,a.w)));
    threadgroup float partial[4];
    if(!lane) partial[sg]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=max(max(partial[0],partial[1]),max(partial[2],partial[3]));
    float inv=m>0 ? 127.f/m : 0.f;
    if(!j) scales[dst]=m/127.f;
    q[fragment_index(block.y*128+block.x,j,128)]=char4(clamp(rint(v*inv),-127.f,127.f));
}

// Use a table indexed by the original BF16 representation. Round each
// projected component before applying the gate and the final product.
kernel void precompute_glu(device float* gate_lut [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const float a=min(float(as_type<bfloat>(ushort(i))),7.0f);
    gate_lut[i]=a*(1.f/(1.f+precise::exp(-1.702f*a)));
}

// Emit one rounded, clamped SwiGLU activation for every matched pair.
// Each SIMD group computes 16 gate and 16 corresponding linear channels.
// Quantization and the 256-channel rotation run on this half-size output.
kernel void magi_fused_gate(
    const device int8_t *X [[buffer(0)]], const device int8_t *W [[buffer(1)]], device bfloat *Y [[buffer(2)]],
    const device float *xs [[buffer(3)]], const device float *ws [[buffer(4)]],
    const device uint *table [[buffer(5)]],
    const device float *gate_lut [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], uint lid [[thread_index_in_simdgroup]]) {
  constexpr uint BM=128, N=4096, K=512;
  const uint first=table[gid.y*3];
  const uint end=table[gid.y*3 + 1];
  const uint expert=table[gid.y*3 + 2];
  constexpr short TM=2, TN=2;
  int32_t fragments[TM*TN][kElemsPerFrag];
  short2 sc;
  uint m_base,n_base;
  if (!w8a8_gemm_compute<BM,128,256,16,BM/32,4,false,true,true>(
      X + gid.y*128*K, W + ulong(expert)*N*K, fragments, sc, m_base, n_base,
      end-first,N,K,0,1,N/128,uint2(gid.x,0),sgid,lid)) return;
  const uint col=n_base/2+sc.x;
  const uint weight=expert*N+col;
  for(short mm=0;mm<TM;mm++) {
    for(short i=0;i<2;i++) {
      const uint row=first+m_base+sc.y+mm*16+i*8;
      if(row<end) {
        const float sx=xs[row];
        const float4 swg = float4(ws[weight],ws[weight+1],ws[weight+2],ws[weight+3]);
        const float4 swu = float4(ws[weight+2048],ws[weight+2049],ws[weight+2050],ws[weight+2051]);
        float4 fg, fu;
        for(short j=0;j<4;j++) {
            fg[j]=float(fragments[2*mm][i*4+j]);
            fu[j]=float(fragments[2*mm+1][i*4+j]);
        }
        const float4 gate = hround(fg*(sx*swg));
        const float4 up = hround(fu*(sx*swu));
        const float4 b = clamp(up,float4(-7.0f),float4(7.0f));
        float4 product;
        for(short j=0;j<4;j++) product[j]=gate_lut[as_type<uint>(gate[j])>>16]*(b[j]+1.f);
        bfloat4 value;
        for(short j=0;j<4;j++) value[j]=bf16_rte(product[j]);
        ((device bfloat4*)Y)[row*512+col/4]=value;
      }
    }
  }
}

kernel void magi_hidden_rotate(device const bfloat4 *h [[buffer(0)]],device char4 *q [[buffer(1)]],
                         device float *scales [[buffer(2)]],uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    gate_quantize<true>(h,q,scales,row,tid,lane,sg,partial);
}

kernel void magi_hidden_paired(device const bfloat4 *h [[buffer(0)]],device char4 *q [[buffer(1)]],
                         device float *scales [[buffer(2)]],device const uint *table [[buffer(3)]],
                         uint2 block [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row=table[block.y*3]+block.x;
    if (row >= table[block.y*3+1]) return;
    threadgroup float partial[8];
    gate_quantize<true,true>(h,q,scales,row,tid,lane,sg,partial,block.y*128+block.x);
}
