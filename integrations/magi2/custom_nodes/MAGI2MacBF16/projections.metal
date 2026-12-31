// M5 Ultra, pinned MPS. These are strict FP32 products. All FP32 weights,
// normalization factors and reductions retain their original precision.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using FMat=tensor<device float,dextents<int32_t,2>,tensor_inline>;
using BMat=tensor<device bfloat,dextents<int32_t,2>,tensor_inline>;
using Local=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>;

inline FMat matrix_view(device float* data,int n,int m,int stride) {
  return FMat(data,dextents<int32_t,2>(n,m),array<int32_t,2>{1,stride});
}

// A [2048,24576] @ [24576,24] MPS projection on this build splits K
// into eight 3072-element sections. The two kernels reproduce the section
// products and the subsequent serial FP32 sum. Only complete batches enter.
// Keep all 32 rows local, staging the next 16 columns in a second buffer.
[[max_total_threads_per_threadgroup(32)]]
kernel void normalized_product(
    device const bfloat4* x [[buffer(0)]],device float* w [[buffer(1)]],
    device float* y [[buffer(2)]],device const float* inv [[buffer(3)]],
    constant uint &n [[buffer(4)]],uint2 id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint BM=32, BK=16, depth=3072, stride=24576, width=24;
  constexpr auto desc=matmul2d_descriptor(BM,32,BK,false,true,false,
                                         matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc,execution_simdgroups<1>> op;
  auto acc=op.get_destination_cooperative_tensor<Local,FMat,float>();
  #pragma clang loop unroll(full)
  for(ushort i=0;i<acc.get_capacity();i++) acc[i]=0.0f;
  const uint row=id.x*BM, offset=id.y*depth;
  x+=(row*stride+offset)/4;
  w+=offset;
  inv+=row;
  threadgroup float4 sm[BM*BK*2/4];
  constexpr uint lanes=32, quads=BK/4, count=BM*quads/lanes;
  float scale[count];
  #pragma clang loop unroll(full)
  for(uint j=0;j<count;j++) scale[j]=inv[(tid+j*lanes)/quads];
  #pragma clang loop unroll(disable)
  for(uint t=0;t<depth/BK;t++){
    auto buffer=sm+(t%2)*BM*quads;
    #pragma clang loop unroll(full)
    for(uint j=0;j<count;j++) {
      uint a=tid+j*lanes;
      buffer[a]=float4(x[(a/quads)*(stride/4)+t*quads+a%quads])*scale[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Local a((threadgroup float*)buffer,dextents<int32_t,2>(BK,BM),array<int32_t,2>{1,BK});
    auto b=matrix_view(w+t*BK,BK,width,stride);
    op.run(a,b,acc);
  }
  FMat c=matrix_view(y+(id.y*n+row)*width,width,BM,width);
  acc.store(c);
}
kernel void serial(device const float4 *parts [[buffer(0)]],device float4 *dst [[buffer(1)]],
                   uint tid [[thread_position_in_grid]],uint span [[threads_per_grid]]) {
#pragma clang fp reassociate(off) contract(off)
  float4 acc=parts[tid];
  #pragma clang loop unroll(full)
  for(ushort i=1;i<8;i++) acc+=parts[i*span+tid];
  dst[tid]=acc;
}

// In both layouts the left BF16 values are widened to FP32 as they enter
// the product. No 6144-wide or 16 x 512-wide FP32 scratch buffer is needed.
template<uint K,uint N,uint H>
inline void product(device bfloat* x,device float* w,device float* y,uint n,uint3 id){
  constexpr uint BM=32,BN=64;
  constexpr auto desc=matmul2d_descriptor(BM,BN,K,false,true,false,matmul2d_descriptor::mode::multiply);
  matmul2d<desc,execution_simdgroups<2>> op;
  uint row=id.x*BM, col=id.y*BN, rows=min(BM,n-row), bank=id.z;
  BMat a(x+(row*H+bank)*K,dextents<int,2>(K,rows),array<int,2>{1,H*K});
  FMat b=matrix_view(w+(bank*N+col)*K,K,BN,K);
  FMat c=matrix_view(y+(bank*n+row)*N+col,BN,rows,N);
  op.run(a,b,c);
}
[[max_total_threads_per_threadgroup(64)]]
kernel void attention_gate(device bfloat* x [[buffer(0)]],device float* w [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint &n [[buffer(3)]],uint3 id [[threadgroup_position_in_grid]]){
  product<6144,64,1>(x,w,y,n,id);
}
[[max_total_threads_per_threadgroup(64)]]
kernel void route_logits(device bfloat* x [[buffer(0)]],device float* w [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint &n [[buffer(3)]],uint3 id [[threadgroup_position_in_grid]]){
  product<512,256,16>(x,w,y,n,id);
}
