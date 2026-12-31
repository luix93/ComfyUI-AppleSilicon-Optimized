// MAGI-2 routed projections on Apple10. See PyTorch-LICENSE.txt for GroupedMM.metal
// whose MPP product, transpose flags and accumulation precision we match.
// Precompute the row boundaries once on the CPU. Never pad into another expert.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using Matrix = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
inline Matrix bank_matrix(device bfloat* data, int n, int m, int stride) {
  return Matrix(data,dextents<int32_t,2>(n,m),array<int32_t,2>{1,stride});
}
inline bfloat rnd(float x){
  const uint v=as_type<uint>(x);
  return as_type<bfloat>(ushort((v+0x7fffu+((v>>16)&1u))>>16));
}
inline bfloat act(float gf,float uf,device const float* tab) {
  const bfloat g=bfloat(gf);
  const float u=clamp(float(bfloat(uf)),-7.0f,7.0f);
  const float f=tab[as_type<ushort>(g)];
  return rnd(f*(u+1.0f));
}
kernel void lookup(device float* tab [[buffer(0)]],uint i [[thread_position_in_grid]]){
  float gg=min(float(as_type<bfloat>(ushort(i))),7.0f);
  tab[i]=gg*(1.0f/(1.0f+precise::exp(-1.702f*gg)));
}

// Down projection. Keep the original transposed weight and FP32 accumulator.
[[max_total_threads_per_threadgroup(128)]]
kernel void group_product(device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]], device bfloat* y [[buffer(2)]],
    device const uint *tiles [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 extent [[threadgroups_per_grid]]) {
  constexpr int BM=64, BN=128, K=2048, N=512;
  constexpr auto desc=matmul2d_descriptor(BM,BN,K,false,true,true,matmul2d_descriptor::mode::multiply);
  matmul2d<desc,execution_simdgroups<4>> op;
  // Visit four successive row tiles before advancing by 128 weight rows.
  // Leave the final partial stripe in the original order.
  const uint block=group.y&~3u;
  const bool full=block+4u<=extent.y;
  const uint tile=full?block+group.x:group.y;
  const uint col=(full?(group.y&3u):group.x)*BN;
  const uint row=tiles[3*tile];
  const uint rows=min(uint(BM),tiles[3*tile+1]-row);
  const uint expert=tiles[3*tile+2];
  auto a=bank_matrix(x+row*K,K,rows,K);
  auto b=bank_matrix(w+(expert*N+col)*K,K,BN,K);
  auto c=bank_matrix(y+row*N+col,BN,rows,N);
  auto acc=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
  op.run(a,b,acc);
  auto dest=op.get_destination_cooperative_tensor<Matrix,Matrix,bfloat>();
  #pragma clang loop unroll(full)
  for(ushort i=0;i<dest.get_capacity();i++) dest[i]=bfloat(acc[i]);
  dest.store(c);
}
