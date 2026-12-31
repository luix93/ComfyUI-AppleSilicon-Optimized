// Gate + up + clamped SwiGLU followed by the original symmetric 256-channel transform.
// Only the BF16 tile lives across the barrier. No intermediate activation goes to DRAM.
// Both products retain the native FP32 accumulation order.
#define BM 32
#define BN 128
#define ROT_N 128
#define TRANSPOSE_W 1
#define NSG 4
#define SPLIT 2
using Shared = tensor<threadgroup bfloat, dextents<int32_t,2>, tensor_inline>;
inline void gate_tile(
    device bfloat *x,device bfloat *w,device bfloat *y,
    device const uint *tiles,device const float *tab,
    device bfloat *coeff,threadgroup bfloat *data,uint2 id) {
  constexpr int K=512;
  constexpr auto gate_desc=matmul2d_descriptor(BM,BN,K,false,true,true,matmul2d_descriptor::mode::multiply);
  constexpr auto rot_desc=matmul2d_descriptor(BM,ROT_N,256,false,TRANSPOSE_W,true,matmul2d_descriptor::mode::multiply);
  matmul2d<gate_desc,execution_simdgroups<NSG>> op;
  matmul2d<rot_desc,execution_simdgroups<NSG>> rot;
  const uint entry=3*(id.y/SPLIT);
  const uint row=tiles[entry]+(id.y%SPLIT)*BM,col=id.x*256;
  if(row>=tiles[entry+1]) return;
  const uint rows=min(uint(BM),tiles[entry+1]-row);
  const uint expert=tiles[entry+2];
  auto a=bank_matrix(x+row*K,K,rows,K);
  #pragma clang loop unroll(full)
  for(uint j=0;j<256;j+=BN) {
    auto b=bank_matrix(w+(expert*4096+col+j)*K,K,BN,K);
    auto u=bank_matrix(w+(expert*4096+2048+col+j)*K,K,BN,K);
    auto first=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    auto second=op.get_destination_cooperative_tensor<Matrix,Matrix,float>();
    op.run(a,b,first);
    op.run(a,u,second);
    auto dest=op.get_destination_cooperative_tensor<Matrix,Matrix,bfloat>();
    #pragma clang loop unroll(full)
    for(ushort i=0;i<dest.get_capacity();i++) dest[i]=act(first[i],second[i],tab);
    Shared hidden(data+j,dextents<int32_t,2>(BN,BM),array<int32_t,2>{1,256});
    dest.store(hidden);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Shared lhs(data,dextents<int32_t,2>(256,BM),array<int32_t,2>{1,256});
  #pragma clang loop unroll(full)
  for(uint j=0;j<256;j+=ROT_N) {
    auto rhs=bank_matrix(coeff+(TRANSPOSE_W?j*256:j),TRANSPOSE_W?256:ROT_N,TRANSPOSE_W?ROT_N:256,256);
    auto acc=rot.get_destination_cooperative_tensor<Shared,Matrix,float>();
    rot.run(lhs,rhs,acc);
    auto dest=rot.get_destination_cooperative_tensor<Shared,Matrix,bfloat>();
    #pragma clang loop unroll(full)
    for(ushort i=0;i<dest.get_capacity();i++) dest[i]=bfloat(acc[i]);
    auto target=bank_matrix(y+row*2048+col+j,ROT_N,rows,2048);
    dest.store(target);
  }
}

[[max_total_threads_per_threadgroup(NSG*32)]]
kernel void joined(
    device bfloat *x [[buffer(0)]],device bfloat *w [[buffer(1)]],device bfloat *y [[buffer(2)]],
    device const uint *tiles [[buffer(3)]],device const float *tab [[buffer(4)]],
    device bfloat *coeff [[buffer(5)]],uint2 id [[threadgroup_position_in_grid]]) {
  threadgroup bfloat data[BM*256];
  gate_tile(x,w,y,tiles,tab,coeff,data,id);
}

// Eight signed nibbles per uint. Multiply each by the original FP32 row
// scale before doing a single nearest-even conversion to BF16.
inline void decode8(device const uint* packed,device const float* scales,
                    device uint4* out,uint b,uint shift) {
  const uint v=packed[b];
  const float scale=scales[b>>shift];
  const char4 a=as_type<char4>((v&0x0f0f0f0fu)<<4)>>4;
  const char4 c=as_type<char4>(v)>>4;
  const ushort4 lo=as_type<ushort4>(bfloat4(float4(a)*scale));
  const ushort4 hi=as_type<ushort4>(bfloat4(float4(c)*scale));
  out[b]=uint4(lo)|(uint4(hi)<<16);
}

// Each 256-channel x 512-input block is 16,384 packed uints.
// Expand the first two blocks of every gate and up bank in advance.
kernel void prime_gate(
    device const uint* packed [[buffer(0)]],device const float* scales [[buffer(1)]],
    device uint4* out [[buffer(2)]],uint i [[thread_position_in_grid]]) {
  decode8(packed,scales,out,(i/32768u)*131072u+i%32768u,6);
}

// Interleave independent threadgroups. In stage 0 the product reads only
// blocks 0 and 1 while the decoder writes blocks 2 to 7, for each of the
// 64 gate banks and their 64 up banks. Stage 1 reads those six blocks
// while expanding the complete down bank. Dispatch boundaries order both
// producer/consumer pairs. There is no dependency between threadgroups.
[[max_total_threads_per_threadgroup(NSG*32)]]
kernel void expand_joined(
    device bfloat *x [[buffer(0)]],device bfloat *w [[buffer(1)]],device bfloat *y [[buffer(2)]],
    device const uint *tiles [[buffer(3)]],device const float *tab [[buffer(4)]],
    device bfloat *coeff [[buffer(5)]],device const uint *packed [[buffer(6)]],
    device const float *scales [[buffer(7)]],device uint4 *down [[buffer(8)]],
    constant uint &stage [[buffer(9)]],uint tid [[thread_index_in_threadgroup]],
    uint index [[threadgroup_position_in_grid]],uint count [[threadgroups_per_grid]]) {
  constexpr uint words=16384;
  const uint decoders=stage==0?768u:512u;
  const uint done=index*decoders/count;
  if((index+1)*decoders/count!=done){
    if(stage==0){
      const uint start=((done/6)*8+2+done%6)*words;
      #pragma clang loop unroll_count(4)
      for(uint p=0;p<words;p+=128) decode8(packed,scales,(device uint4*)w,start+p+tid,6);
    }else{
      #pragma clang loop unroll_count(4)
      for(uint p=0;p<words;p+=128) decode8(packed,scales,down,done*words+p+tid,8);
    }
    return;
  }
  threadgroup bfloat data[BM*256];
  const uint tile=index-done;
  const uint2 id=stage==0?uint2(tile%2,tile/2):uint2(2+tile%6,tile/6);
  gate_tile(x,w,y,tiles,tab,coeff,data,id);
}
