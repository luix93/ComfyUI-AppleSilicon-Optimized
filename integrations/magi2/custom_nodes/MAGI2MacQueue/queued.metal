// Use three gate blocks during the preceding down product. Prepare the five remaining blocks
// while executing those three, then the down bank while executing the final five.
[[max_total_threads_per_threadgroup(NSG*32)]]
kernel void queue_expand(
    device bfloat *x [[buffer(0)]],device bfloat *w [[buffer(1)]],device bfloat *y [[buffer(2)]],
    device const uint *tiles [[buffer(3)]],device const float *tab [[buffer(4)]],
    device bfloat *coeff [[buffer(5)]],device const uint *packed [[buffer(6)]],
    device const float *scales [[buffer(7)]],device uint4 *down [[buffer(8)]],
    constant uint &stage [[buffer(9)]],uint tid [[thread_index_in_threadgroup]],
    uint index [[threadgroup_position_in_grid]],uint count [[threadgroups_per_grid]]) {
  constexpr uint words=16384;
  const uint decoders=stage==0?640u:512u;
  const uint done=index*decoders/count;
  if((index+1)*decoders/count!=done){
    if(stage==0){
      const uint start=((done/5)*8+3+done%5)*words;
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
  const uint2 id=stage==0?uint2(tile%3,tile/3):uint2(3+tile%5,tile/5);
  gate_tile(x,w,y,tiles,tab,coeff,data,id);
}

#undef BM
#undef BN
// Work from two independent expert slices. Feed the original MPP parameters
// to the consumer and use disjoint destinations for the following slice.
// No device-wide ordering is assumed within this dispatch.
[[max_total_threads_per_threadgroup(128)]]
kernel void piped_down(device bfloat* x [[buffer(0)]],
    device bfloat *w [[buffer(1)]], device bfloat* y [[buffer(2)]],
    device const uint *tiles [[buffer(3)]],
    device const uint *packed [[buffer(4)]],
    device const float *scales [[buffer(5)]],
    device uint4 *nextGate [[buffer(6)]],
    device const uint4 *head [[buffer(7)]],
    device const long *tokens [[buffer(8)]],
    device uint4 *gathered [[buffer(9)]],
    constant uint& nextCount [[buffer(10)]], constant uint& prime [[buffer(11)]],
    constant uint& headRows [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]], uint index [[threadgroup_position_in_grid]],
    uint count [[threadgroups_per_grid]]) {
  constexpr uint steps=128u;
  const uint decodeTGs=prime ? (6291456u/(steps*128u)) : 0u;
  const uint gatherTGs=(nextCount+steps*2-1)/(steps*2);
  const uint workers=gatherTGs+decodeTGs;
  const uint done=index*workers/count;
  if((index+1)*workers/count!=done) {
      if(done<decodeTGs) {
          const uint pos=done*(steps*128u);
          const uint start=(pos/49152u)*131072u+pos%49152u;
          #pragma clang loop unroll_count(4)
          for(uint p=0;p<steps;++p)
              decode8(packed,scales,nextGate,start+tid+p*128u,6);
      } else {
          const uint first=(done-decodeTGs)*(steps*2)+(tid>>6);
          #pragma clang loop unroll_count(4)
          for(uint p=0;p<steps;++p){
              const uint r=first+p*2;
              if(r<nextCount){
                  const ulong choice=ulong(tokens[r]);
                  const uint vec=tid&63u;
                  gathered[r*64u+vec]=choice<headRows?head[uint(choice)*64u+vec]:uint4(0x7FC07FC0);
              }
          }
      }
      return;
  }
  const uint off=index-done;
  const uint2 group=uint2(off%4u,off/4u);
  const uint2 extent=uint2(4u,(count-workers)/4u);
  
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

