// Prearrange each 32x128 right operand at BF16 storage precision. Each
// thread reads two quads for its own cooperative-tensor lane. Zero the
// sink and tail here, with no change to valid entries.
kernel void right_pair(device const bfloat4 *K [[buffer(0)]],
                       device const bfloat4 *V [[buffer(1)]],
                       device bfloat4 *KP [[buffer(2)]],
                       device bfloat4 *VP [[buffer(3)]],
                       constant uint &n [[buffer(4)]],
                       constant uint &kvheads [[buffer(5)]],
                       uint2 tid [[thread_position_in_grid]]){
    const uint block=tid.x/512u, h=tid.y;
    const uint frag=(tid.x>>5)&15, lane=tid.x&31;
    const uint depth=frag/2, token=frag%2;
    const short2 pos=BaseMPPFrag<true>::get_coord();
    const uint index=block*32+token*16+uint(pos.y);
    const uint col=depth*4+uint(pos.x)/4;
    const uint start=(h*(n/32+1)+block)*1024;
    const uint vi=(depth/2)*4+token*2+depth%2;
    #pragma clang loop unroll(full)
    for (uint r=0;r<2;r++) {
        const uint row=index+8*r;
        const uint src=(row*kvheads+h)*32+col;
        const uint dst=start+r*32+lane;
        KP[frag*64+dst]=row<n?K[src]:bfloat4(0);
        VP[vi*64+dst]=row<n?V[src]:bfloat4(0);
    }
}

// Keep the ordered FP32 contractions, sink and row updates of the pinned
// PyTorch implementation. See PyTorch-LICENSE.txt. Use four query heads
// from one K/V group. A SIMD group holds one 16-row strip (MB). Each
// QK and PV product consumes two consecutive depth fragments (KB, VB).
// Keep the layout fixed on the tested Apple10 device.
#define MB 1
#define KB 2
#define VB 2
#define NSIMD 4
#define LOCK 2
using Frag=BaseMPPFrag<true>;
using QTile=MPPTile<bfloat,1,1,Frag>;
using Score=MPPTile<float,1,2,Frag>;
using Output=MPPTile<float,1,8,Frag>;

template <typename T>
using Unqualified = mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<T>;

template<bool trans,ushort K,class Left,class Dest>
inline void product(thread Left &left,device const bfloat* right,thread Dest& dest,
                    ushort d,ushort start,uint lane){
  using namespace mpp::tensor_ops;
  using A=conditional_t<trans,bfloat,float>;
  constexpr auto desc=matmul2d_descriptor(MB*16,32,K*16,false,trans,true,matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc,execution_simdgroup> op;
  auto ct_a=op.template get_left_input_cooperative_tensor<A,bfloat,float>();
  auto ct_b=op.template get_right_input_cooperative_tensor<A,bfloat,float>();
  auto ct_c=op.template get_destination_cooperative_tensor<Unqualified<decltype(ct_a)>,Unqualified<decltype(ct_b)>,float>();
  MPP_PRAGMA_UNROLL
  for(short m=0;m<MB;m++){
    MPP_PRAGMA_UNROLL
    for(short i=0;i<K*8;i++){
      if constexpr(trans) ct_a[m*(K*8)+i]=left[m][d+i/8].elems()[i%8];
      else ct_a[m*(K*8)+i]=left[m].elems()[d*8+i];
    }
    MPP_PRAGMA_UNROLL
    for(short i=0;i<16;i++) ct_c[m*16+i]=dest[m].elems()[start+i];
  }
  MPP_PRAGMA_UNROLL
  for(short i=0;i<K*16;i++) ct_b[i]=right[(i/4)*128+lane*4+i%4];
  op.run(ct_a,ct_b,ct_c);
  MPP_PRAGMA_UNROLL
  for(short m=0;m<MB;m++){
    MPP_PRAGMA_UNROLL
    for(short i=0;i<16;i++) dest[m].elems()[start+i]=ct_c[m*16+i];
  }
}

[[max_total_threads_per_threadgroup(NSIMD*32)]]
kernel void native_sink(
    device const bfloat* Q [[buffer(0)]],device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],device bfloat* O [[buffer(3)]],
    device const bfloat* sink [[buffer(4)]],constant uint &n [[buffer(5)]],
    constant uint &heads [[buffer(6)]],constant uint &kvheads [[buffer(7)]],
    constant float &scale [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint h=group.y*NSIMD+sg, g=h/(heads/kvheads);
  const uint row=group.x*16u*MB;
  const uint qstep=heads*128u;
  const uint tiles=n/32u+1u;
  Q+=h*128;
  O+=h*128;
  K+=g*tiles*4096u;
  V+=g*tiles*4096u;
  const float logScale=scale*1.44269504089f;
  const float bias=float(sink[h])*1.44269504089f;
  const uint c=Frag::get_coord().x;
  float2 peak[MB],total[MB];
  Output out[MB];
  QTile q[MB][8];
  MPP_PRAGMA_UNROLL
  for(short m=0;m<MB;m++){
    const uint safe=min(row+m*16,n-1u);
    const uint valid=n-safe;
    peak[m]=float2(-INFINITY);
    total[m]=float2(0);
    out[m].clear();
    MPP_PRAGMA_UNROLL
    for(short d=0;d<8;d++) {
      if(valid>=16) q[m][d].load(Q+safe*qstep+d*16,qstep);
      else q[m][d].load_rows(Q+safe*qstep+d*16,qstep,int(valid));
    }
  }
  for(uint t=0;t<tiles;++t) {
    Score scores[MB];
    MPP_PRAGMA_UNROLL
    for(short m=0;m<MB;m++) scores[m].clear();
    MPP_PRAGMA_UNROLL
    for(short d=0;d<8;d+=KB) product<true,KB>(q,K+d*512u,scores,d,0,lane);
    MPP_PRAGMA_UNROLL
    for(short m=0;m<MB;m++){
      MPP_PRAGMA_UNROLL
      for(short j=0;j<16;++j) scores[m].elems()[j]*=logScale;
      if(t==tiles-1) {
        MPP_PRAGMA_UNROLL
        for (short j=0;j<16;++j){
          const uint col=c+(j/8)*16+j%4;
          if(col==(n%32)) scores[m].elems()[j]=bias;
          if(col>(n%32)) scores[m].elems()[j]=-INFINITY;
        }
      }
      float2 next=peak[m];
      scores[m].row_reduce<MaxOp>(next);
      scores[m].row_bin_op<ExpSubOp>(next);
      // Only a multiplication by exp2(0) can be elided. Include all scores.
      if(simd_any(any(peak[m]!=next))){
        float2 factor=fast::exp2(peak[m]-next);
        total[m]*=factor;
        out[m].row_bin_op<MulOp>(factor);
        peak[m]=next;
      }
      scores[m].row_reduce<SumOp>(total[m]);

    }
    MPP_PRAGMA_UNROLL
    for(short d=0;d<8;d+=2) {
      MPP_PRAGMA_UNROLL
      for(short k=0;k<2;k+=VB) product<false,VB>(scores,V+(d+k)*512u,out,k,d*8,lane);
    }
    if((t%LOCK)==0) threadgroup_barrier(mem_flags::mem_none);
    K+=4096;
    V+=4096;
  }
  threadgroup_barrier(mem_flags::mem_none);
  MPP_PRAGMA_UNROLL
  for(short m=0;m<MB;m++){
    uint idx=row+m*16;
    if(idx<n){
      float2 rcp=1.0f/total[m];
      out[m].row_bin_op<MulOp>(rcp);
      if(n-idx>=16) out[m].store(O+idx*qstep,qstep);
      else out[m].store_rows(O+idx*qstep,qstep,int(n-idx));
    }
  }
}
