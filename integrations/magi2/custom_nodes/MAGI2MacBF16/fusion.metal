// Visit independent 256-channel rotations in 16-row tiles. In each
// operation, the input to the rotation is rounded to BF16 before the MPP
// product, exactly as if it had been written to a separate tensor.
using Tile = tensor<threadgroup bfloat,dextents<int32_t,2>,tensor_inline>;
enum Transform { Glu, Attention, Expert, Normalized };

template<Transform op>
inline void transform(device const bfloat4 *x,device const float *factor,device const float4 *scale,
                      device bfloat *mat,device bfloat *out,uint width,uint length,
                      threadgroup bfloat4 *buf,uint group,uint tid) {
#pragma clang fp reassociate(off) contract(off)
    constexpr uint R=16, C=128;
    #pragma clang loop unroll(full)
    for (uint j=0;j<R;++j) {
        uint p=(group*R+j)*64+tid;
        bfloat4 z=0;
        if(p<length) {
            if constexpr(op==Glu) {
                uint a=p+(p/width)*width;
                bfloat4 gate=x[a],up=x[a+width];
                #pragma clang loop unroll(full)
                for(ushort i=0;i<4;i++) z[i]=act(float(gate[i]),float(up[i]),factor);
            } else if constexpr(op==Attention) {
                z=bfloat4(float4(x[p])*factor[p/32]);
            } else if constexpr(op==Expert) {
                z=x[(p/128)*2048+p%128];
            } else {
                z=bfloat4((float4(x[p])*factor[p/1536])*scale[p%1536]);
            }
        }
        buf[j*64+tid]=z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc=matmul2d_descriptor(R,C,256,false,true,true,matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroups<2>> rot;
    Tile lhs((threadgroup bfloat*)buf,dextents<int32_t,2>(256,R),array<int32_t,2>{1,256});
    const uint rows=min(R,length/64-group*R);
    #pragma clang loop unroll(full)
    for(uint j=0;j<256;j+=C) {
        auto rhs=bank_matrix(mat+j*256,256,C,256);
        auto dst=bank_matrix(out+group*R*256+j,C,rows,256);
        auto acc=rot.get_destination_cooperative_tensor<Tile,Matrix,float>();
        rot.run(lhs,rhs,acc);
        auto y=rot.get_destination_cooperative_tensor<Tile,Matrix,bfloat>();
        #pragma clang loop unroll(full)
        for(ushort i=0;i<y.get_capacity();i++) y[i]=bfloat(acc[i]);
        y.store(dst);
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void rotate_glu(
    device const bfloat4 *x [[buffer(0)]],device const float *factor [[buffer(1)]],
    device bfloat *mat [[buffer(2)]],device bfloat *out [[buffer(3)]],
    constant uint &width [[buffer(4)]],constant uint &length [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup bfloat4 buf[16*64];
    transform<Glu>(x,factor,nullptr,mat,out,width,length,buf,g,t);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void rotate_attention(
    device const bfloat4 *x [[buffer(0)]],device const float *factor [[buffer(1)]],
    device bfloat *mat [[buffer(2)]],device bfloat *out [[buffer(3)]],
    constant uint &width [[buffer(4)]],constant uint &length [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup bfloat4 buf[16*64];
    transform<Attention>(x,factor,nullptr,mat,out,width,length,buf,g,t);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void rotate_expert(
    device const bfloat4 *x [[buffer(0)]],device const float *factor [[buffer(1)]],
    device bfloat *mat [[buffer(2)]],device bfloat *out [[buffer(3)]],
    constant uint &width [[buffer(4)]],constant uint &length [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup bfloat4 buf[16*64];
    transform<Expert>(x,factor,nullptr,mat,out,width,length,buf,g,t);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void rotate_normalized(
    device const bfloat4 *x [[buffer(0)]],device const float *factor [[buffer(1)]],
    device bfloat *mat [[buffer(2)]],device bfloat *out [[buffer(3)]],
    constant uint &width [[buffer(4)]],constant uint &length [[buffer(5)]],
    device const float4 *scale [[buffer(6)]],
    uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup bfloat4 buf[16*64];
    transform<Normalized>(x,factor,scale,mat,out,width,length,buf,g,t);
}

