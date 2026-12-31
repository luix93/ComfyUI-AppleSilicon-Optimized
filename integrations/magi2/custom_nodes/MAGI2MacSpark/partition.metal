// Spark-Reblock for Apple GPUs. One shared key-derived order per KV group.
// Original implementation of Algorithm 1 in Tang et al., arXiv:2611.24256.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint D4 = SPARK_RANK / 4;
constant constexpr uint WIDTH = 256;


// Every head's output is a permutation of [0,N). Bounds are relative to the
// interior, so text, audio and a partial video block are never moved.
kernel void spark_normalize(device const packed_bfloat4 *raw,
                            device half4 *out, device int *order,
                            device const int *status,
                            constant uint &n, uint row [[thread_position_in_grid]]) {
    float dotp=0;
    float4 vec[D4];
    #pragma clang loop unroll(full)
    for (uint i=0; i<D4; ++i) {
        vec[i]=float4(raw[ulong(row)*D4+i]);
        dotp+=dot(vec[i],vec[i]);
    }
    const bool valid=status[row/n]==0 && dotp>0 && (as_type<uint>(dotp)&0x7f800000u)!=0x7f800000u;
    const float inv=valid?rsqrt(dotp):0;
    #pragma clang loop unroll(full)
    for (uint i=0; i<D4; ++i) out[row*D4+i]=valid?half4(vec[i]*inv):half4(0);
    order[row]=row%n;
}

// Prefix sums across a workgroup. Each lane publishes its own equal-key
// count. A single cut can bisect a run of identical features deterministically.
inline uint2 before(uint2 x, uint sg, uint lane, threadgroup uint2 *sums) {
    uint2 v=uint2(simd_prefix_exclusive_sum(x.x),simd_prefix_exclusive_sum(x.y));
    if (lane==31) sums[sg]=x+v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<sg;++i) v+=sums[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

inline float fprod(thread const float4 *x, thread const float4 *y) {
    float v=0;
    #pragma clang loop unroll(full)
    for (uint i=0;i<D4;++i) v+=dot(x[i],y[i]);
    return v;
}

inline void distant(thread const float4 *x, thread const float4 *pivot,
                    thread float4 *answer, uint lane) {
    float val=fprod(x,pivot);
    float best=simd_min(val);
    uint which=simd_min(val==best?lane:32u);
    #pragma clang loop unroll(full)
    for (uint i=0;i<D4;++i) answer[i]=simd_broadcast(x[i],ushort(min(which,31u)));
}

inline void center(thread const float4 *x, bool use, thread float4 *answer) {
    float4 v[D4];
    #pragma clang loop unroll(full)
    for (uint i=0;i<D4;++i) v[i]=simd_sum(use?x[i]:float4(0));
    float l=fprod(v,v);
    if(l>1e-12f) {
        const float inv=rsqrt(l);
        #pragma clang loop unroll(full)
        for (uint i=0;i<D4;++i) answer[i]=v[i]*inv;
    }
}

// One SIMD group per node. 32 equidistant landmarks always represent equal
// populations because both children have an integer number of 64-row tiles.
kernel void spark_directions(device const half4 *features, device const int *ids,
                             device float4 *dirs, constant uint &n, constant uint &groups,
                             uint2 xy [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint node=xy.x/32,h=xy.y,tiles=n/64;
    if(node>=groups) return;
    uint start=(tiles*node/groups)*64;
    uint len=(tiles*(node+1)/groups)*64-start;
    if(len<=64) return;
    uint at=start+((2*lane+1)*len)/64;
    uint row=h*n+uint(ids[h*n+at]);
    float4 x[D4],left[D4],right[D4];
    #pragma clang loop unroll(full)
    for(uint j=0;j<D4;++j) {
        x[j]=float4(features[row*D4+j]);
        right[j]=simd_broadcast(x[j],0);
    }
    distant(x,right,left,lane);
    distant(x,left,right,lane);
    for(uint step=0;step<2;++step) {
        bool positive=fprod(x,right)>fprod(x,left);
        center(x,!positive,left);
        center(x, positive,right);
    }
    if(lane==0) {
        for(uint i=0;i<D4;++i)
            dirs[(h*groups+node)*D4+i]=right[i]-left[i];
    }
}

// Two radix passes select the exact capacity cut in the 16-bit score domain.
// The score is a difference of two cosines in [-2,2]. Stable partitioning
// keeps original-ID tie order at every depth, including all-zero heads.
kernel void spark_split(device const half4 *features, device const int *ids,
                        device int *next, device const float4 *dirs,
                        device ushort *codes, constant uint &n, constant uint &groups,
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint node=group.x,h=group.y,tiles=n/64;
    uint start=(tiles*node/groups)*64;
    uint len=(tiles*(node+1)/groups)*64-start;
    uint base=h*n+start;
    ids+=base; next+=base; codes+=base;
    if(len<=64) {
        if(tid<len) next[tid]=ids[tid];
        return;
    }
    uint left=(tiles*(2*node+1)/(2*groups))*64-start;
    threadgroup atomic_uint hist[WIDTH];
    threadgroup uint2 scan[WIDTH/32];
    threadgroup uint2 selected;
    atomic_store_explicit(hist+tid,0,memory_order_relaxed);
    float4 dir[D4];
    #pragma clang loop unroll(full)
    for (uint j=0;j<D4;++j) dir[j]=dirs[(h*groups+node)*D4+j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=tid;t<len;t+=WIDTH) {
        uint index=h*n+uint(ids[t]);
        float delta=0;
        #pragma clang loop unroll(full)
        for (uint j=0;j<D4;++j) delta+=dot(float4(features[index*D4+j]),dir[j]);
        uint code=uint(clamp(rint(delta*16383.0f)+32768.0f,0.0f,65535.0f));
        codes[t]=ushort(code);
        atomic_fetch_add_explicit(hist+(code>>8),1u,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint cut=0,under=0;
    for(uint pass=0;pass<2;++pass) {
        const uint freq=atomic_load_explicit(hist+tid,memory_order_relaxed);
        uint rank=under+before(uint2(freq,0),sg,lane,scan).x;
        if(rank<left && rank+freq>=left) selected=uint2(tid,rank);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut=(cut<<8)|selected.x;
        under=selected.y;
        if(pass==0){
            atomic_store_explicit(hist+tid,0,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint t=tid;t<len;t+=WIDTH) {
                uint code=codes[t];
                if((code>>8)==cut) atomic_fetch_add_explicit(hist+(code&255u),1u,memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // Process contiguous strips, one per thread, to preserve order without
    // serializing the scatter over strips.
    const uint strip=(len+WIDTH-1)/WIDTH;
    const uint first=tid*strip,end=min(first+strip,len);
    uint2 counts=0;
    for(uint t=first;t<end;++t) {
        uint c=codes[t];
        counts+=uint2(uint(c<cut),uint(c==cut));
    }
    uint2 prefix=before(counts,sg,lane,scan);
    const uint needed=left-under;
    uint pos=prefix.x+min(prefix.y,needed);
    uint tie=prefix.y;
    for(uint t=first;t<end;++t) {
        uint c=codes[t];
        bool take=c<cut||(c==cut && tie<needed);
        next[take?pos:left+t-pos]=ids[t];
        pos+=uint(take);
        tie+=uint(c==cut);
    }
}
