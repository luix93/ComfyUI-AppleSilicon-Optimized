// Exact top-k in FP32 score order, with a deterministic original-tile
// tie-break. No locality band is meaningful after permutation. Audio and text
// and an incomplete final tile are outside the video budget.
inline uint spark_key(float score) {
    const uint bits=as_type<uint>(score==0.0f?0.0f:score);
    // Ascending radix order for decreasing floating-point scores.
    return (bits & 0x80000000u)?bits:(~bits & 0x7fffffffu);
}
inline uint spark_prefix(uint x,uint sg,uint lane,threadgroup uint *sums) {
    uint rank=simd_prefix_exclusive_sum(x);
    if(lane==31) sums[sg]=rank+x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<sg;++i) rank+=sums[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rank;
}
// One threadgroup per (head, tile). Read the BF16 rows by group and
// accumulate in FP32 before comparing means. Activations can have strides.
kernel void spark_means(device const bfloat *X, device const uint *order,
    device float4 *means, device const long *P, constant uint &which,
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint n=uint(P[17]), tile=group.x, head=group.y;
    const uint kh=which ? head : head/uint(P[16]);
    threadgroup float4 sums[128];
    float4 part=0;
    for(uint r=sg;r<64;r+=4) {
        const uint row=order[kh*n+tile*64+r];
        const device bfloat *src=X+i8a_index(P,which,head,row)+4*lane;
        part+=float4(src[0],src[1],src[2],src[3]);
    }
    sums[tid]=part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg) means[(head*(n/64)+tile)*32+lane]=
        ((sums[lane]+sums[32+lane])+(sums[64+lane]+sums[96+lane]))*(1.0f/64);
}

// Separate selection and a separate summary for each query head. Only the
// order is shared. The exact selected list is emitted in ascending tile ID.
kernel void spark_route(device const float4 *QC, device const float4 *KC,
    device uchar *routes, device uint *out, constant uint &J, constant uint &keep,
    constant uint &gqa, uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint h=group.y,bi=h*J+group.x,begin=0,end=J;
    routes+=bi*((J+63)/64*64);
    out+=bi*keep;
    if(J+tid < ((J+63)/64*64)) routes[J+tid]=0;
    threadgroup uint keys[2048];
    threadgroup atomic_uint hist[256];
    threadgroup uint shared[4];
    threadgroup uint2 selected;
    const float4 qc=QC[bi*32+lane];
    for(uint j=sg;j<J;j+=4) {
        float score=simd_sum(dot(qc,KC[((h/gqa)*J+j)*32+lane]));
        if(lane==0) keys[j]=spark_key(score);
    }
    uint cut=0,under=0,mask=0;
    for(uint pass=0;pass<4;++pass) {
        const uint shift=24-8*pass;
        atomic_store_explicit(hist+tid,0,memory_order_relaxed);
        atomic_store_explicit(hist+128+tid,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=begin+tid;j<end;j+=128) {
            uint val=keys[j];
            if((val&mask)==cut) atomic_fetch_add_explicit(hist+((val>>shift)&255u),1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint a=atomic_load_explicit(hist+2*tid,memory_order_relaxed);
        uint b=atomic_load_explicit(hist+2*tid+1,memory_order_relaxed);
        uint rank=under+spark_prefix(a+b,sg,lane,shared);
        if(rank<keep && rank+a+b>=keep)
            selected=rank+a>=keep?uint2(2*tid,rank):uint2(2*tid+1,rank+a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cut|=selected.x<<shift;
        mask|=255u<<shift;
        under=selected.y;
    }
    const uint chunk=(J+127)/128,lo=tid*chunk,hi=min(lo+chunk,J);
    uint equal=0;
    for(uint j=lo;j<hi;++j) equal+=uint(keys[j]==cut);
    uint tied=spark_prefix(equal,sg,lane,shared);
    uint chosen=0,flags=0;
    for(uint j=lo;j<hi;++j) {
        bool on=keys[j]<cut || (keys[j]==cut && tied<keep-under);
        tied+=uint(keys[j]==cut);
        routes[j]=uchar(on);
        chosen+=uint(on);
        flags|=uint(on)<<(j-lo);
    }
    uint pos=spark_prefix(chosen,sg,lane,shared);
    for(uint j=lo;j<hi;++j) if(flags&(1u<<(j-lo))) out[pos++]=j;
}
