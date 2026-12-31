// Fused gather, selected-token quantization, and Spark-Reweight.
// sol_prepare_summaries receives WK and WV. The router sees the ordinary
// query and key means. No full-size BF16 permutation buffer is needed.
inline float spark_amax(float4 x) {
    float2 m=max(abs(x.xy),abs(x.zw));
    return max(m.x,m.y);
}
inline char4 spark_int8(float4 x,float inv) {
    return char4(clamp(rint(x*inv),-127.0f,127.0f));
}
inline uint spark_src(device const uint* order, constant Params& p, uint h, uint t) {
    if(t<p.begin || t>=p.end) return min(t,SOL_T-1);
    const uint n=p.end-p.begin;
    return p.begin+min(order[h*n+t-p.begin],n-1);
}

kernel void spark_pack(device const packed_bfloat4* Q [[buffer(0)]],
    device const packed_bfloat4* K [[buffer(1)]], device const packed_bfloat4* V [[buffer(2)]],
    device float4* QC [[buffer(4)]], device half4* KC [[buffer(5)]], device float4* WV [[buffer(6)]],
    device char4* QI [[buffer(9)]], device char4* KI [[buffer(10)]], device char4* VI [[buffer(11)]],
    device float* QS [[buffer(12)]], device float* KS [[buffer(13)]], device float* VS [[buffer(14)]],
    device const float4* mean [[buffer(15)]], constant Params& p [[buffer(21)]],
    device float* multiplicity [[buffer(22)]], device const uint* order [[buffer(23)]],
    device const float4* anchor [[buffer(24)]], device half4* WK [[buffer(25)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint J=(SOL_T+63)/64, JP=(J+63)/64*64;
    const uint h=group.y,j=group.x,first=j*64,base=first+sg*16;
    const uint bi=h*J+j,si=h*JP+j;
    const bool live=first>=p.begin && first<p.end;
    const float4 vm=mean[h*32+lane],a=anchor[h*32+lane];
    threadgroup float weights[64];
    threadgroup float3 maxima[4];
    threadgroup float4 sum0[128],sum1[128];
    float qmax=0,kmax=0,vmax=0;
    float4 qs=0,ks=0;
    for(uint r=0;r<16;++r) {
        const uint t=base+r;
        const ulong pos=(ulong(h)*SOL_T+spark_src(order,p,h,t))*32+lane;
        const float4 q=float4(Q[pos]),k=float4(K[pos]),v=float4(V[pos])-vm;
        if(t<SOL_T) {
            qmax=max(qmax,spark_amax(q));
            kmax=max(kmax,spark_amax(k));
            vmax=max(vmax,spark_amax(v));
        }
        qs+=q; ks+=k;
        const float z=simd_sum(dot(a,k))*(p.scale*1.4426950408889634f);
        if(lane==0) weights[sg*16+r]=z;
    }
    sum0[tid]=qs; sum1[tid]=ks;
    qmax=simd_max(qmax); kmax=simd_max(kmax); vmax=simd_max(vmax);
    if(lane==0) maxima[sg]=float3(qmax,kmax,vmax);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        QC[bi*32+lane]=((sum0[lane]+sum0[32+lane])+(sum0[64+lane]+sum0[96+lane]))*(1.0f/64);
        KC[si*32+lane]=half4(((sum1[lane]+sum1[32+lane])+(sum1[64+lane]+sum1[96+lane]))*(1.0f/64));
    }
    if(sg==1) {
        float2 z=float2(weights[lane],weights[lane+32]);
        z-=simd_max(max(z.x,z.y));
        const float2 wt=fast::exp2(z);
        const float denom=simd_sum(wt.x+wt.y);
        const float expected=simd_sum(dot(wt,z))/denom;
        // exp(entropy) = sum(exp2(z - max)) * exp2(-E[z - max]).
        // The attention kernel applies this once to both numerator and denominator.
        if(lane==0) multiplicity[si]=live?clamp(denom*fast::exp2(-expected),1.0f,64.0f):0.0f;
        weights[lane]=wt.x/denom;
        weights[lane+32]=wt.y/denom;
    }
    const float2 mx=max(max(maxima[0].yz,maxima[1].yz),max(maxima[2].yz,maxima[3].yz));
    const float3 mag=float3(qmax,mx);
    const float3 peak=select(float3(1),mag,mag>0.0f);
    const float3 inv=127.0f/peak;
    if(lane==0) {
        QS[bi*4+sg]=peak.x/127.0f;
        if(sg==0) { KS[bi]=peak.y/127.0f; VS[bi]=peak.z/127.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 wk=0,wv=0;
    for(uint r=0;r<16;++r) {
        const uint t=base+r;
        const ulong pos=(ulong(h)*SOL_T+spark_src(order,p,h,t))*32+lane;
        const ulong dest=(ulong(bi)*64+sg*16+r)*32+lane;
        const float4 q=float4(Q[pos]),k=float4(K[pos]),v=float4(V[pos])-vm;
        QI[dest]=t<SOL_T?spark_int8(q,inv.x):char4(0);
        const uint token=sg*16+r;
        KI[bi*2048+spark_rhs<8>(token,lane*4)/4]=t<SOL_T?spark_int8(k,inv.y):char4(0);
        const char4 value=t<SOL_T?spark_int8(v,inv.z):char4(0);
        for(uint i=0;i<4;i++) ((device char*)VI)[bi*8192+spark_rhs<4>(lane*4+i,token)]=value[i];
        wk+=weights[sg*16+r]*k;
        wv+=weights[sg*16+r]*v;
    }
    sum0[tid]=wk; sum1[tid]=wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        WK[si*32+lane]=half4((sum0[lane]+sum0[32+lane])+(sum0[64+lane]+sum0[96+lane]));
        WV[si*32+lane]=(sum1[lane]+sum1[32+lane])+(sum1[64+lane]+sum1[96+lane]);
    }
}

// Exact top-k in FP32 score order, with a deterministic original-tile
// tie-break. No locality band is meaningful after permutation. Global sinks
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
kernel void spark_route(device const float4* QC [[buffer(4)]], device const half4* KC [[buffer(5)]],
    device uchar* routes [[buffer(8)]], device uint* bits [[buffer(20)]], constant Params& p [[buffer(21)]],
    device uint* counts [[buffer(26)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint J=(SOL_T+63)/64, JP=(J+63)/64*64, W=(J+31)/32;
    const uint h=group.y,qb=group.x,bi=h*J+qb,begin=p.begin/64,end=p.end/64;
    const uint keep=p.local_block_radius;
    routes+=ulong(bi)*J;
    bits+=ulong(bi)*W;
    if(qb<begin || qb>=end) {
        if(tid==0) counts[bi]=J;
        for(uint j=tid;j<J;j+=128) routes[j]=1;
        for(uint w=tid;w<W;w+=128) bits[w]=min(32u,J-w*32)==32?0xffffffffu:((1u<<(J-w*32))-1u);
        return;
    }
    threadgroup uint keys[J];
    threadgroup atomic_uint hist[256];
    threadgroup uint shared[4];
    threadgroup uint2 selected;
    float4 qc=QC[bi*32+lane];
    for(uint j=begin+sg;j<end;j+=4) {
        float score=simd_sum(dot(qc,float4(KC[(h*JP+j)*32+lane])));
        if(lane==0) keys[j]=spark_key(score*p.scale);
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
    // A thread owns a consecutive range so ties follow ascending block ID.
    constexpr uint chunk=(J+127)/128;
    const uint lo=tid*chunk,hi=min(lo+chunk,J);
    uint equal=0;
    for(uint j=lo;j<hi;++j) if(j>=begin && j<end && keys[j]==cut) ++equal;
    uint tied=spark_prefix(equal,sg,lane,shared);
    uint selected_count=0;
    for(uint j=lo;j<hi;++j) {
        bool on=j<begin || j>=end;
        if(!on) {
            on=keys[j]<cut || (keys[j]==cut && tied<keep-under);
            tied+=uint(keys[j]==cut);
        }
        routes[j]=uchar(on);
        selected_count+=uint(on);
    }
    uint sum=simd_sum(selected_count);
    if(lane==0) shared[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if(tid==0) counts[bi]=shared[0]+shared[1]+shared[2]+shared[3];
    for(uint w=sg;w<W;w+=4) {
        const uint j=w*32+lane;
        uint word=simd_sum(j<J && routes[j] ? (1u<<lane):0u);
        if(lane==0) bits[w]=word;
    }
}
