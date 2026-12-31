#include <metal_stdlib>
using namespace metal;

// Invert the stable expert sort and rank exactly eight contributions in ascending order.
kernel void invert(device const long* order [[buffer(0)]],device uint* positions [[buffer(1)]],
                   uint tid [[thread_position_in_grid]]){
    positions[order[tid]]=tid;
}

kernel void rank8(device uint *positions [[buffer(0)]],uint tid [[thread_position_in_grid]]){
    uint p[8];
    #pragma clang loop unroll(full)
    for (ushort a=0;a<8;++a) p[a]=positions[tid*8+a];
    #pragma clang loop unroll(full)
    for (ushort k=2;k<=8;k*=2){
        #pragma clang loop unroll(full)
        for(ushort j=k>>1;j>0;j>>=1){
            #pragma clang loop unroll(full)
            for (ushort a=0;a<8;++a){
                ushort b=a^j;
                if (b>a){
                    uint lo=min(p[a],p[b]),hi=max(p[a],p[b]);
                    p[a]=(a&k)?hi:lo;
                    p[b]=(a&k)?lo:hi;
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (ushort a=0;a<8;++a) positions[tid*8+a]=p[a];
}

kernel void aggregate(device const bfloat4 *rows [[buffer(0)]],
    device const uint *positions [[buffer(1)]],device const float *weights [[buffer(2)]],
    device bfloat4 *out [[buffer(3)]],constant uint &stride [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    const uint token=tid/128, col=tid%128;
    float4 sum=0;
    for(ushort j=0;j<8;++j){
        uint p=positions[token*8+j];
        sum+=float4(rows[p*128+col])*weights[p];
    }
    out[token*stride+col]=bfloat4(sum);
}

