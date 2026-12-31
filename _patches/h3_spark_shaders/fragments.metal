// M5 INT8 matrix fragments. Layout follows this package's MAGI-2 M5
// backend and Cider's SIMD mapping (../../third_party/cider-MIT.txt).
// Each output column group uses 32 columns and 16 reduction lanes.
// K: (token, channel), V: (channel, token), both within one 64x128 block.
template<uint STRIPS>
inline uint spark_rhs(uint col, uint inner) {
    const uint lane = ((col & 4u) << 2) | ((col & 3u) << 1) | (inner & 8u) | ((inner >> 2) & 1u);
    const uint frag = (col / 32u)*STRIPS + inner / 16u;
    return frag*512u + ((col/8u) & 3u)*128u + 4u*lane + (inner & 3u);
}

template<ushort STRIPS, typename A, typename C>
__attribute__((always_inline))
inline void spark_mm(thread A &x0, thread A &x1, thread A &x2, thread A &x3,
                     const device int8_t *data, thread C &output, uint base, uint lane) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto lhs = op.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto rhs = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    auto acc = op.get_destination_cooperative_tensor<
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(lhs)>,
        mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rhs)>,int>();
    for (ushort i=0; i<16; i++) acc[i]=0;
    #pragma clang loop unroll(full)
    for (ushort j=0; j<STRIPS; j++) {
        for (ushort i=0; i<8; i++) {
            const ushort k=(j%2)*8+i;
            if constexpr (STRIPS==4) lhs[i]=x0[j*8+i];
            else lhs[i]=j<2?x0[k]:j<4?x1[k]:j<6?x2[k]:x3[k];
        }
        const device int8_t* frag = data + j*512;
        for (ushort i=0; i<16; i++) rhs[i] = frag[(i/4)*128 + lane*4 + i%4];
        op.run(lhs,rhs,acc);
    }
    for (ushort i=0; i<16; i++) output[base+i]=acc[i];
}
