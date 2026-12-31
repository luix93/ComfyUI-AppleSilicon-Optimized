// Input fragments for MAGI-2 INT8 attention on the M5.
// The matrix-unit schedule follows magi2_expert.metal. See README.md and
// licenses/cider-MIT.txt. The probability and sink arithmetic are unchanged.
//
// Each shared head has a series of 64-token blocks, each 8192 bytes. Store
// K as 64 x 128 and V as 128 x 64 for the two transposed right operands.
// Every 16 x 32 fragment holds four char4 vectors per SIMD lane. Neither
// the number of KV heads nor the number of probability tiles is padded.
template<uint STRIPS>
inline uint magi_right_offset(uint n, uint k) {
  const uint lane = ((n & 4u) << 2) | ((n & 3u) << 1) | (k & 8u) | ((k >> 2) & 1u);
  const uint frag = (n / 32u)*STRIPS + k / 16u;
  return frag*512u + ((n/8u) & 3u)*128u + 4u*lane + (k & 3u);
}

inline uint magi_key_offset(uint token, uint channel) {
  return magi_right_offset<8>(token, channel);
}

inline uint magi_value_offset(uint token, uint channel) {
  return magi_right_offset<4>(channel, token);
}

// Both operands live in cooperative tensors. Accumulate 16 reduction
// channels at a time and emit exactly 16 x 64 INT32 values. Integer
// products and their sums fit in INT32 at both supported inner widths.
template<ushort STRIPS, typename Left, typename Result>
__attribute__((always_inline))
inline void magi_fragment_product(thread Left &input, const device int8_t *data,
                                  thread Result &output, uint lane) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
                                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto lhs = op.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
  auto rhs = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
  auto acc = op.get_destination_cooperative_tensor<
      mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(lhs)>,
      mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t<decltype(rhs)>,int>();
  #pragma clang loop unroll(full)
  for (ushort chunk=0; chunk<2; chunk++) {
    for (ushort i=0; i<16; i++) acc[i]=0;
    #pragma clang loop unroll(full)
    for (ushort ii=0; ii<STRIPS; ii++) {
      for (ushort i=0; i<8; i++) lhs[i]=input[ii*8+i];
      const device int8_t* frag = data + (chunk*STRIPS+ii)*512;
      for (ushort i=0; i<16; i++) rhs[i] = frag[(i/4)*128 + lane*4 + i%4];
      op.run(lhs,rhs,acc);
    }
    for (ushort i=0; i<16; i++) output[chunk*16+i]=acc[i];
  }
}
