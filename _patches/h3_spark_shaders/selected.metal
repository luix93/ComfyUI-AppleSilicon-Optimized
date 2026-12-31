// Inside sol_attention's block traversal. Derived from CCV (BSD 3-Clause,
// ../../third_party/ccv-BSD-3-Clause.txt). The full-token tiles and the
// weighted summaries share one FP32 online softmax state M, L, O0..3.
// P is quantized relative to its own 64 columns so a large earlier score
// cannot round the entire current tile away. Its normalization stays FP32.
const ulong addr = (ulong(nh) * TP + c) * 128;
spark_mm<8>(CQ0, CQ1, CQ2, CQ3, KI_buf + addr,        S8,  0, lane);
spark_mm<8>(CQ0, CQ1, CQ2, CQ3, KI_buf + addr + 4096, S8, 16, lane);
const float qk_scale = QS[nh * TP / 16 + row / 16] * KS[nh * TP / 64 + block] * g;
#pragma clang loop unroll(full)
for (ushort i=0; i<S.get_capacity(); ++i) if (S.is_valid_element(i)) {
    S[i] = c + S.get_multidimensional_index(i)[0] < SOL_T ? float(S8[i]) * qk_scale : -INFINITY;
}
auto factor = qk.get_row_reduction_destination_cooperative_tensor<query_tile_t, key_value_tile_t, float>();
reduce_rows(S, factor, reduction_operation::max, -INFINITY);
#pragma clang loop unroll(full)
for (ushort i=0; i<M.get_capacity(); ++i) if (M.is_valid_element(i)) {
    const float next = max(M[i], factor[i]);
    correction[i] = fast::exp2(M[i] - next);
    M[i] = next;
}
#pragma clang loop unroll(full)
for (ushort i=0; i<S.get_capacity(); ++i) if (S.is_valid_element(i)) {
    S[i] = S[i] == -INFINITY ? 0 : fast::exp2(S[i] - *factor.map_iterator(S.get_iterator(i)));
}
auto sum = qk.get_row_reduction_destination_cooperative_tensor<query_tile_t, key_value_tile_t, float>();
reduce_rows(S, sum, reduction_operation::sum, 0.0f);
const float pv_scale = VS[nh * TP / 64 + block] / 127.0f;
#pragma clang loop unroll(full)
for (ushort i=0; i<L.get_capacity(); ++i) if (L.is_valid_element(i)) {
    factor[i] = fast::exp2(factor[i] - M[i]);
    L[i] = L[i] * correction[i] + sum[i] * factor[i];
    factor[i] *= pv_scale;
}
simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
for (ushort i=0; i<S.get_capacity(); ++i) if (S.is_valid_element(i))
    P8[i] = int8_t(clamp(rint(S[i] * 127.0f), 0.0f, 127.0f));
spark_mm<4>(P8, P8, P8, P8, VI_buf + addr + 0, O8, 0, lane);
#pragma clang loop unroll(full)
for (ushort i=0; i<O0.get_capacity(); ++i) if (O0.is_valid_element(i)) {
    const auto rc = O0.get_iterator(i);
    O0[i] = fma(float(O8[i]), *factor.map_iterator(rc), O0[i] * *correction.map_iterator(rc));
}
spark_mm<4>(P8, P8, P8, P8, VI_buf + addr + 2048, O8, 0, lane);
#pragma clang loop unroll(full)
for (ushort i=0; i<O1.get_capacity(); ++i) if (O1.is_valid_element(i)) {
    const auto rc = O1.get_iterator(i);
    O1[i] = fma(float(O8[i]), *factor.map_iterator(rc), O1[i] * *correction.map_iterator(rc));
}
spark_mm<4>(P8, P8, P8, P8, VI_buf + addr + 4096, O8, 0, lane);
#pragma clang loop unroll(full)
for (ushort i=0; i<O2.get_capacity(); ++i) if (O2.is_valid_element(i)) {
    const auto rc = O2.get_iterator(i);
    O2[i] = fma(float(O8[i]), *factor.map_iterator(rc), O2[i] * *correction.map_iterator(rc));
}
spark_mm<4>(P8, P8, P8, P8, VI_buf + addr + 6144, O8, 0, lane);
#pragma clang loop unroll(full)
for (ushort i=0; i<O3.get_capacity(); ++i) if (O3.is_valid_element(i)) {
    const auto rc = O3.get_iterator(i);
    O3[i] = fma(float(O8[i]), *factor.map_iterator(rc), O3[i] * *correction.map_iterator(rc));
}
