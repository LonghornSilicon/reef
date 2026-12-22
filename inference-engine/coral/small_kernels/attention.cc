// Block flash attention over the int4 KV cache in PSRAM. Each 16-position
// block is DMA'd packed. Prefill unpacks it into dtcm.shared.attn.key_block
// and value_block for the matrix engine; decode (one query) works on the
// packed block in registers and unpacks only the newest block, to insert
// the new token. The newest block is repacked and written back.

#include "common.hpp"

namespace npu {

// ---- Attention ------------------------------------------------------------
// The signed int4 values of a packed block, as int8: low and high nibbles.
E2E_INLINE vint8m4_t low_i4(vint8m4_t packed, size_t vl) {
    return __riscv_vsra_vx_i8m4(__riscv_vsll_vx_i8m4(packed, 4, vl), 4, vl);
}
E2E_INLINE vint8m4_t high_i4(vint8m4_t packed, size_t vl) {
    return __riscv_vsra_vx_i8m4(packed, 4, vl);
}
// Byte j (0..3) of a little-endian word, as int8 / uint8.
E2E_INLINE int8_t byte_i8(uint32_t word, uint32_t j) {
    return static_cast<int8_t>(word >> (8 * j));
}
E2E_INLINE uint8_t byte_u8(uint32_t word, uint32_t j) {
    return static_cast<uint8_t>(word >> (8 * j));
}

// One KV block for a single query token (decode), straight from the packed
// block, on the vector unit. With one query row the matrix engine would use
// one row of the array and need a register per k-step for each operand;
// here each k-step is one widening multiply-add of a scalar and a vector.
// - S = q K^T: packed K^T row i (16 keys) holds dims i (low nibble) and
//   i + 16 (high); S[key] = sum_d q[d] K[d][key], accumulated in int16
//   (|S| <= 32 x 8 x 8 = 2048), four partial sums.
// - O += P V: packed V row p (32 dims) holds positions p (low) and p + 8
//   (high); the A operand of the old vtmmu was the byte u = probs[key],
//   unsigned, so the block's sum is sum_key u[key] V[key][dim], in int16
//   (|sum| <= 16 x 255 x 8 = 32640).
// Both are the integers the old vtmm produced, so everything after them is
// unchanged. State uses lane 0 of row_max / row_sum; out_acc[dim] holds the
// output; q_head holds the head's query (token 0) contiguously.
static void attend_row(uint32_t block, const uint8_t* key_packed,
                       const uint8_t* value_packed, uint32_t query_pos,
                       bool local) {
    Softmax& state = dtcm.scratch.softmax;
#if E2E_A_BITS == 4 && E2E_KV_BITS == 4
    const auto* q_words = reinterpret_cast<const uint32_t*>(state.q_head);
    vint16m2_t partial0 = __riscv_vmv_v_x_i16m2(0, 16);
    vint16m2_t partial1 = partial0;
    vint16m2_t partial2 = partial0;
    vint16m2_t partial3 = partial0;
    for (uint32_t row0 = 0; row0 < kHeadDim / 2; row0 += 4) {
        // Packed rows row0..row0+3: dims row0.. (low), row0+16.. (high).
        const vint8m4_t packed = __riscv_vreinterpret_v_u8m4_i8m4(
            __riscv_vle8_v_u8m4(key_packed + row0 * 16, 64));
        const vint8m4_t low = low_i4(packed, 64);
        const vint8m4_t high = high_i4(packed, 64);
        const uint32_t q_low = q_words[row0 / 4];
        const uint32_t q_high = q_words[(row0 + 16) / 4];
#define E2E_QK(j)                                                              \
    partial##j = __riscv_vwmacc_vx_i16m2(                                      \
        partial##j, byte_i8(q_low, j), __riscv_vget_v_i8m4_i8m1(low, j), 16);  \
    partial##j = __riscv_vwmacc_vx_i16m2(                                      \
        partial##j, byte_i8(q_high, j), __riscv_vget_v_i8m4_i8m1(high, j), 16);
        E2E_QK(0) E2E_QK(1) E2E_QK(2) E2E_QK(3)
#undef E2E_QK
    }
    const vint32m4_t raw = __riscv_vsext_vf2_i32m4(
        __riscv_vadd_vv_i16m2(__riscv_vadd_vv_i16m2(partial0, partial1, 16),
                              __riscv_vadd_vv_i16m2(partial2, partial3, 16),
                              16),
        16);
#else
    // Wider types: each product fits int16, their sum needs int32.
    const auto* q = state.q_head;
    vint32m4_t sum0 = splat(0);
    vint32m4_t sum1 = sum0;
    auto add = [](vint32m4_t sum, vint8m1_t keys, int8_t dim) {
        return __riscv_vwadd_wv_i32m4(
            sum, __riscv_vwmul_vx_i16m2(keys, dim, 16), 16);
    };
    constexpr uint32_t kKeyRows16 = kKvBytes / 16; // stored rows of 16 keys
    for (uint32_t row = 0; row < kKeyRows16; row += 2) {
        const vint8m2_t keys = __riscv_vreinterpret_v_u8m2_i8m2(
            __riscv_vle8_v_u8m2(key_packed + row * 16, 32));
#if E2E_KV_BITS == 8
        sum0 = add(sum0, __riscv_vget_v_i8m2_i8m1(keys, 0), q[row]);
        sum1 = add(sum1, __riscv_vget_v_i8m2_i8m1(keys, 1), q[row + 1]);
#else
        const vint8m2_t low = __riscv_vsra_vx_i8m2(
            __riscv_vsll_vx_i8m2(keys, 4, 32), 4, 32);
        const vint8m2_t high = __riscv_vsra_vx_i8m2(keys, 4, 32);
        sum0 = add(sum0, __riscv_vget_v_i8m2_i8m1(low, 0), q[row]);
        sum1 = add(sum1, __riscv_vget_v_i8m2_i8m1(low, 1), q[row + 1]);
        sum0 = add(sum0, __riscv_vget_v_i8m2_i8m1(high, 0),
                   q[row + kKeyRows16]);
        sum1 = add(sum1, __riscv_vget_v_i8m2_i8m1(high, 1),
                   q[row + kKeyRows16 + 1]);
#endif
    }
    const vint32m4_t raw = __riscv_vadd_vv_i32m4(sum0, sum1, 16);
#endif
    // Key positions of this block's 16 lanes; visible: oldest <= key <= query.
    const vuint32m4_t key_pos =
        __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(16), block * 16, 16);
    const uint32_t oldest =
        (local && query_pos >= kLocalWindow) ? query_pos - kLocalWindow + 1 : 0;
    const vbool8_t valid = __riscv_vmand_mm_b8(
        __riscv_vmsleu_vx_u32m4_b8(key_pos, query_pos, 16),
        __riscv_vmsgeu_vx_u32m4_b8(key_pos, oldest, 16), 16);
    const vint32m4_t scores =
        __riscv_vmerge_vvm_i32m4(splat(kNegInf), raw, valid, 16);
    const int32_t block_max =
        __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m4_i32m1(
            scores, __riscv_vmv_s_x_i32m1(kNegInf, 1), 16));
    const int32_t m_old = state.row_max[0];
    const int32_t m_new = block_max > m_old ? block_max : m_old;
    const uint32_t gap = static_cast<uint32_t>(m_new - m_old) >> kExpShift;
    const int32_t alpha = dtcm.exp_table[gap < 255 ? gap : 255];
    vint32m4_t prob = exp_lut(__riscv_vrsub_vx_i32m4(scores, m_new, 16));
    prob = __riscv_vmerge_vvm_i32m4(splat(0), prob, valid, 16);
    const int32_t prob_sum = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m4_i32m1(prob, __riscv_vmv_s_x_i32m1(0, 1), 16));
    // P as 16 bytes u[key] (prob - 128 as int8, read unsigned).
    __riscv_vse8_v_u8m1(state.probs,
                        __riscv_vreinterpret_v_i8m1_u8m1(
                            to_i8(__riscv_vsub_vx_i32m4(prob, 128, 16))),
                        16);
    state.row_max[0] = m_new;
    state.row_sum[0] = ((state.row_sum[0] * alpha) >> 8) + prob_sum;
#if E2E_KV_BITS == 8
    vint32m8_t block_out = __riscv_vmv_v_x_i32m8(0, kHeadDim);
    for (uint32_t key = 0; key < 16; ++key) {
        const vint8m2_t value = __riscv_vreinterpret_v_u8m2_i8m2(
            __riscv_vle8_v_u8m2(value_packed + key * kHeadDim, kHeadDim));
        block_out = __riscv_vwadd_wv_i32m8(
            block_out,
            __riscv_vwmulsu_vx_i16m4(value, state.probs[key], kHeadDim),
            kHeadDim);
    }
#else
    const auto* u_words = reinterpret_cast<const uint32_t*>(state.probs);
    vint16m4_t pv0 = __riscv_vmv_v_x_i16m4(0, kHeadDim);
    vint16m4_t pv1 = pv0;
    for (uint32_t row0 = 0; row0 < 8; row0 += 2) {
        // Packed rows row0, row0+1: positions row0.. (low), row0+8.. (high).
        const vint8m4_t packed = __riscv_vreinterpret_v_u8m4_i8m4(
            __riscv_vle8_v_u8m4(value_packed + row0 * kHeadDim, 2 * kHeadDim));
        const vint8m4_t low = low_i4(packed, 2 * kHeadDim);
        const vint8m4_t high = high_i4(packed, 2 * kHeadDim);
        const uint32_t u_low = u_words[row0 / 4];
        const uint32_t u_high = u_words[(row0 + 8) / 4];
#define E2E_PV(j)                                                              \
    pv##j = __riscv_vwmaccus_vx_i16m4(pv##j, byte_u8(u_low, row0 % 4 + j),    \
                                      __riscv_vget_v_i8m4_i8m2(low, j),        \
                                      kHeadDim);                               \
    pv##j = __riscv_vwmaccus_vx_i16m4(pv##j, byte_u8(u_high, row0 % 4 + j),   \
                                      __riscv_vget_v_i8m4_i8m2(high, j),       \
                                      kHeadDim);
        E2E_PV(0) E2E_PV(1)
#undef E2E_PV
    }
    const vint32m8_t block_out = __riscv_vsext_vf2_i32m8(
        __riscv_vadd_vv_i16m4(pv0, pv1, kHeadDim), kHeadDim);
#endif
    const vint32m8_t scaled = __riscv_vsra_vx_i32m8(
        __riscv_vmul_vx_i32m8(__riscv_vle32_v_i32m8(state.out_acc, kHeadDim),
                              alpha, kHeadDim),
        8, kHeadDim);
    __riscv_vse32_v_i32m8(state.out_acc,
                          __riscv_vadd_vv_i32m8(scaled, block_out, kHeadDim),
                          kHeadDim);
}

// One KV block (16 positions) for head h: online-softmax update of m, l, acc.
static void attend_block(uint32_t head, uint32_t block,
                         const uint8_t* key_block, const uint8_t* value_block,
                         uint32_t tokens, uint32_t start_pos, bool local) {
    Softmax& state = dtcm.scratch.softmax;
    vtzero();
    config_int8(tokens);
    mac<true>(dtcm.shared.attn.query + head * kHeadDim * kBlockTokens,
              kBlockTokens, key_block, 16, kHeadDim / 4); // S = Q K^T
    const vuint32m4_t query_pos =
        __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(16), start_pos, 16);
    const vint32m4_t neg_inf = splat(kNegInf);
    auto valid = [&](uint32_t key) {
        vbool8_t ok = __riscv_vmsgeu_vx_u32m4_b8(query_pos, key, 16);
        if (local) {
            ok = __riscv_vmand_mm_b8(
                ok,
                __riscv_vmsltu_vx_u32m4_b8(query_pos, key + kLocalWindow, 16),
                16);
        }
        return ok;
    };
    vint32m4_t block_max = neg_inf;
    for (uint32_t j = 0; j < 16; ++j) {
        block_max = __riscv_vmax_vv_i32m4(
            block_max,
            __riscv_vmerge_vvm_i32m4(neg_inf, vtmv(kColumnSlice | j),
                                     valid(block * 16 + j), 16),
            16);
    }
    const vint32m4_t m_old = __riscv_vle32_v_i32m4(state.row_max, 16);
    const vint32m4_t m_new = __riscv_vmax_vv_i32m4(m_old, block_max, 16);
    const vint32m4_t alpha = exp_lut(__riscv_vsub_vv_i32m4(m_new, m_old, 16));
    vint32m4_t prob_sum = splat(0);
    for (uint32_t j = 0; j < 16; ++j) {
        vint32m4_t prob =
            exp_lut(__riscv_vsub_vv_i32m4(m_new, vtmv(kColumnSlice | j), 16));
        prob =
            __riscv_vmerge_vvm_i32m4(splat(0), prob, valid(block * 16 + j), 16);
        prob_sum = __riscv_vadd_vv_i32m4(prob_sum, prob, 16);
        __riscv_vse8_v_u8m1(state.probs + j * 16,
                            __riscv_vreinterpret_v_i8m1_u8m1(
                                to_i8(__riscv_vsub_vx_i32m4(prob, 128, 16))),
                            16);
    }
    __riscv_vse32_v_i32m4(state.row_max, m_new, 16);
    __riscv_vse32_v_i32m4(
        state.row_sum,
        __riscv_vadd_vv_i32m4(
            __riscv_vsra_vx_i32m4(
                __riscv_vmul_vv_i32m4(__riscv_vle32_v_i32m4(state.row_sum, 16),
                                      alpha, 16),
                8, 16),
            prob_sum, 16),
        16);
    for (uint32_t dim0 = 0; dim0 < kHeadDim;
         dim0 += 16) { // O += P V, 16 dims per tile
        vtzero();
        config_int8(tokens);
        mac<false>(state.probs, 16, value_block + dim0, kHeadDim, 4);
        for (uint32_t j = dim0; j < kHeadDim && j < dim0 + 16; ++j) {
            int32_t* acc_row = state.out_acc + j * 16;
            vint32m4_t value = __riscv_vmul_vv_i32m4(
                __riscv_vle32_v_i32m4(acc_row, 16), alpha, 16);
            value = __riscv_vadd_vv_i32m4(__riscv_vsra_vx_i32m4(value, 8, 16),
                                          vtmv(kColumnSlice | (j - dim0)), 16);
            __riscv_vse32_v_i32m4(acc_row, value, 16);
        }
    }
}

void attention(uint32_t layer, uint32_t tokens, uint32_t start_pos) {
    const bool local = (layer & 1) != 0;
    const uint32_t tail_col = start_pos & 15;
    const uint32_t tail_block = start_pos >> 4;
    const uint32_t first_block = (local && start_pos + 1 > kLocalWindow)
                                     ? (start_pos + 1 - kLocalWindow) >> 4
                                     : 0;
    const uint32_t key_base =
        kKeyCache + layer * kNumHeads * kKvBlocks * kKvBytes;
    const uint32_t value_base =
        kValueCache + layer * kNumHeads * kKvBlocks * kKvBytes;
    auto issue = [&](uint32_t head, uint32_t start_block, uint32_t buf) {
        const uint32_t count = (tail_block + 1 - start_block) < kKvChunk
                                   ? tail_block + 1 - start_block
                                   : kKvChunk;
        const uint32_t offset = (head * kKvBlocks + start_block) * kKvBytes;
        dma(key_base + offset, addr(dtcm.shared.attn.kv_buf[buf][0]),
            count * kKvBytes);
        dma(value_base + offset, addr(dtcm.shared.attn.kv_buf[buf][1]),
            count * kKvBytes);
    };
    uint32_t head = 0;
    uint32_t start_block = first_block;
    uint32_t buf = 0;
    issue(head, start_block, buf);
    while (true) {
        dma_wait();
        uint32_t next_head = head;
        uint32_t next_start = start_block + kKvChunk;
        if (next_start > tail_block) {
            ++next_head;
            next_start = first_block;
        }
        if (next_head < kNumHeads) {
            issue(next_head, next_start, buf ^ 1);
        }
        Softmax& state = dtcm.scratch.softmax;
        if (start_block == first_block) {
            __riscv_vse32_v_i32m4(state.row_max, splat(kNegInf), 16);
            __riscv_vse32_v_i32m4(state.row_sum, splat(0), 16);
            for (uint32_t j = 0; j < kHeadDim; ++j) {
                __riscv_vse32_v_i32m4(state.out_acc + j * 16, splat(0), 16);
            }
            if (tokens == 1) { // the head's query, contiguous (attend_row)
                __riscv_vse8_v_i8m2(
                    state.q_head,
                    __riscv_vlse8_v_i8m2(dtcm.shared.attn.query +
                                             head * kHeadDim * kBlockTokens,
                                         kBlockTokens, kHeadDim),
                    kHeadDim);
            }
        }
        for (uint32_t block = start_block;
             block <= tail_block && block < start_block + kKvChunk; ++block) {
            uint8_t* key_packed = dtcm.shared.attn.kv_buf[buf][0] +
                                  (block - start_block) * kKvBytes;
            uint8_t* value_packed = dtcm.shared.attn.kv_buf[buf][1] +
                                    (block - start_block) * kKvBytes;
            const bool tail = block == tail_block;
#if E2E_KV_BITS == 8 // int8 blocks are used in place
            int8_t* key_block = reinterpret_cast<int8_t*>(key_packed);
            uint8_t* value_block = value_packed;
#else
            int8_t* key_block = dtcm.shared.attn.key_block;
            uint8_t* value_block = dtcm.shared.attn.value_block;
            // Decode attends from the packed block; only the tail block is
            // unpacked, to insert the new token.
            if (tokens != 1 || tail) {
                unpack_i4(key_packed, key_block, kKvPacked);
                unpack_i4(value_packed, reinterpret_cast<int8_t*>(value_block),
                          kKvPacked);
            }
#endif
            if (tail) { // insert the new tokens at positions tail_col..
                for (uint32_t j = 0; j < kHeadDim; ++j) {
                    __riscv_vse8_v_i8m1(
                        key_block + j * 16 + tail_col,
                        __riscv_vle8_v_i8m1(dtcm.shared.attn.key +
                                                (head * kHeadDim + j) *
                                                    kBlockTokens,
                                            tokens),
                        tokens);
                }
                for (uint32_t row = 0; row < tokens; ++row) {
                    __riscv_vse8_v_u8m4(
                        value_block + (tail_col + row) * kHeadDim,
                        __riscv_vle8_v_u8m4(dtcm.shared.attn.value +
                                                row * kHidden + head * kHeadDim,
                                            kHeadDim),
                        kHeadDim);
                }
            }
            if (tokens == 1) {
                // Repack the tail block first and attend from it: pack and
                // unpack are exact inverses on int4 values.
                if (tail && E2E_KV_BITS == 4) {
                    pack_i4(key_block, key_packed, kKvPacked);
                    pack_i4(reinterpret_cast<const int8_t*>(value_block),
                            value_packed, kKvPacked);
                }
                attend_row(block, key_packed, value_packed, start_pos, local);
            } else {
                attend_block(head, block, reinterpret_cast<uint8_t*>(key_block),
                             value_block, tokens, start_pos, local);
                if (tail && E2E_KV_BITS == 4) {
                    pack_i4(key_block, key_packed, kKvPacked);
                    pack_i4(reinterpret_cast<const int8_t*>(value_block),
                            value_packed, kKvPacked);
                }
            }
            if (tail) { // write the newest block back
                const uint32_t offset = (head * kKvBlocks + block) * kKvBytes;
                dma(addr(key_packed), key_base + offset, kKvBytes);
                dma(addr(value_packed), value_base + offset, kKvBytes);
            }
        }
        if (start_block + kKvChunk >
            tail_block) {      // head done: O = (acc - 128 row_sum) / row_sum
            if (tokens == 1) { // one token: out_acc[dim], scalar row_sum
                const int32_t row_sum = state.row_sum[0];
                const int32_t recip = static_cast<int32_t>(
                    (1U << 20) / static_cast<uint32_t>(row_sum));
                for (uint32_t dim0 = 0; dim0 < kHeadDim; dim0 += 16) {
                    vint32m4_t out = __riscv_vsub_vx_i32m4(
                        __riscv_vle32_v_i32m4(state.out_acc + dim0, 16),
                        row_sum << 7, 16);
                    out = __riscv_vsra_vx_i32m4(
                        __riscv_vmul_vx_i32m4(out, recip, 16), 20, 16);
                    // Dims down column 0 of normed (rows kBlockTokens apart).
                    __riscv_vsse8_v_i8m1(
                        dtcm.normed + (head * kHeadDim + dim0) * kBlockTokens,
                        kBlockTokens, to_act(out),
                        kHeadDim - dim0 < 16 ? kHeadDim - dim0 : 16);
                }
            } else { // block of tokens: out_acc[dim][token], row_sum per token
                const vint32m4_t row_sum =
                    __riscv_vle32_v_i32m4(state.row_sum, 16);
                const vint32m4_t recip =
                    __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vdivu_vv_u32m4(
                        __riscv_vmv_v_x_u32m4(1U << 20, 16),
                        __riscv_vreinterpret_v_i32m4_u32m4(row_sum), 16));
                const vint32m4_t zero_point =
                    __riscv_vsll_vx_i32m4(row_sum, 7, 16);
                for (uint32_t j = 0; j < kHeadDim; ++j) {
                    vint32m4_t out_row = __riscv_vsub_vv_i32m4(
                        __riscv_vle32_v_i32m4(state.out_acc + j * 16, 16),
                        zero_point, 16);
                    out_row = __riscv_vsra_vx_i32m4(
                        __riscv_vmul_vv_i32m4(out_row, recip, 16), 20, 16);
                    __riscv_vse8_v_i8m1(dtcm.normed + (head * kHeadDim + j) *
                                                          kBlockTokens,
                                        to_act(out_row), kBlockTokens);
                }
            }
        }
        if (next_head >= kNumHeads) {
            break;
        }
        head = next_head;
        start_block = next_start;
        buf ^= 1;
    }
    dma_wait(); // the last write-backs
}

} // namespace npu
