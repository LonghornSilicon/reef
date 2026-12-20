// Token + position embeddings into the residual stream. Both tables are int4,
// one packed row of kRowBytes per entry.

#include "common.hpp"

namespace npu {

void embed(const uint32_t* ids, uint32_t tokens, uint32_t start_pos) {
    auto& buf = dtcm.shared.embed;
    for (uint32_t j = 0; j < tokens; ++j) {
        const uint32_t id = ids[j] < kVocab ? ids[j] : 0;
        dma(kTokenEmbed + id * kRowBytes, addr(buf.packed[j][0]), kRowBytes);
        dma(kPosEmbed + (start_pos + j) * kRowBytes, addr(buf.packed[j][1]),
            kRowBytes);
    }
    dma_wait();
    for (uint32_t j = 0; j < tokens; ++j) {
#if E2E_W_BITS == 8
        const auto* token_row = reinterpret_cast<int8_t*>(buf.packed[j][0]);
        const auto* pos_row = reinterpret_cast<int8_t*>(buf.packed[j][1]);
#else
        unpack_i4(buf.packed[j][0], buf.rows[0], kRowBytes);
        unpack_i4(buf.packed[j][1], buf.rows[1], kRowBytes);
        const int8_t* token_row = buf.rows[0];
        const int8_t* pos_row = buf.rows[1];
#endif
        for (uint32_t feature = 0; feature < kHidden; feature += 16) {
            const vint32m4_t sum = __riscv_vadd_vv_i32m4(
                load_i8(token_row + feature), load_i8(pos_row + feature),
                16);
            __riscv_vsse8_v_i8m1(dtcm.residual + feature * kBlockTokens + j,
                                 kBlockTokens, to_act(sum), 16);
        }
    }
}

} // namespace npu
