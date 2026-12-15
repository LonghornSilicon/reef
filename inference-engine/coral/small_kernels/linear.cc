// Linear layer on the Zvt matrix unit, int4 weights streamed from flash by
// DMA and unpacked into the B operand registers inside the MAC loop.

#include "common.hpp"

namespace npu {

// ---- Linear: out = act[K][16] x W[K x N] on the matrix engine ------------
// Walks the weight DMAs in flash order: a group's chunks, the last with the
// group's 256 B of biases, then the next group. No divisions: they cost the
// scalar divider up to 32 cycles each, per chunk.
struct WeightStream {
    uint32_t src;    // flash address of the next chunk
    uint32_t chunk;  // its index in its group
    uint32_t chunks; // chunks per group
    uint32_t buf;    // DTCM buffer it goes to

    void issue() {
        const bool last = chunk == chunks - 1;
        const uint32_t len = kChunkBytes + (last ? 256 : 0);
        dma(src, addr(dtcm.scratch.weights[buf]), len);
        src += len;
        chunk = last ? 0 : chunk + 1;
        buf ^= 1;
    }
};

// One int32 slice of an accumulator, as the true sum: mac4_i4 accumulates 16 x
// the product (see there), and every sum is a multiple of 16.
static inline vint32m4_t read_sum(uint32_t slice) {
    return __riscv_vsra_vx_i32m4(vtmv(slice), kWeightShift, 16);
}

// Column block col_block, held in the accumulator tile_sel selects. Weights
// are symmetric int4 (no zero point), so no activation-sum correction.
static void epilogue(Mode mode, uint32_t col_block, uint32_t tile_sel,
                     const int32_t* bias, int8_t* out, uint32_t tokens) {
    if (mode == kArgmax) { // logits of 16 vocabulary entries, row 0
        const vint32m4_t logits = read_sum(tile_sel);
        const vint32m4_t best = __riscv_vle32_v_i32m4(dtcm.best_logit, 16);
        const vbool8_t greater = __riscv_vmsgt_vv_i32m4_b8(logits, best, 16);
        __riscv_vse32_v_i32m4(
            dtcm.best_logit,
            __riscv_vmerge_vvm_i32m4(best, logits, greater, 16), 16);
        const vint32m4_t index = __riscv_vreinterpret_v_u32m4_i32m4(
            __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(16), col_block * 16, 16));
        __riscv_vse32_v_i32m4(
            dtcm.best_index,
            __riscv_vmerge_vvm_i32m4(__riscv_vle32_v_i32m4(dtcm.best_index, 16),
                                     index, greater, 16),
            16);
        return;
    }
    if (mode == kValueRows) { // V rows: token row, 16 dims of head col_block
        const vint32m4_t bias_vec = __riscv_vle32_v_i32m4(bias, 16);
        for (uint32_t row = 0; row < tokens; ++row) {
            const vint32m4_t value =
                __riscv_vadd_vv_i32m4(read_sum(tile_sel | row), bias_vec, 16);
            __riscv_vse8_v_i8m1(
                out + row * kHidden + col_block * 16,
                to_i4(__riscv_vsra_vx_i32m4(value, kRequantShift, 16)), 16);
        }
        return;
    }
    if (tokens == 1) { // decode: row 0 holds all 16 features of the token
        // Features col_block*16 + j, j = 0..15, are rows kBlockTokens bytes
        // apart in out; token 0 is column 0. Lane j computes what the loop
        // below computes for lane 0 of feature j.
        int8_t* out_col = out + col_block * 16 * kBlockTokens;
        vint32m4_t value = __riscv_vsra_vx_i32m4(
            __riscv_vadd_vv_i32m4(read_sum(tile_sel),
                                  __riscv_vle32_v_i32m4(bias, 16), 16),
            kRequantShift, 16);
        if (mode == kResidual) {
            value = __riscv_vadd_vv_i32m4(
                value,
                __riscv_vsext_vf4_i32m4(
                    __riscv_vlse8_v_i8m1(out_col, kBlockTokens, 16), 16),
                16);
        }
        vint8m1_t result = to_i4(value);
        if (mode == kGelu) {
            result = __riscv_vluxei8_v_i8m1(
                dtcm.gelu_table, __riscv_vreinterpret_v_i8m1_u8m1(result), 16);
        }
        __riscv_vsse8_v_i8m1(out_col, kBlockTokens, result, 16);
        return;
    }
    for (uint32_t j = 0; j < 16; ++j) { // feature col_block*16+j over tokens
        int8_t* out_row = out + (col_block * 16 + j) * kBlockTokens;
        vint32m4_t value = __riscv_vsra_vx_i32m4(
            __riscv_vadd_vx_i32m4(read_sum(tile_sel | kColumnSlice | j), bias[j],
                                  16),
            kRequantShift, 16);
        if (mode == kResidual) {
            value = __riscv_vadd_vv_i32m4(value, load_i8(out_row), 16);
        }
        vint8m1_t result = to_i4(value);
        if (mode == kGelu) {
            result = __riscv_vluxei8_v_i8m1(
                dtcm.gelu_table, __riscv_vreinterpret_v_i8m1_u8m1(result), 16);
        }
        __riscv_vse8_v_i8m1(out_row, result, kBlockTokens);
    }
}

void linear(uint32_t weights, uint32_t in_dim, uint32_t out_dim,
            const int8_t* act, uint32_t tokens, Mode mode, int8_t* out) {
    const uint32_t chunks = in_dim / kChunkRows;
    const uint32_t groups = out_dim / 64;
    WeightStream stream = {weights, 0, chunks, 0};
    stream.issue();
    uint32_t buf = 0;
    for (uint32_t group = 0; group < groups; ++group) {
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
            dma_wait();
            if (group + 1 < groups || chunk + 1 < chunks) {
                stream.issue();
            }
            if (chunk == 0) {
                vtzero(true);
            }
            mac4_i4(act + chunk * kChunkRows * kBlockTokens,
                    dtcm.scratch.weights[buf], tokens);
            buf ^= 1;
        }
        // The group's last chunk is in buffer buf ^ 1, its biases after it.
        const auto* bias = reinterpret_cast<const int32_t*>(
            dtcm.scratch.weights[buf ^ 1] + kChunkBytes);
        for (uint32_t acc = 0; acc < 4; ++acc) {
            epilogue(mode, group * 4 + acc, acc_tile(acc), bias + acc * 16,
                     out, tokens);
        }
    }
}

} // namespace npu
