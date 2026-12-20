// Linear layer on the Zvt matrix unit, weights streamed from flash by DMA.
// int4 weights are unpacked into the B operand registers inside the MAC loop;
// int8 weights load straight into them. With E2E_MATRIX_FIFO the DMA sends them
// to the matrix engine's weight stream instead (npu.hpp).

#include "common.hpp"

namespace npu {

// ---- Linear: out = act[K][16] x W[K x N] on the matrix engine ------------
// Walks the weight DMAs in flash order: a group's chunks, the last with the
// group's trailer (biases), then the next group. No divisions: they cost the
// scalar divider up to 32 cycles each, per chunk.
struct WeightStream {
    uint32_t src;    // flash address of the next chunk
    uint32_t chunk;  // its index in its group
    uint32_t chunks; // chunks per group
    uint32_t buf;    // DTCM buffer it goes to

#if E2E_MATRIX_FIFO
    // A chunk goes to the weight stream; a group's trailer goes to the DTCM,
    // ahead of its chunks: the channel runs transfers in order, so the
    // trailer is in once the group's last MAC has its weights.
    void issue() {
        if (chunk == 0) {
            dma(src + chunks * kChunkBytes, addr(dtcm.scratch.weights[buf]),
                kTrailerBytes);
            buf ^= 1;
        }
        dma(src, kStreamWindow, kChunkBytes);
        const bool last = chunk == chunks - 1;
        src += kChunkBytes + (last ? kTrailerBytes : 0);
        chunk = last ? 0 : chunk + 1;
    }
#else
    void issue() {
        const bool last = chunk == chunks - 1;
        const uint32_t len = kChunkBytes + (last ? kTrailerBytes : 0);
        dma(src, addr(dtcm.scratch.weights[buf]), len);
        src += len;
        chunk = last ? 0 : chunk + 1;
        buf ^= 1;
    }
#endif
};

// One int32 slice of an accumulator, as the true sum: mac4_i4 accumulates 16 x
// the product (see there), and every sum is a multiple of 16. The other MAC
// loops accumulate the product itself.
static inline vint32m4_t read_sum(uint32_t slice) {
#if E2E_W_BITS == 4 && !E2E_MATRIX_FIFO
    return __riscv_vsra_vx_i32m4(vtmv(slice), kWeightShift, 16);
#else
    return vtmv(slice);
#endif
}

// Requantization of the 16 features of accumulator acc (one per lane), or of
// feature j of it over 16 tokens. Static: one shift. Per channel: value x
// mult / 2^32, then the feature's own shift.
static inline vint32m4_t requant(vint32m4_t value,
                                 [[maybe_unused]] const Trailer* trailer,
                                 [[maybe_unused]] uint32_t acc) {
#if E2E_QUANT == 1
    value = __riscv_vmulh_vv_i32m4(
        value, __riscv_vle32_v_i32m4(trailer->mult + acc * 16, 16), 16);
    return __riscv_vsra_vv_i32m4(
        value,
        __riscv_vzext_vf4_u32m4(
            __riscv_vle8_v_u8m1(trailer->shift + acc * 16, 16), 16),
        16);
#else
    return __riscv_vsra_vx_i32m4(value, kRequantShift, 16);
#endif
}
static inline vint32m4_t requant_one(vint32m4_t value,
                                     [[maybe_unused]] const Trailer* trailer,
                                     [[maybe_unused]] uint32_t feature) {
#if E2E_QUANT == 1
    return __riscv_vsra_vx_i32m4(
        __riscv_vmulh_vx_i32m4(value, trailer->mult[feature], 16),
        trailer->shift[feature], 16);
#else
    return __riscv_vsra_vx_i32m4(value, kRequantShift, 16);
#endif
}

#if E2E_QUANT == 2
// ---- Dynamic quantization (decode) -----------------------------------------
// The MAC loop leaves one token's int32 outputs in a buffer and tracks their
// largest magnitude; dynamic_finish then scales them to the activation range.
// For kResidual the residual is added first, in int32, so the new residual
// stream gets a range of its own. K and V keep the static shift: with run-time
// scales every cached position would need its own. The scale factors between
// layers (weight and activation scales) are placeholders, as kRequantShift is.

// Where the int32 outputs go. A non-residual output uses its own rows
// (kBlockTokens >= 8 bytes per feature); a residual one the large buffer that
// is free while that layer runs.
static int32_t* dynamic_buffer(Mode mode, const int8_t* act, int8_t* out) {
    if (mode != kResidual) {
        return reinterpret_cast<int32_t*>(out);
    }
    return reinterpret_cast<int32_t*>(act == dtcm.shared.mlp ? dtcm.normed
                                                             : dtcm.shared.mlp);
}

static void dynamic_collect(Mode mode, uint32_t col_block, vint32m4_t value,
                            const int8_t* out, int32_t* sums) {
    if (mode == kResidual) {
        value = __riscv_vmacc_vx_i32m4(
            value, dtcm.residual_scale,
            __riscv_vsext_vf4_i32m4(
                __riscv_vlse8_v_i8m1(out + col_block * 16 * kBlockTokens,
                                     kBlockTokens, 16),
                16),
            16);
    }
    __riscv_vse32_v_i32m4(sums + col_block * 16, value, 16);
    const vint32m4_t magnitude =
        __riscv_vmax_vv_i32m4(value, __riscv_vneg_v_i32m4(value, 16), 16);
    dtcm.max_abs = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m4_i32m1(
        magnitude, __riscv_vmv_s_x_i32m1(dtcm.max_abs, 1), 16));
}

// out = round(value x kActMax / max_abs). Blocks run last to first: feature f
// is written at f x kBlockTokens, past the int32 values still to be read.
static void dynamic_finish(Mode mode, uint32_t out_dim, const int32_t* sums,
                           int8_t* out) {
    // Normalize the largest magnitude to [2^30, 2^31), then value x mult /
    // 2^32 is 2^8 x the result.
    const auto max_abs = static_cast<uint32_t>(dtcm.max_abs);
    const int up = __builtin_clz(max_abs) - 1;
    const auto mult = static_cast<int32_t>(
        (static_cast<uint32_t>(kActMax) << 24) / ((max_abs << up) >> 16));
    if (mode == kResidual) {
        dtcm.residual_scale =
            static_cast<int32_t>(max_abs / static_cast<uint32_t>(kActMax)) + 1;
    }
    for (uint32_t f0 = out_dim; f0 != 0;) {
        f0 -= 16;
        vint32m4_t value = __riscv_vmulh_vx_i32m4(
            __riscv_vsll_vx_i32m4(__riscv_vle32_v_i32m4(sums + f0, 16), up, 16),
            mult, 16);
        value = __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(value, 128, 16), 8,
                                      16);
        vint8m1_t result = to_act(value);
        if (mode == kGelu) {
            result = __riscv_vluxei8_v_i8m1(
                dtcm.gelu_table, __riscv_vreinterpret_v_i8m1_u8m1(result), 16);
        }
        __riscv_vsse8_v_i8m1(out + f0 * kBlockTokens, kBlockTokens, result, 16);
    }
}
#endif

// Column block col_block, held in the accumulator tile_sel selects. Weights
// are symmetric int4 (no zero point), so no activation-sum correction.
static void epilogue(Mode mode, uint32_t col_block, uint32_t tile_sel,
                     const int32_t* bias,
                     [[maybe_unused]] const Trailer* trailer, uint32_t acc,
                     int8_t* out, uint32_t tokens) {
    if (mode == kArgmax) { // logits of 16 vocabulary entries, row 0
        vint32m4_t logits = read_sum(tile_sel);
        if (kPerChannel) { // columns have their own scales: compare rescaled
            logits = requant(logits, trailer, acc);
        }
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
                to_kv(requant(value, trailer, acc)), 16);
        }
        return;
    }
    if (tokens == 1) { // decode: row 0 holds all 16 features of the token
        // Features col_block*16 + j, j = 0..15, are rows kBlockTokens bytes
        // apart in out; token 0 is column 0. Lane j computes what the loop
        // below computes for lane 0 of feature j.
        int8_t* out_col = out + col_block * 16 * kBlockTokens;
        vint32m4_t value =
            requant(__riscv_vadd_vv_i32m4(read_sum(tile_sel),
                                          __riscv_vle32_v_i32m4(bias, 16), 16),
                    trailer, acc);
        if (mode == kResidual) {
            value = __riscv_vadd_vv_i32m4(
                value,
                __riscv_vsext_vf4_i32m4(
                    __riscv_vlse8_v_i8m1(out_col, kBlockTokens, 16), 16),
                16);
        }
        vint8m1_t result = (kKeyMode == kKeyRows && mode == kKeyRows)
                                  ? to_kv(value)
                                  : to_act(value);
        if (mode == kGelu) {
            result = __riscv_vluxei8_v_i8m1(
                dtcm.gelu_table, __riscv_vreinterpret_v_i8m1_u8m1(result), 16);
        }
        __riscv_vsse8_v_i8m1(out_col, kBlockTokens, result, 16);
        return;
    }
    for (uint32_t j = 0; j < 16; ++j) { // feature col_block*16+j over tokens
        int8_t* out_row = out + (col_block * 16 + j) * kBlockTokens;
        vint32m4_t value = requant_one(
            __riscv_vadd_vx_i32m4(read_sum(tile_sel | kColumnSlice | j), bias[j],
                                  16),
            trailer, acc * 16 + j);
        if (mode == kResidual) {
            value = __riscv_vadd_vv_i32m4(value, load_i8(out_row), 16);
        }
        vint8m1_t result = (kKeyMode == kKeyRows && mode == kKeyRows)
                                  ? to_kv(value)
                                  : to_act(value);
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
#if E2E_MATRIX_FIFO
    // Two chunks in flight and no waits: each MAC waits for its own weights.
    const uint32_t total = groups * chunks;
    uint32_t issued = 1;
    if (total > 1) {
        stream.issue();
        issued = 2;
    }
#endif
#if !E2E_MATRIX_FIFO
    uint32_t buf = 0;
#endif
#if E2E_QUANT == 2
    const bool dynamic =
        mode == kFeatureMajor || mode == kGelu || mode == kResidual;
    int32_t* sums = dynamic ? dynamic_buffer(mode, act, out) : nullptr;
    dtcm.max_abs = 1;
#endif
    for (uint32_t group = 0; group < groups; ++group) {
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
#if E2E_MATRIX_FIFO
            if (issued < total) {
                stream.issue();
                ++issued;
            }
#else
            dma_wait();
            if (group + 1 < groups || chunk + 1 < chunks) {
                stream.issue();
            }
#endif
            if (chunk == 0) {
                vtzero(true);
            }
            const int8_t* a_rows = act + chunk * kChunkRows * kBlockTokens;
#if E2E_MATRIX_FIFO
            config_int8(tokens);
            mac4_fifo(a_rows);
#elif E2E_W_BITS == 8
            config_int8(tokens);
            mac4(a_rows, kBlockTokens, dtcm.scratch.weights[buf],
                 kChunkRows / 4);
#else
            mac4_i4(a_rows, dtcm.scratch.weights[buf], tokens);
#endif
#if !E2E_MATRIX_FIFO
            buf ^= 1;
#endif
        }
#if E2E_MATRIX_FIFO // trailers alternate between the two buffers by group
        const auto* trailer =
            reinterpret_cast<const Trailer*>(dtcm.scratch.weights[group & 1]);
#else
        // The group's last chunk is in buffer buf ^ 1, its trailer after it.
        const auto* trailer = reinterpret_cast<const Trailer*>(
            dtcm.scratch.weights[buf ^ 1] + kChunkBytes);
#endif
        for (uint32_t acc = 0; acc < 4; ++acc) {
#if E2E_QUANT == 2
            if (dynamic) {
                dynamic_collect(
                    mode, group * 4 + acc,
                    __riscv_vadd_vv_i32m4(
                        read_sum(acc_tile(acc)),
                        __riscv_vle32_v_i32m4(trailer->bias + acc * 16, 16),
                        16),
                    out, sums);
                continue;
            }
#endif
            epilogue(mode, group * 4 + acc, acc_tile(acc),
                     trailer->bias + acc * 16, trailer, acc, out, tokens);
        }
    }
#if E2E_QUANT == 2
    if (dynamic) {
        dynamic_finish(mode, out_dim, sums, out);
    }
#endif
}

} // namespace npu
