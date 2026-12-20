// LayerNorm over features, vectorized over the block's tokens. Integer only:
// out = centered * gamma / sqrt(var + 1) + beta, with 1/sqrt in Q15. gamma and
// beta come from flash as one packed int4 row pair; the output is int4.

#include "common.hpp"

namespace npu {

// floor(sqrt(value)), bit by bit.
static uint32_t isqrt(uint32_t value) {
    uint32_t root = 0;
    for (uint32_t bit = 1U << 30; bit != 0; bit >>= 2) {
        if (value >= root + bit) {
            value -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
    }
    return root;
}

// gamma | beta into dtcm.shared.norm_params: int8 directly, int4 by way of a
// packed buffer.
E2E_INLINE void load_params(uint32_t params) {
    dma(params,
        E2E_W_BITS == 8 ? addr(dtcm.shared.norm_params)
                        : addr(dtcm.scratch.weights[0]),
        kNormBytes);
}
E2E_INLINE void wait_params() {
    dma_wait();
#if E2E_W_BITS == 4
    unpack_i4(dtcm.scratch.weights[0], dtcm.shared.norm_params, kHidden);
#endif
}

// ---- LayerNorm, one token (decode): vectorized over features -------------
// Column 0 of the residual (rows kBlockTokens bytes apart) in blocks of 32
// features. The same integer arithmetic as the token-vectorized loop below,
// for lane 0: exact sums (|sum| <= 512 x 8 fits int16, sum of squares <=
// 512 x 64 fits int32), the same divisions, and per feature the same int32
// products, rounding, beta and clamp.
static void layernorm_one(uint32_t params) {
    load_params(params);
    constexpr size_t kBlock = 32;
#if E2E_A_BITS == 8 // the sum of 512 int8 values needs int32
    vint32m1_t sum32 = __riscv_vmv_s_x_i32m1(0, 1);
#else
    vint16m1_t sum16 = __riscv_vmv_s_x_i16m1(0, 1);
#endif
    vint32m1_t sum_sq32 = __riscv_vmv_s_x_i32m1(0, 1);
    for (uint32_t f0 = 0; f0 < kHidden; f0 += kBlock) {
        const vint8m2_t x = __riscv_vlse8_v_i8m2(
            dtcm.residual + f0 * kBlockTokens, kBlockTokens, kBlock);
#if E2E_A_BITS == 8
        sum32 = __riscv_vwredsum_vs_i16m4_i32m1(
            __riscv_vsext_vf2_i16m4(x, kBlock), sum32, kBlock);
#else
        sum16 = __riscv_vwredsum_vs_i8m2_i16m1(x, sum16, kBlock);
#endif
        sum_sq32 = __riscv_vwredsum_vs_i16m4_i32m1(
            __riscv_vwmul_vv_i16m4(x, x, kBlock), sum_sq32, kBlock);
    }
#if E2E_A_BITS == 8
    const int32_t sum = __riscv_vmv_x_s_i32m1_i32(sum32);
#else
    const int32_t sum = __riscv_vmv_x_s_i16m1_i16(sum16);
#endif
    const int32_t sum_sq = __riscv_vmv_x_s_i32m1_i32(sum_sq32);
    const int32_t mean = sum / static_cast<int32_t>(kHidden);
    const int32_t var = sum_sq / static_cast<int32_t>(kHidden) - mean * mean;
    const auto rstd = static_cast<int32_t>(
        isqrt((1U << 30) / static_cast<uint32_t>(var + 1)));
    wait_params();
    for (uint32_t f0 = 0; f0 < kHidden; f0 += kBlock) {
        const vint32m8_t centered = __riscv_vsub_vx_i32m8(
            __riscv_vsext_vf4_i32m8(
                __riscv_vlse8_v_i8m2(dtcm.residual + f0 * kBlockTokens,
                                     kBlockTokens, kBlock),
                kBlock),
            mean, kBlock);
        const vint32m8_t gamma = __riscv_vsext_vf4_i32m8(
            __riscv_vle8_v_i8m2(dtcm.shared.norm_params + f0, kBlock), kBlock);
        const vint32m8_t beta = __riscv_vsext_vf4_i32m8(
            __riscv_vle8_v_i8m2(dtcm.shared.norm_params + kHidden + f0, kBlock),
            kBlock);
        vint32m8_t out = __riscv_vmul_vx_i32m8(
            __riscv_vmul_vv_i32m8(centered, gamma, kBlock), rstd, kBlock);
        out = __riscv_vsra_vx_i32m8(__riscv_vadd_vx_i32m8(out, 1 << 14, kBlock),
                                    15, kBlock);
        out = __riscv_vadd_vv_i32m8(out, beta, kBlock);
        out = __riscv_vmin_vx_i32m8(
            __riscv_vmax_vx_i32m8(out, -kActMax - 1, kBlock), kActMax, kBlock);
        __riscv_vsse8_v_i8m2(
            dtcm.normed + f0 * kBlockTokens, kBlockTokens,
            __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(out, kBlock),
                                     kBlock),
            kBlock);
    }
}

// ---- LayerNorm over features, vectorized over tokens: x -> nrm -----------
void layernorm(uint32_t params, uint32_t tokens) {
    if (tokens == 1) {
        layernorm_one(params);
        return;
    }
    load_params(params);
    vint32m4_t sum = splat(0);
    vint32m4_t sum_sq = splat(0);
    for (uint32_t feature = 0; feature < kHidden; ++feature) {
        const vint32m4_t value =
            load_i8(dtcm.residual + feature * kBlockTokens);
        sum = __riscv_vadd_vv_i32m4(sum, value, 16);
        sum_sq = __riscv_vmacc_vv_i32m4(sum_sq, value, value, 16);
    }
    const vint32m4_t mean = __riscv_vdiv_vx_i32m4(sum, kHidden, 16);
    const vint32m4_t var = __riscv_vnmsac_vv_i32m4(
        __riscv_vdiv_vx_i32m4(sum_sq, kHidden, 16), mean, mean, 16);
    // 2^15 / sqrt(var + 1) per token: var + 1 is 1..65, so 4064..32768.
    __riscv_vse32_v_i32m4(dtcm.act_sum, __riscv_vadd_vx_i32m4(var, 1, 16), 16);
    for (uint32_t lane = 0; lane < 16; ++lane) {
        dtcm.act_sum[lane] = static_cast<int32_t>(
            isqrt((1U << 30) / static_cast<uint32_t>(dtcm.act_sum[lane])));
    }
    const vint32m4_t rstd = __riscv_vle32_v_i32m4(dtcm.act_sum, 16);
    wait_params();
    for (uint32_t feature = 0; feature < kHidden; ++feature) {
        const vint32m4_t centered = __riscv_vsub_vv_i32m4(
            load_i8(dtcm.residual + feature * kBlockTokens), mean, 16);
        // |centered * gamma| <= 15 * 8, times rstd <= 2^15: fits int32.
        vint32m4_t out = __riscv_vmul_vv_i32m4(
            __riscv_vmul_vx_i32m4(centered, dtcm.shared.norm_params[feature],
                                  16),
            rstd, 16);
        out = __riscv_vsra_vx_i32m4(__riscv_vadd_vx_i32m4(out, 1 << 14, 16), 15,
                                    16);
        out = __riscv_vadd_vx_i32m4(
            out, dtcm.shared.norm_params[kHidden + feature], 16);
        __riscv_vse8_v_i8m1(dtcm.normed + feature * kBlockTokens, to_act(out),
                            kBlockTokens);
    }
}

} // namespace npu
