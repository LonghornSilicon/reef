#pragma once

// Hardware interface for the small int4 firmware: model shape, the XSPI flash
// map, the PSRAM KV cache, the DMA initiator and the Zvt matrix engine.
// Copied from coral/kernels/npu.hpp; the model, the memory map and the int4
// helpers differ.
//
// Data path (RTL team, 2026-11):
//   XSPI  16 bit/cycle, ~6 ns  off-chip flash: weights
//   QSPI   4 bit/cycle, ~40 ns PSRAM: KV cache
//   SPI    1 bit/cycle         host link: boots the ITCM, starts the core
// The DMA moves data between the external memories and the 32 KB DTCM
// (reef-perf memory/Dma.h). The flash and the PSRAM are separate links
// in reef-perf when psram_kv.yaml is loaded.

#include <riscv_vector.h>

#include <cstdint>

#define E2E_INLINE static inline __attribute__((always_inline))

namespace npu {

// ---- Model: config #92 of the architecture sweep, W4A4KV4 ----------------
// 7.48M parameters, the smallest storage in the sweep: 512 hidden, 1 layer,
// MLP 2048, 8k vocabulary, context 256. GPT-Neo attention alternates global
// (even layers) and local over a 32-token window (odd layers); with one layer
// it is global only. Config #16 builds with -DE2E_HIDDEN=256 -DE2E_LAYERS=6
// -DE2E_VOCAB=4096. Every tensor in flash is signed int4 packed
// two per byte (weights, embeddings, LayerNorm parameters, KV cache); biases
// stay int32. Zvt multiplies int8 only, so int4 is unpacked on the vector
// unit right before the matrix engine. Activations hold int4 values ([-8, 7])
// one per byte in the DTCM; they never leave the chip.
#ifndef E2E_HIDDEN
#define E2E_HIDDEN 512
#endif
#ifndef E2E_LAYERS
#define E2E_LAYERS 1
#endif
#ifndef E2E_MAX_CONTEXT
#define E2E_MAX_CONTEXT 256 // KV cache reserved per layer (positions)
#endif
#ifndef E2E_VOCAB
#define E2E_VOCAB 8192
#endif
#ifndef E2E_LOCAL_WINDOW
#define E2E_LOCAL_WINDOW 32
#endif

#ifndef E2E_HEADS
#define E2E_HEADS 16
#endif
#ifndef E2E_MLP
#define E2E_MLP (4 * E2E_HIDDEN)
#endif

// ---- Sweep variants (coral/arch_sweep, coral/model_sweep) -----------------
// Each flag changes one thing against the W4A4KV4 baseline; 0 or unset keeps
// the baseline.
//   E2E_W8         int8 weights (no int4 support): 2 KB chunks, no unpack
//   E2E_W4_NATIVE  native int4 lane: int4 bytes from flash, no vector unpack,
//                  the matrix engine takes the packed bytes directly (timing
//                  model only: it issues half the int8 vtmm of the unpacked
//                  path, as a lane doing two int4 k-steps per byte would)
//   E2E_KV8        int8 KV cache (no int4 KV support): 2x PSRAM bytes, no
//                  unpack or repack
//   E2E_NO_MATRIX  no matrix engine: every MAC on the vector unit
//   E2E_NO_DMA     no DMA: the core copies with vector loads and stores
//   E2E_RANK       low-rank layer linears, W = U V at this rank (0: off)
//   E2E_EXIT_LAYER early exit after this many layers (0: off), see main.cc
#ifndef E2E_W8
#define E2E_W8 0
#endif
#ifndef E2E_W4_NATIVE
#define E2E_W4_NATIVE 0
#endif
#ifndef E2E_KV8
#define E2E_KV8 0
#endif
#ifndef E2E_NO_MATRIX
#define E2E_NO_MATRIX 0
#endif
#ifndef E2E_NO_DMA
#define E2E_NO_DMA 0
#endif
#ifndef E2E_RANK
#define E2E_RANK 0
#endif
static_assert(!(E2E_W8 && E2E_W4_NATIVE), "pick one weight format");

constexpr uint32_t kHidden = E2E_HIDDEN;           // features per token
constexpr uint32_t kNumHeads = E2E_HEADS;          // head count: an assumption
constexpr uint32_t kHeadDim = kHidden / kNumHeads; // 32
constexpr uint32_t kKvBlock = 16 * kHeadDim; // unpacked bytes: 16 positions
constexpr uint32_t kKvPacked = kKvBlock / 2; // int4 bytes of one KV block
// Bytes of one KV block in the PSRAM: packed int4, or int8 with E2E_KV8.
constexpr uint32_t kKvBytes = E2E_KV8 ? kKvBlock : kKvPacked;
constexpr uint32_t kMlpDim = E2E_MLP; // MLP inner features
constexpr uint32_t kNumLayers = E2E_LAYERS;
constexpr uint32_t kVocab = E2E_VOCAB;
// Whole 64-column groups; the pad rows get a -inf bias.
constexpr uint32_t kVocabPadded = (kVocab + 63) / 64 * 64;
constexpr uint32_t kMaxContext = E2E_MAX_CONTEXT;
constexpr uint32_t kKvBlocks = kMaxContext / 16;    // KV blocks of 16 positions
constexpr uint32_t kLocalWindow = E2E_LOCAL_WINDOW; // odd layers
constexpr uint32_t kMaxPositions = kMaxContext;     // position embeddings
static_assert(kHeadDim % 16 == 0 && kHidden % 64 == 0, "tile shapes");
// Prefill block: tokens per tile (tile rows). Activations are
// [feature][kBlockTokens].
#ifndef E2E_BLOCK_TOKENS
#define E2E_BLOCK_TOKENS 8
#endif
constexpr uint32_t kBlockTokens = E2E_BLOCK_TOKENS;

// ---- XSPI flash map (all addresses 64-byte aligned) -----------------------
// int4 packing is row-pair nibble packing: a packed group of n bytes holds two
// rows of n values, byte j = row A[j] (low nibble) | row B[j] (high nibble).
// A linear layer [K x N] is N/64 column groups. Each group is K/32 chunks of
// 1 KB, then 64 int32 biases. A chunk is 16 packed rows of 64 B: packed row p
// holds weight rows p (low) and p + 16 (high) of the chunk's 32, so every DMA
// is one contiguous run and the MAC loop unpacks straight into the B
// operand registers.
// Embedding rows and the LayerNorm parameters pack features j and j + H/2
// (gamma | beta for LayerNorm). KV blocks pack K^T dims d and d + D/2, and V
// positions p and p + 8.
constexpr uint32_t align64(uint32_t bytes) { return (bytes + 63) & ~63U; }
constexpr uint32_t kChunkRows = 32; // weight rows per DMA chunk
// Bytes per weight row of a 64-column group: 32 packed int4, 64 with E2E_W8.
constexpr uint32_t kGroupRowBytes = E2E_W8 ? 64 : 32;
constexpr uint32_t kChunkBytes = kChunkRows * kGroupRowBytes; // 1 KB packed
constexpr uint32_t linear_bytes(uint32_t in_dim, uint32_t out_dim) {
    return out_dim / 64 * (in_dim * kGroupRowBytes + 256);
}
// A layer linear in flash: one [K x N] matrix, or with E2E_RANK the pair
// V [K x r] then U [r x N].
constexpr uint32_t kRank = E2E_RANK;
static_assert(kRank % 64 == 0, "rank: whole 64-column groups");
constexpr uint32_t layer_linear_bytes(uint32_t in_dim, uint32_t out_dim) {
    return kRank ? linear_bytes(in_dim, kRank) + linear_bytes(kRank, out_dim)
                 : linear_bytes(in_dim, out_dim);
}
constexpr uint32_t kRowBytes = kHidden / 2; // one packed embedding row
constexpr uint32_t kFlashBase = 0x20000000;
constexpr uint32_t kTokenEmbed = kFlashBase; // [V][H/2] packed rows
constexpr uint32_t kPosEmbed = align64(kTokenEmbed + kVocab * kRowBytes);
constexpr uint32_t kNormOffset = 0; // ln1, ln2: [H] gamma|beta each
constexpr uint32_t kQueryOffset = 2 * kHidden;
constexpr uint32_t kKeyOffset =
    kQueryOffset + layer_linear_bytes(kHidden, kHidden);
constexpr uint32_t kValueOffset =
    kKeyOffset + layer_linear_bytes(kHidden, kHidden);
constexpr uint32_t kOutOffset =
    kValueOffset + layer_linear_bytes(kHidden, kHidden);
constexpr uint32_t kFc1Offset =
    kOutOffset + layer_linear_bytes(kHidden, kHidden);
constexpr uint32_t kFc2Offset =
    kFc1Offset + layer_linear_bytes(kHidden, kMlpDim);
constexpr uint32_t kLayerBytes =
    align64(kFc2Offset + layer_linear_bytes(kMlpDim, kHidden));
constexpr uint32_t kLayersBase = align64(kPosEmbed + kMaxPositions * kRowBytes);
constexpr uint32_t kFinalNorm = kLayersBase + kNumLayers * kLayerBytes;
constexpr uint32_t kLmHead = align64(kFinalNorm + kHidden); // [H x VP]
constexpr uint32_t kFlashEnd = kLmHead + linear_bytes(kHidden, kVocabPadded);
static_assert(kFlashEnd <= 0x24000000, "weights past the 64 MB flash");

// ---- PSRAM: the KV cache -------------------------------------------------
// The SoC plan puts the KV cache in a PSRAM on its own link at 0x24000000,
// 8 MB (reef-perf configs/memory/psram_kv.yaml).
// KV cache [layer][head][block][packed block].
constexpr uint32_t kPsramBase = 0x24000000;
constexpr uint32_t kCacheBytes = kNumLayers * kNumHeads * kKvBlocks * kKvBytes;
constexpr uint32_t kKeyCache = kPsramBase;
constexpr uint32_t kValueCache = kKeyCache + kCacheBytes;
static_assert(kValueCache + kCacheBytes <= kPsramBase + (8U << 20),
              "KV cache past the 8 MB PSRAM");

// ---- DMA (reef-perf memory/Dma.h; register block is an assumption) -------
E2E_INLINE uint32_t addr(const void* ptr) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
}
#if E2E_NO_DMA
// No DMA engine: the core copies with vector loads and stores, so each copy
// finishes before the next instruction and dma_wait has nothing to wait for.
E2E_INLINE void dma(uint32_t src, uint32_t dst, uint32_t len) {
    auto* from = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src));
    auto* to = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dst));
    for (uint32_t i = 0; i < len;) {
        const size_t vl = __riscv_vsetvl_e8m4(len - i);
        __riscv_vse8_v_u8m4(to + i, __riscv_vle8_v_u8m4(from + i, vl), vl);
        i += vl;
    }
}
E2E_INLINE void dma_wait() {}
#else
E2E_INLINE void dma(uint32_t src, uint32_t dst, uint32_t len) {
    auto* regs = reinterpret_cast<volatile uint32_t*>(0x40000000);
    regs[0] = src;
    regs[1] = dst;
    regs[2] = len;
    regs[3] = 1; // GO
}
// Returns when every started transfer is done.
E2E_INLINE void dma_wait() {
    (void)reinterpret_cast<volatile uint32_t*>(0x40000000)[4];
}
#endif

// ---- Zvt (CoralNPU matrix extension v0.4) ----------------------------------
// Encodings: reef-perf/microbenchmarks/matrix/zvt.inc. The accumulator is
// int32 tile group mt0-mt3: C[tile_rows x 16] += A^T B with A rows in v8..v14
// (tile_rows lanes) and B rows in v16..v22 (16 lanes), 4 k-steps per
// instruction.
#if !E2E_NO_MATRIX
E2E_INLINE void msetmtype(uint32_t mtype_value, uint32_t vtype_value) {
    asm volatile(".insn r 0x57, 7, 0x42, x0, %0, %1" ::"r"(mtype_value),
                 "r"(vtype_value)
                 : "vl", "vtype");
}
E2E_INLINE void msettn(uint32_t count) {
    uint32_t unused;
    asm volatile(".insn r 0x57, 7, 0x44, %0, %1, x0"
                 : "=r"(unused)
                 : "r"(count)
                 : "vl", "vtype");
}
// int32 tile slices (vtzero, vtmv): vl = 16.
E2E_INLINE void config_int32() {
    msetmtype((16U << 10) | (1U << 5) | 1U, 2U << 3);
    msettn(16);
}
// int8 MAC, tm rows (tokens), tn = 16, tk = 4. Operand loads use vl = 16.
E2E_INLINE void config_int8(uint32_t tile_rows) {
    msetmtype((tile_rows << 10) | (4U << 5) | 3U, 0);
    msettn(16);
}
// Zero mt0 or, with all, the four int32 accumulators mt0, mt4, mt8, mt12.
E2E_INLINE void vtzero(bool all = false) {
    config_int32();
    asm volatile(".insn r 0x57, 6, 0x21, x0, x0, x30" ::: "memory");
    if (all) {
        asm volatile(".insn r 0x57, 6, 0x21, x8, x0, x30\n\t"
                     ".insn r 0x57, 6, 0x21, x16, x0, x30\n\t"
                     ".insn r 0x57, 6, 0x21, x24, x0, x30" ::
                         : "memory");
    }
}
// Tile slice selector: column j (bit 24) or row j of accumulator g (mt4g).
constexpr uint32_t kColumnSlice = 1U << 24;
constexpr uint32_t acc_tile(uint32_t acc) { return (4 * acc) << 27; }
// vtmv.v.t: one int32 slice of mt0. Any vset* clears mtype (RvvFrontEnd.sv
// :205), and the compiler emits one before every intrinsic, so each read
// configures the int32 tile mode itself (msetmtype + msettn, then the
// move).
E2E_INLINE vint32m4_t vtmv(uint32_t slice) {
    vint32m4_t out;
    asm volatile(".insn r 0x57, 7, 0x42, x0, %2, %3\n\t"
                 ".insn r 0x57, 7, 0x44, x0, %4, x0\n\t"
                 ".insn r 0x57, 6, 0x21, x4, %1, x31\n\t"
                 "vmv4r.v %0, v4"
                 : "=vr"(out)
                 : "r"(slice), "r"((16U << 10) | (1U << 5) | 1U), "r"(2U << 3),
                   "r"(16U)
                 : "v4", "v5", "v6", "v7", "vl", "vtype", "memory");
    return out;
}
// steps x (4 A rows from a, stride sa, then for each accumulator g: 4 B
// rows at b + 16 g with stride 64, one vtmm into mt4g). A is int8 (vtmms).
E2E_INLINE void mac4(const void* a_rows, uint32_t a_stride, const void* b_rows,
                     uint32_t steps) {
    const void* b_ptr;
#define E2E_LOAD_B(g, rd)                                                      \
    "addi %3, %1, " #g "*16\n\tvle8.v v16, (%3)\n\taddi %3, %3, 64\n\t"        \
    "vle8.v v18, (%3)\n\taddi %3, %3, 64\n\tvle8.v v20, (%3)\n\t"              \
    "addi %3, %3, 64\n\tvle8.v v22, (%3)\n\t"                                  \
    ".insn r 0x77, 0, 0x79, " #rd ", x16, x8\n\t"
    asm volatile("1:\n\t"
                 "vle8.v v8, (%0)\n\tadd %0, %0, %4\n\t"
                 "vle8.v v10, (%0)\n\tadd %0, %0, %4\n\t"
                 "vle8.v v12, (%0)\n\tadd %0, %0, %4\n\t"
                 "vle8.v v14, (%0)\n\tadd %0, %0, %4\n\t" E2E_LOAD_B(0, x1)
                     E2E_LOAD_B(1, x9) E2E_LOAD_B(2, x17)
                         E2E_LOAD_B(3, x25) "addi %1, %1, 256\n\t"
                                            "addi %2, %2, -1\n\t"
                                            "bnez %2, 1b"
                 : "+r"(a_rows), "+r"(b_rows), "+r"(steps), "=&r"(b_ptr)
                 : "r"(a_stride)
                 : "v8", "v10", "v12", "v14", "v16", "v18", "v20", "v22",
                   "memory");
#undef E2E_LOAD_B
}
// steps x (4 A rows from a, 4 B rows from b, one vtmm into mt0), rows sa
// and sb bytes apart. kSigned: A is int8 (vtmms), else uint8 (vtmmu).
template <bool kSigned>
E2E_INLINE void mac(const void* a_rows, uint32_t a_stride, const void* b_rows,
                    uint32_t b_stride, uint32_t steps) {
    asm volatile("1:\n\t"
                 "vle8.v v8, (%0)\n\tadd %0, %0, %4\n\t"
                 "vle8.v v10, (%0)\n\tadd %0, %0, %4\n\t"
                 "vle8.v v12, (%0)\n\tadd %0, %0, %4\n\t"
                 "vle8.v v14, (%0)\n\tadd %0, %0, %4\n\t"
                 "vle8.v v16, (%1)\n\tadd %1, %1, %5\n\t"
                 "vle8.v v18, (%1)\n\tadd %1, %1, %5\n\t"
                 "vle8.v v20, (%1)\n\tadd %1, %1, %5\n\t"
                 "vle8.v v22, (%1)\n\tadd %1, %1, %5\n\t"
                 ".insn r 0x77, 0, 0x79, x%3, x16, x8\n\t"
                 "addi %2, %2, -1\n\t"
                 "bnez %2, 1b"
                 : "+r"(a_rows), "+r"(b_rows), "+r"(steps)
                 : "i"(kSigned ? 1 : 0), "r"(a_stride), "r"(b_stride)
                 : "v8", "v10", "v12", "v14", "v16", "v18", "v20", "v22",
                   "memory");
}

// int4 weights: 8 steps (32 weight rows) of one packed 1 KB chunk, tile_rows
// tokens. Packed row p (64 B) holds weight rows p (low nibbles) and p + 16
// (high). For each set of 4 packed rows: 4 m4 loads, A rows r..r+3 and 4
// vtmm on the sign-extended low nibbles, then A rows r+16..r+19 and 4 vtmm on
// the high nibbles. The unpack goes register to register into the B operands.
// A rows are kBlockTokens bytes apart.
E2E_INLINE void mac4_i4(const int8_t* a_rows, const uint8_t* packed,
                        uint32_t tile_rows) {
    const int8_t* a_high = a_rows + 16 * kBlockTokens;
    uint32_t sets = 4;
    asm volatile(
        "1:\n\t"
        "vsetvli x0, %4, e8, m4, ta, ma\n\t"
        "vle8.v v24, (%1)\n\taddi %1, %1, 64\n\t"
        "vle8.v v28, (%1)\n\taddi %1, %1, 64\n\t"
        "vle8.v v0, (%1)\n\taddi %1, %1, 64\n\t"
        "vle8.v v4, (%1)\n\taddi %1, %1, 64\n\t"
        "vsetivli x0, 16, e8, m1, ta, ma\n\t"
        ".insn r 0x57, 7, 0x42, x0, %5, x0\n\t" // msetmtype int8, tm rows
        ".insn r 0x57, 7, 0x44, x0, %6, x0\n\t" // msettn 16
        "vle8.v v8, (%0)\n\tadd %0, %0, %7\n\t"
        "vle8.v v10, (%0)\n\tadd %0, %0, %7\n\t"
        "vle8.v v12, (%0)\n\tadd %0, %0, %7\n\t"
        "vle8.v v14, (%0)\n\tadd %0, %0, %7\n\t"
#define E2E_LOW(s0, s1, s2, s3, rd)                                            \
    "vsll.vi v16, " s0 ", 4\n\tvsra.vi v16, v16, 4\n\t"                        \
    "vsll.vi v18, " s1 ", 4\n\tvsra.vi v18, v18, 4\n\t"                        \
    "vsll.vi v20, " s2 ", 4\n\tvsra.vi v20, v20, 4\n\t"                        \
    "vsll.vi v22, " s3 ", 4\n\tvsra.vi v22, v22, 4\n\t"                        \
    ".insn r 0x77, 0, 0x79, " #rd ", x16, x8\n\t"
#define E2E_HIGH(s0, s1, s2, s3, rd)                                           \
    "vsra.vi v16, " s0 ", 4\n\tvsra.vi v18, " s1 ", 4\n\t"                     \
    "vsra.vi v20, " s2 ", 4\n\tvsra.vi v22, " s3 ", 4\n\t"                     \
    ".insn r 0x77, 0, 0x79, " #rd ", x16, x8\n\t"
        E2E_LOW("v24", "v28", "v0", "v4", x1) E2E_LOW(
            "v25", "v29", "v1", "v5", x9) E2E_LOW("v26", "v30", "v2", "v6", x17)
            E2E_LOW("v27", "v31", "v3", "v7",
                    x25) "vle8.v v8, (%3)\n\tadd %3, %3, %7\n\t"
                         "vle8.v v10, (%3)\n\tadd %3, %3, %7\n\t"
                         "vle8.v v12, (%3)\n\tadd %3, %3, %7\n\t"
                         "vle8.v v14, (%3)\n\tadd %3, %3, %7\n\t" E2E_HIGH(
                             "v24", "v28", "v0", "v4", x1)
                             E2E_HIGH("v25", "v29", "v1", "v5", x9)
                                 E2E_HIGH("v26", "v30", "v2", "v6", x17)
                                     E2E_HIGH("v27", "v31", "v3", "v7",
                                              x25) "addi %2, %2, -1\n\t"
                                                   "bnez %2, 1b"
#undef E2E_LOW
#undef E2E_HIGH
        : "+r"(a_rows), "+r"(packed), "+r"(sets), "+r"(a_high)
        : "r"(64), "r"((tile_rows << 10) | (4U << 5) | 3U), "r"(16),
          "r"(kBlockTokens)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v10", "v12",
          "v14", "v16", "v18", "v20", "v22", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31", "vl", "vtype", "memory");
}

#else  // E2E_NO_MATRIX
// No matrix engine. The same entry points run on the vector unit: the four
// int32 accumulators live in the DTCM as [acc][row][16 columns], vtmv reads a
// row or a column back, and the MACs are widening vector multiply-adds.
// vtzero only marks an accumulator empty; the next MAC writes it without
// reading it.
inline int32_t vacc[4][16][16];
inline bool vacc_empty[4];
inline uint32_t vtile_rows = 1;

constexpr uint32_t kColumnSlice = 1U << 24;
constexpr uint32_t acc_tile(uint32_t acc) { return (4 * acc) << 27; }
E2E_INLINE void config_int32() {}
E2E_INLINE void config_int8(uint32_t tile_rows) { vtile_rows = tile_rows; }
E2E_INLINE void vtzero(bool all = false) {
    vacc_empty[0] = true;
    if (all) {
        vacc_empty[1] = vacc_empty[2] = vacc_empty[3] = true;
    }
}
E2E_INLINE vint32m4_t vtmv(uint32_t slice) {
    const uint32_t acc = (slice >> 29) & 3;
    const uint32_t j = slice & 15;
    if (vacc_empty[acc]) {
        return __riscv_vmv_v_x_i32m4(0, 16);
    }
    if (slice & kColumnSlice) {
        return __riscv_vlse32_v_i32m4(&vacc[acc][0][j], 64, 16);
    }
    return __riscv_vle32_v_i32m4(vacc[acc][j], 16);
}
// Row r of accumulator g, zero if the accumulator is marked empty.
E2E_INLINE vint32m4_t acc_row(uint32_t g, uint32_t r) {
    return vacc_empty[g] ? __riscv_vmv_v_x_i32m4(0, 16)
                         : __riscv_vle32_v_i32m4(vacc[g][r], 16);
}
// acc += a * b for one k: b is 16 int8 lanes, a one A element.
template <bool kSigned>
E2E_INLINE vint32m4_t mac_step(vint32m4_t acc, vint8m1_t b, const void* a) {
    const vint16m2_t prod =
        kSigned
            ? __riscv_vwmul_vx_i16m2(b, *static_cast<const int8_t*>(a), 16)
            : __riscv_vwmulsu_vx_i16m2(b, *static_cast<const uint8_t*>(a), 16);
    return __riscv_vwadd_wv_i32m4(acc, prod, 16);
}
// As mac4 below: steps x 4 k, B rows 64 bytes apart, accumulators 0-3. One
// B row is the 64 columns of all four accumulators, so each k is one 64-lane
// load, one widening multiply and two widening adds into int32 halves.
E2E_INLINE void mac4(const void* a_rows, uint32_t a_stride, const void* b_rows,
                     uint32_t steps) {
    const auto* a = static_cast<const int8_t*>(a_rows);
    const auto* b = static_cast<const int8_t*>(b_rows);
    int32_t sums[64];
    for (uint32_t r = 0; r < vtile_rows; ++r) {
        vint32m8_t low = __riscv_vmv_v_x_i32m8(0, 32);  // columns 0-31
        vint32m8_t high = __riscv_vmv_v_x_i32m8(0, 32); // columns 32-63
        for (uint32_t k = 0; k < steps * 4; ++k) {
            const vint16m8_t prod = __riscv_vwmul_vx_i16m8(
                __riscv_vle8_v_i8m4(b + k * 64, 64), a[k * a_stride + r], 64);
            low = __riscv_vwadd_wv_i32m8(
                low, __riscv_vget_v_i16m8_i16m4(prod, 0), 32);
            high = __riscv_vwadd_wv_i32m8(
                high, __riscv_vget_v_i16m8_i16m4(prod, 1), 32);
        }
        __riscv_vse32_v_i32m8(sums, low, 32);
        __riscv_vse32_v_i32m8(sums + 32, high, 32);
        for (uint32_t g = 0; g < 4; ++g) {
            __riscv_vse32_v_i32m4(
                vacc[g][r],
                __riscv_vadd_vv_i32m4(acc_row(g, r),
                                      __riscv_vle32_v_i32m4(sums + g * 16, 16),
                                      16),
                16);
        }
    }
    vacc_empty[0] = vacc_empty[1] = vacc_empty[2] = vacc_empty[3] = false;
}
// As mac below: steps x 4 k into accumulator 0.
template <bool kSigned>
E2E_INLINE void mac(const void* a_rows, uint32_t a_stride, const void* b_rows,
                    uint32_t b_stride, uint32_t steps) {
    const auto* a = static_cast<const uint8_t*>(a_rows);
    const auto* b = static_cast<const int8_t*>(b_rows);
    for (uint32_t r = 0; r < vtile_rows; ++r) {
        vint32m4_t acc = acc_row(0, r);
        for (uint32_t k = 0; k < steps * 4; ++k) {
            acc = mac_step<kSigned>(acc,
                                    __riscv_vle8_v_i8m1(b + k * b_stride, 16),
                                    a + k * a_stride + r);
        }
        __riscv_vse32_v_i32m4(vacc[0][r], acc, 16);
    }
    vacc_empty[0] = false;
}
// As mac4_i4 below: one packed 1 KB chunk (32 weight rows x 64 columns).
// Each packed row is unpacked once into 64 int8 lanes; products sum in int16
// (32 x 8 x 8 fits) and are added into the int32 accumulators per chunk.
E2E_INLINE void mac4_i4(const int8_t* a_rows, const uint8_t* packed,
                        uint32_t tile_rows) {
    int16_t sums[64];
    for (uint32_t r = 0; r < tile_rows; ++r) {
        vint16m8_t sum = __riscv_vmv_v_x_i16m8(0, 64);
        for (uint32_t p = 0; p < 16; ++p) {
            const vint8m4_t bytes = __riscv_vreinterpret_v_u8m4_i8m4(
                __riscv_vle8_v_u8m4(packed + p * 64, 64));
            const vint8m4_t low =
                __riscv_vsra_vx_i8m4(__riscv_vsll_vx_i8m4(bytes, 4, 64), 4, 64);
            const vint8m4_t high = __riscv_vsra_vx_i8m4(bytes, 4, 64);
            sum = __riscv_vwmacc_vx_i16m8(sum, a_rows[p * kBlockTokens + r],
                                          low, 64);
            sum = __riscv_vwmacc_vx_i16m8(
                sum, a_rows[(16 + p) * kBlockTokens + r], high, 64);
        }
        __riscv_vse16_v_i16m8(sums, sum, 64);
        for (uint32_t g = 0; g < 4; ++g) {
            __riscv_vse32_v_i32m4(
                vacc[g][r],
                __riscv_vwadd_wv_i32m4(acc_row(g, r),
                                       __riscv_vle16_v_i16m2(sums + g * 16, 16),
                                       16),
                16);
        }
    }
    vacc_empty[0] = vacc_empty[1] = vacc_empty[2] = vacc_empty[3] = false;
}
#endif // E2E_NO_MATRIX

// Unpacks n packed bytes (n % 16 == 0) into 2n int8: out[0, n) from the low
// nibbles, out[n, 2n) from the high nibbles.
E2E_INLINE void unpack_i4(const uint8_t* packed, int8_t* out, uint32_t n) {
    for (uint32_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e8m4(n - i);
        const vint8m4_t bytes = __riscv_vreinterpret_v_u8m4_i8m4(
            __riscv_vle8_v_u8m4(packed + i, vl));
        __riscv_vse8_v_i8m4(
            out + i,
            __riscv_vsra_vx_i8m4(__riscv_vsll_vx_i8m4(bytes, 4, vl), 4, vl),
            vl);
        __riscv_vse8_v_i8m4(out + n + i, __riscv_vsra_vx_i8m4(bytes, 4, vl),
                            vl);
        i += vl;
    }
}
// The inverse: in[0, n) into the low nibbles, in[n, 2n) into the high.
E2E_INLINE void pack_i4(const int8_t* in, uint8_t* packed, uint32_t n) {
    for (uint32_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e8m4(n - i);
        const vint8m4_t low = __riscv_vand_vx_i8m4(
            __riscv_vle8_v_i8m4(in + i, vl), 0xF, vl);
        const vint8m4_t high =
            __riscv_vsll_vx_i8m4(__riscv_vle8_v_i8m4(in + n + i, vl), 4, vl);
        __riscv_vse8_v_u8m4(packed + i,
                            __riscv_vreinterpret_v_i8m4_u8m4(
                                __riscv_vor_vv_i8m4(low, high, vl)),
                            vl);
        i += vl;
    }
}

E2E_INLINE uint32_t mcycle() {
    uint32_t cycles;
    asm volatile("csrr %0, mcycle" : "=r"(cycles)::"memory");
    return cycles;
}

} // namespace npu
