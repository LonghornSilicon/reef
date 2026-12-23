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

// ---- Variants (coral/dse/run.py picks them) --------------------------------
// The defaults are the W4A4KV4 firmware above.
//   E2E_W_BITS   4 or 8: weights, embeddings and LayerNorm parameters in flash
//   E2E_A_BITS   4 or 8: activation range (always one value per byte)
//   E2E_KV_BITS  4 or 8: KV cache in the PSRAM
//   E2E_QUANT    0 static: one shift for every output
//                1 per channel: a multiplier and a shift per output feature,
//                  stored after each weight group's biases
//                2 dynamic: each linear output's range is found at run time
//                  (decode only; K and V stay static, see linear.cc)
//   E2E_MATRIX_FIFO  1: weights go from flash straight into a FIFO in the
//                  matrix engine, not through the DTCM and vector registers
//                  (assumed hardware: the link study's weight stream, reef-perf
//                  memory/OperandStream.h)
#ifndef E2E_W_BITS
#define E2E_W_BITS 4
#endif
#ifndef E2E_A_BITS
#define E2E_A_BITS 4
#endif
#ifndef E2E_KV_BITS
#define E2E_KV_BITS 4
#endif
#ifndef E2E_QUANT
#define E2E_QUANT 0
#endif
#ifndef E2E_MATRIX_FIFO
#define E2E_MATRIX_FIFO 0
#endif
static_assert(E2E_W_BITS == 4 || E2E_W_BITS == 8, "weights: int4 or int8");
static_assert(E2E_A_BITS == 4 || E2E_A_BITS == 8, "activations: int4 or int8");
static_assert(E2E_KV_BITS == 4 || E2E_KV_BITS == 8, "KV cache: int4 or int8");
constexpr bool kPerChannel = E2E_QUANT == 1;
constexpr bool kDynamic = E2E_QUANT == 2;

constexpr uint32_t kHidden = E2E_HIDDEN;           // features per token
constexpr uint32_t kNumHeads = 16;                 // head count: an assumption
constexpr uint32_t kHeadDim = kHidden / kNumHeads; // 32
constexpr uint32_t kKvBlock = 16 * kHeadDim; // unpacked bytes: 16 positions
constexpr uint32_t kKvPacked = kKvBlock / 2; // int4 bytes of one KV block
constexpr uint32_t kKvBytes = kKvBlock * E2E_KV_BITS / 8; // as stored
constexpr uint32_t kMlpDim = 4 * kHidden;    // MLP inner features
constexpr uint32_t kNumLayers = E2E_LAYERS;
constexpr uint32_t kVocab = E2E_VOCAB;
// Whole 64-column groups; the pad rows get a -inf bias.
constexpr uint32_t kVocabPadded = (kVocab + 63) / 64 * 64;
constexpr uint32_t kMaxContext = E2E_MAX_CONTEXT;
constexpr uint32_t kKvBlocks = kMaxContext / 16; // KV blocks of 16 positions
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
constexpr uint32_t kGroupRowBytes = 64 * E2E_W_BITS / 8; // row of a group
constexpr uint32_t kChunkBytes = kChunkRows * kGroupRowBytes; // 1 KB in int4
// After a group's last chunk: its biases, and per channel the requantization
// multipliers and shifts.
struct Trailer {
    int32_t bias[64];
#if E2E_QUANT == 1
    int32_t mult[64]; // Q31
    uint8_t shift[64];
#endif
};
constexpr uint32_t kTrailerBytes = sizeof(Trailer);
constexpr uint32_t linear_bytes(uint32_t in_dim, uint32_t out_dim) {
    return out_dim / 64 * (in_dim * kGroupRowBytes + kTrailerBytes);
}
constexpr uint32_t kRowBytes = kHidden * E2E_W_BITS / 8; // one embedding row
constexpr uint32_t kNormBytes = 2 * kRowBytes; // one LayerNorm, gamma|beta
constexpr uint32_t kFlashBase = 0x20000000;
constexpr uint32_t kTokenEmbed = kFlashBase; // [V][H/2] packed rows
constexpr uint32_t kPosEmbed = align64(kTokenEmbed + kVocab * kRowBytes);
constexpr uint32_t kNormOffset = 0; // ln1, ln2: [H] gamma|beta each
constexpr uint32_t kQueryOffset = 2 * kNormBytes;
constexpr uint32_t kKeyOffset = kQueryOffset + linear_bytes(kHidden, kHidden);
constexpr uint32_t kValueOffset = kKeyOffset + linear_bytes(kHidden, kHidden);
constexpr uint32_t kOutOffset = kValueOffset + linear_bytes(kHidden, kHidden);
constexpr uint32_t kFc1Offset = kOutOffset + linear_bytes(kHidden, kHidden);
constexpr uint32_t kFc2Offset = kFc1Offset + linear_bytes(kHidden, kMlpDim);
constexpr uint32_t kLayerBytes =
    align64(kFc2Offset + linear_bytes(kMlpDim, kHidden));
constexpr uint32_t kLayersBase =
    align64(kPosEmbed + kMaxPositions * kRowBytes);
constexpr uint32_t kFinalNorm = kLayersBase + kNumLayers * kLayerBytes;
constexpr uint32_t kLmHead = align64(kFinalNorm + kNormBytes); // [H x VP]
constexpr uint32_t kFlashEnd = kLmHead + linear_bytes(kHidden, kVocabPadded);
static_assert(kFlashEnd <= 0x24000000, "weights past the 64 MB flash");

// ---- PSRAM: the KV cache -------------------------------------------------
// The SoC plan puts the KV cache in a PSRAM on its own link at 0x24000000,
// 8 MB (reef-perf configs/memory/psram_kv.yaml).
// KV cache [layer][head][block][packed block].
constexpr uint32_t kPsramBase = 0x24000000;
constexpr uint32_t kCacheBytes =
    kNumLayers * kNumHeads * kKvBlocks * kKvBytes;
constexpr uint32_t kKeyCache = kPsramBase;
constexpr uint32_t kValueCache = kKeyCache + kCacheBytes;
static_assert(kValueCache + kCacheBytes <= kPsramBase + (8U << 20),
              "KV cache past the 8 MB PSRAM");

// ---- DMA (reef-perf memory/Dma.h; register block is an assumption) -------
E2E_INLINE uint32_t addr(const void* ptr) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr));
}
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
// The weight stream: a DMA to this window goes into the matrix engine's FIFO,
// one 64-value unit (one MAC's B operand) per 64 int8 or 32 int4 bytes.
constexpr uint32_t kStreamWindow = E2E_W_BITS == 8 ? 0x50000000 : 0x52000000;

// ---- Zvt (CoralNPU matrix extension v0.4) ----------------------------------
// Encodings: reef-perf/microbenchmarks/matrix/zvt.inc. The accumulator is
// int32 tile group mt0-mt3: C[tile_rows x 16] += A^T B with A rows in v8..v14
// (tile_rows lanes) and B rows in v16..v22 (16 lanes), 4 k-steps per
// instruction.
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

// int4 weights: one packed 1 KB chunk (32 weight rows) into the four int32
// accumulators mt0, mt4, mt8, mt12 (64 columns), tile_rows tokens. Packed row
// p (64 B) holds weight rows p (low nibbles) and p + 16 (high).
//
// The accumulators receive 16 x the product: the low nibble is unpacked as
// x << 4 and the high nibble as x & 0xF0, which as int8 are exactly 16 x the
// signed nibble ([-128, 112]): one instruction each, no dependent pair. The
// caller shifts the sums right by kWeightShift (exact: every sum is a
// multiple of 16, and 16 x the largest sum, 2048 x 8 x 8, fits int32).
//
// The chunk runs in 8 stages s of two packed rows, r = 2s and r + 1, and four
// vtmm (Zvt int8 reads operand registers base, base + 2, base + 4, base + 6):
// - P: rows r and r + 1 in 32 B halves, v0/v2 = row r, columns 0-31/32-63,
//   v4/v6 = row r + 1 (each an m2 pair, one register per 16 columns).
// - B: one m2 shift and one m2 and per half write weight rows r, r + 1,
//   r + 16, r + 17 (low r, low r + 1, high r, high r + 1) into v16, v18, v20,
//   v22 (columns 0-31) and v24, v26, v28, v30 (columns 32-63). Bases v16,
//   v17, v24, v25 are the 16-column groups of the four accumulators.
// - A: lanes 0..tile_rows-1 of a register loaded at activation row j are
//   row j (rows kBlockTokens = 8 or 16 bytes apart). Stage s uses base v8 + (s & 1), loaded with rows r,
//   r + 1, r + 16, r + 17 into v8 + h, v10 + h, v12 + h, v14 + h, h = s & 1.
// Within a stage the k order differs from the packed order; integer sums
// are exact, so the result does not depend on it.
//
// Scheduling (the LSU is the bound; the core retires in order from an
// 8-entry buffer, and a vtmm holds its entry ~17 cycles): each half-row of
// the next stage is loaded right after the unpack that frees its registers,
// and the A rows of stage s + 1 one before each MAC of stage s (which reads
// the other parity's registers), with m1 loads in the configuration the MACs
// set. Four pointers hold the A row addresses and are advanced during the
// unpack, so no addi takes a buffer entry between the MACs.
constexpr uint32_t kWeightShift = 4;
static_assert(kBlockTokens == 8 || kBlockTokens == 16,
              "mac4_i4: activation rows 8 or 16 bytes apart");
#define E2E_STR_(x) #x
#define E2E_STR(x) E2E_STR_(x)
E2E_INLINE void mac4_i4(const int8_t* a_rows, const uint8_t* packed,
                        uint32_t tile_rows) {
    const void* address;
    const void *a1, *a2, *a3; // pointers 1-3; a_rows itself is pointer 0
// Half c (columns 32c..32c+31) of packed row 2s + i into vd (m2).
#define E2E_LOAD_P(s, i, c, vd)                                                \
    "addi %[t], %[p], (2*" #s "+" #i ")*64+" #c "*32\n\t"                      \
    "vle8.v " #vd ", (%[t])\n\t"
// One A row of the current stage: pointer k (rows 2s, 2s + 1, 2s + 16,
// 2s + 17 for k = 0..3) into va, an m1 load, vl = 16.
#define E2E_LOAD_A(k, va) "vle8.v " #va ", (%[a" #k "])\n\t"
// Pointer k to the next stage's row.
#define E2E_NEXT_A(k)                                                          \
    "addi %[a" #k "], %[a" #k "], 2*" E2E_STR(E2E_BLOCK_TOKENS) "\n\t"
// B rows from one half-row: low nibbles (x << 4), high nibbles (x & 0xF0).
#define E2E_UNPACK(vs, lo, hi)                                                 \
    "vsll.vi " #lo ", " #vs ", 4\n\tvand.vi " #hi ", " #vs ", -16\n\t"
// Stage s: unpack its four half-rows, loading stage s + 1's into the
// registers each one frees, and advance the A pointers to stage s.
#define E2E_UNPACK_NEXT(s)                                                     \
    "vsetvli x0, %[c32], e8, m2, ta, ma\n\t"                                   \
    E2E_UNPACK(v0, v16, v20) E2E_LOAD_P(s, 0, 0, v0) E2E_NEXT_A(0)             \
    E2E_UNPACK(v2, v24, v28) E2E_LOAD_P(s, 0, 1, v2) E2E_NEXT_A(1)             \
    E2E_UNPACK(v4, v18, v22) E2E_LOAD_P(s, 1, 0, v4) E2E_NEXT_A(2)             \
    E2E_UNPACK(v6, v26, v30) E2E_LOAD_P(s, 1, 1, v6) E2E_NEXT_A(3)
#define E2E_UNPACK_LAST                                                        \
    "vsetvli x0, %[c32], e8, m2, ta, ma\n\t"                                   \
    E2E_UNPACK(v0, v16, v20) E2E_UNPACK(v2, v24, v28)                          \
    E2E_UNPACK(v4, v18, v22) E2E_UNPACK(v6, v26, v30)
// The four MACs of a stage, A from base a (msetmtype + msettn: int8, tm
// rows, vl = 16; any vset* clears mtype), with one load (or "") before each.
#define E2E_MAC(a, l0, l1, l2, l3)                                             \
    ".insn r 0x57, 7, 0x42, x0, %[mtype], x0\n\t"                              \
    ".insn r 0x57, 7, 0x44, x0, %[c16], x0\n\t"                                \
    l0 ".insn r 0x77, 0, 0x79, x1, x16, " #a "\n\t"                            \
    l1 ".insn r 0x77, 0, 0x79, x9, x17, " #a "\n\t"                            \
    l2 ".insn r 0x77, 0, 0x79, x17, x24, " #a "\n\t"                           \
    l3 ".insn r 0x77, 0, 0x79, x25, x25, " #a "\n\t"
// The MACs of an even or odd stage, loading the A rows of the next one.
#define E2E_MAC_EVEN                                                           \
    E2E_MAC(x8, E2E_LOAD_A(0, v9), E2E_LOAD_A(1, v11), E2E_LOAD_A(2, v13),     \
            E2E_LOAD_A(3, v15))
#define E2E_MAC_ODD                                                            \
    E2E_MAC(x9, E2E_LOAD_A(0, v8), E2E_LOAD_A(1, v10), E2E_LOAD_A(2, v12),     \
            E2E_LOAD_A(3, v14))
    asm volatile(
        "addi %[a1], %[a0], " E2E_STR(E2E_BLOCK_TOKENS) "\n\t"
        "addi %[a2], %[a0], 16*" E2E_STR(E2E_BLOCK_TOKENS) "\n\t"
        "addi %[a3], %[a0], 17*" E2E_STR(E2E_BLOCK_TOKENS) "\n\t"
        "vsetvli x0, %[c32], e8, m2, ta, ma\n\t"
        E2E_LOAD_P(0, 0, 0, v0) E2E_LOAD_P(0, 0, 1, v2)
        E2E_LOAD_P(0, 1, 0, v4) E2E_LOAD_P(0, 1, 1, v6)
        "vsetvli x0, %[c16], e8, m1, ta, ma\n\t"
        E2E_LOAD_A(0, v8) E2E_LOAD_A(1, v10)
        E2E_LOAD_A(2, v12) E2E_LOAD_A(3, v14)
        E2E_UNPACK_NEXT(1) E2E_MAC_EVEN E2E_UNPACK_NEXT(2) E2E_MAC_ODD
        E2E_UNPACK_NEXT(3) E2E_MAC_EVEN E2E_UNPACK_NEXT(4) E2E_MAC_ODD
        E2E_UNPACK_NEXT(5) E2E_MAC_EVEN E2E_UNPACK_NEXT(6) E2E_MAC_ODD
        E2E_UNPACK_NEXT(7) E2E_MAC_EVEN
        E2E_UNPACK_LAST E2E_MAC(x9, "", "", "", "")
        : [t] "=&r"(address), [a0] "+&r"(a_rows), [a1] "=&r"(a1),
          [a2] "=&r"(a2), [a3] "=&r"(a3)
        : [p] "r"(packed), [c32] "r"(32), [c16] "r"(16),
          [mtype] "r"((tile_rows << 10) | (4U << 5) | 3U)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31", "vl", "vtype", "memory");
#undef E2E_LOAD_P
#undef E2E_LOAD_A
#undef E2E_NEXT_A
#undef E2E_UNPACK
#undef E2E_UNPACK_NEXT
#undef E2E_UNPACK_LAST
#undef E2E_MAC
#undef E2E_MAC_EVEN
#undef E2E_MAC_ODD
}

// One chunk of 32 weight rows (E2E_MATRIX_FIFO): B = v25 means the next 64
// values of the weight stream, so only the activations are loaded. Weights are
// stored in MAC order: 4 rows x 16 columns for each accumulator in turn. The
// activations of step s + 2 load right after the MACs of step s, into the
// registers those MACs used.
E2E_INLINE void mac4_fifo(const int8_t* a_rows) {
    const void* address;
#define E2E_ROW(s, i, v)                                                       \
    "addi %[t], %[a], (4*" #s "+" #i ")*" E2E_STR(E2E_BLOCK_TOKENS)            \
    "\n\tvle8.v " #v ", (%[t])\n\t"
#define E2E_A0(s)                                                              \
    E2E_ROW(s, 0, v8) E2E_ROW(s, 1, v10) E2E_ROW(s, 2, v12) E2E_ROW(s, 3, v14)
#define E2E_A1(s)                                                              \
    E2E_ROW(s, 0, v9) E2E_ROW(s, 1, v11) E2E_ROW(s, 2, v13) E2E_ROW(s, 3, v15)
#define E2E_MAC(a)                                                             \
    ".insn r 0x77, 0, 0x79, x1, x25, " #a "\n\t"                               \
    ".insn r 0x77, 0, 0x79, x9, x25, " #a "\n\t"                               \
    ".insn r 0x77, 0, 0x79, x17, x25, " #a "\n\t"                              \
    ".insn r 0x77, 0, 0x79, x25, x25, " #a "\n\t"
    asm volatile(
        E2E_A0(0) E2E_A1(1) E2E_MAC(x8) E2E_A0(2) E2E_MAC(x9) E2E_A1(3)
        E2E_MAC(x8) E2E_A0(4) E2E_MAC(x9) E2E_A1(5) E2E_MAC(x8) E2E_A0(6)
        E2E_MAC(x9) E2E_A1(7) E2E_MAC(x8) E2E_MAC(x9)
        : [t] "=&r"(address)
        : [a] "r"(a_rows)
        : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
#undef E2E_ROW
#undef E2E_A0
#undef E2E_A1
#undef E2E_MAC
}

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
