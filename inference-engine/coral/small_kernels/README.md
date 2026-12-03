# small_kernels

The firmware kernels for config #92 of the architecture sweep, the config with
the smallest storage, with everything in int4 (W4A4KV4). It is the same
program structure as `coral/kernels` (one file per kernel, `main.cc` for the
whole model, `standalone.cc` for one kernel); the model shape, the flash
layout and the arithmetic changed.

| | `coral/kernels` | `coral/small_kernels` |
|---|---|---|
| Model | TinyStories-28M | config #92, 7.48M parameters (3.15M non-embedding) |
| Hidden, layers, MLP | 512, 8, 2048 | 512, 1, 2048 |
| Heads, head dim | 16, 32 | 16, 32 (head count is an assumption; the sweep table does not give it) |
| Vocabulary, context | 50,257, 2048 | 8,192, 256 |
| Attention | global / local 256, alternating | global / local 32, alternating (one layer: global) |
| Weights, embeddings, LayerNorm params | int8 (weights uint8, zero point 128) | int4, signed, packed 2 per byte |
| KV cache | int8 | int4, packed |
| Activations | int8 | int4 values, one per byte in the DTCM |
| Model in flash | about 74.5 MB | 5.89 MB |
| KV cache per position | 8 KB | 512 B (128 KB for all 256 positions) |

The shape is set by `E2E_HIDDEN`, `E2E_LAYERS`, `E2E_VOCAB`,
`E2E_MAX_CONTEXT` and `E2E_LOCAL_WINDOW` in `npu.hpp`. The defaults are
config #92; config #16 (5.85M) builds with `-DE2E_HIDDEN=256 -DE2E_LAYERS=6
-DE2E_VOCAB=4096`.

## How int4 is handled

Zvt multiplies int8 only, so int4 is a storage format, unpacked on the vector
unit before the matrix engine sees it. Everything that crosses the flash link
is int4; the multiplies are int8. Packing is the row-pair nibble packing from
`coral/ops`: a packed group of n bytes holds two rows of n values, row A in
the low nibbles and row B in the high nibbles, so unpacking is two shifts.

- **Linear layers** (`linear.cc`): each 32-row weight chunk is 1 KB packed.
  `mac4_i4` (`npu.hpp`) loads 4 packed rows and unpacks them straight into the
  vtmm B registers, with no DTCM round trip. This is the fused unpack from
  `coral/ops/kernels/llm_linear_i4.cc`. Weights are symmetric, so the
  zero-point correction (128 x sum of activations) is gone. Biases stay
  int32.
- **KV cache** (`attention.cc`): each 16-position block is DMA'd packed (256 B
  for K, 256 B for V), unpacked once into `key_block` / `value_block`, and
  the newest block is repacked before it is written back. K^T packs dims d and
  d + 16; V packs positions p and p + 8.
- **Embeddings and LayerNorm** (`embed.cc`, `layernorm.cc`): each row is
  256 B packed and unpacked after the DMA. gamma and beta share one packed
  row.
- **Activations** are clamped to [-8, 7] (`to_i4`) but stored one per byte.
  They live only in the DTCM, so packing them would add work without saving
  any transfers. The softmax probabilities in attention stay 8-bit.

The requantization shift (12) and the GeLU table are placeholders, as in
`coral/kernels`. reef-perf moves no data, so these numbers are timing only.

## Build and run

```
E2E_SRC=coral/small_kernels E2E_OUT=build/small/dec200 \
  coral/tools/build.sh -DE2E_TOKENS=1 -DE2E_START_POS=200 -DE2E_NEW_TOKENS=1
```

`E2E_SRC` is new in `coral/tools/build.sh`; it defaults to `coral/kernels`.
The knobs are those in `coral/README.md`. `E2E_START_POS + E2E_TOKENS` must
stay within the 256-position context. With the toolchain in the `coral-gcc`
volume, add `CORAL_VOLUME=coral-gcc`.

Run with reef-perf from `yuvesh-kernel-integration` (b9dc6b6), using the
command in `coral/README.md`: XSPI at 2 B/cycle, latency 1, with the weights
and the KV cache on the same link.

## Results: one decode step at position 200

`e2e.elf` built with `-DE2E_START_POS=200 -DE2E_NEW_TOKENS=1`: the whole
model, one token, 200 positions already in the KV cache.

**4,807,598 cycles in the ROI: 96 ms at 50 MHz, about 10.4 tokens/s.**

| Kernel | Cycles | Share |
|---|---:|---:|
| embed | 2,436 | 0.1% |
| ln1 + ln2 | 75,421 | 1.6% |
| qkv | 480,721 | 10.0% |
| attention (global, 201 keys) | 375,221 | 7.8% |
| attn_out | 172,820 | 3.6% |
| fc1 + GeLU | 678,870 | 14.1% |
| fc2 + residual | 607,651 | 12.6% |
| ln_f | 37,542 | 0.8% |
| lm_head + argmax (512 x 8192) | 2,376,916 | 49.4% |

**lm_head is half the step.** With one layer, the 8k-vocabulary output
matrix (2.1 MB packed) is bigger than the layer itself (1.6 MB).

**Decode is compute-bound, not flash-bound.** One token reads about 3.8 MB
from flash (3.72 MB of weights plus 0.1 MB of KV), so about 1.9M cycles at
2 B/cycle. The run takes 4.8M, and the flash link is busy 39% of the time.
The LSU is busy 52% and the matrix array 2.4%: the core spends its time
loading operands and unpacking int4.

### Against the 28M int8 kernels

The layer shape (512 hidden, MLP 2048) is the same as TinyStories-28M, so the
per-layer kernels compare int4 against int8 directly. The 28M numbers are
from `coral/ops/results/llm.md` ("fast": flash 2 B/cycle, KV on PSRAM at
1 B/cycle). The linears and `lm_head` do not depend on position; attention
does not compare (context 1024 there, and a different KV link).

| Kernel | 28M int8 | #92 int4 | Speedup |
|---|---:|---:|---:|
| qkv | 513,039 | 480,721 | 1.07x |
| attn_out | 184,036 | 172,820 | 1.06x |
| fc1 | 707,444 | 678,870 | 1.04x |
| fc2 | 644,736 | 607,651 | 1.06x |
| layernorm | 36,560 | 37,823 | 0.97x |
| lm_head (512 x 50,304 vs 512 x 8,192) | 14,882,417 | 2,376,916 | 6.3x |

**At 2 B/cycle, int4 weights make the linears only 4-7% faster.** The int8
linears were already compute-bound at this flash speed, so halving the bytes
mostly moves idle time on the link. The fused unpack's savings in operand
loads give the few percent. int4 pays off where the link is the limit:
`coral/ops/results/llm.md` measured 1.79x at the 1 B/cycle base flash. The
speedup on the whole model comes from the shape: 1 layer instead of 8 and an
8k vocabulary instead of 50k.

### Config #16 for reference

Config #16 (5.85M: 256 hidden, 6 layers, 4k vocabulary), built from the same
sources with the defines above, takes 4,913,111 cycles for the same decode
step (98 ms). Its linears are 4x smaller but there are 6 layers, and its
`lm_head` is 604,083 cycles.

## Limits

- The 16-head split is an assumption. The sweep table gives hidden size and
  layers but not heads.
- The `lm_head` is stored as a separate transposed matrix (2.1 MB), as in
  `coral/kernels`; the embedding table is not reused for it. With a tied
  head the model is 3.76 MB.
- Prefill is not measured here.
