# small_kernels

The firmware kernels for the smallest model in the architecture sweep,
config #16, with everything in int4 (W4A4KV4). It is the same program
structure as `coral/kernels` (one file per kernel, `main.cc` for the whole
model, `standalone.cc` for one kernel); the model shape, the flash layout and
the arithmetic changed.

| | `coral/kernels` | `coral/small_kernels` |
|---|---|---|
| Model | TinyStories-28M | config #16, 5.85M parameters |
| Hidden, layers, MLP | 512, 8, 2048 | 256, 6, 1024 |
| Heads, head dim | 16, 32 | 16, 16 (head count is an assumption; the sweep table does not give it) |
| Vocabulary, context | 50,257, 2048 | 4,096, 256 |
| Attention | global / local 256, alternating | global / local 32, alternating |
| Weights, embeddings, LayerNorm params | int8 (weights uint8, zero point 128) | int4, signed, packed 2 per byte |
| KV cache | int8 | int4, packed |
| Activations | int8 | int4 values, one per byte in the DTCM |
| Model in flash | about 74.5 MB | 3.52 MB |
| KV cache per position | 8 KB | 1.5 KB (384 KB for all 256 positions) |

## How int4 is handled

Zvt multiplies int8 only, so int4 is a storage format, unpacked on the vector
unit before the matrix engine sees it. Packing is the row-pair nibble packing
from `coral/ops`: a packed group of n bytes holds two rows of n values, row A
in the low nibbles and row B in the high nibbles, so unpacking is two shifts.

- **Linear layers** (`linear.cc`): each 32-row weight chunk is 1 KB packed.
  `mac4_i4` (`npu.hpp`) loads 4 packed rows and unpacks them straight into the
  vtmm B registers, with no DTCM round trip. This is the fused unpack from
  `coral/ops/kernels/llm_linear_i4.cc`, which measured 1.79x faster than int8
  there. Weights are symmetric, so the zero-point correction (128 x sum of
  activations) is gone. Biases stay int32.
- **KV cache** (`attention.cc`): each 16-position block is DMA'd packed (128 B
  for K, 128 B for V), unpacked once into `key_block` / `value_block`, and
  the newest block is repacked before it is written back. K^T packs dims d and
  d + 8; V packs positions p and p + 8.
- **Embeddings and LayerNorm** (`embed.cc`, `layernorm.cc`): each row is
  128 B packed and unpacked after the DMA. gamma and beta share one packed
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

**4,913,111 cycles in the ROI: 98 ms at 50 MHz, about 10.2 tokens/s.**

| Kernel (all 6 layers) | Cycles | Share |
|---|---:|---:|
| embed | 1,280 | 0.0% |
| ln1 + ln2 | 246,835 | 5.0% |
| qkv | 795,996 | 16.2% |
| attention | 824,376 | 16.8% |
| attn_out | 303,078 | 6.2% |
| fc1 + GeLU | 1,165,020 | 23.7% |
| fc2 + residual | 951,870 | 19.4% |
| ln_f | 20,573 | 0.4% |
| lm_head + argmax | 604,083 | 12.3% |

Attention per layer: 212,665 cycles for the global layers (201 keys) and
62,127 for the local layers (32-token window, 3 KV blocks).

**Decode here is compute-bound, not flash-bound.** One token reads about
3.1 MB from flash (2.96 MB of weights plus about 0.2 MB of KV), so about 1.6M
cycles at 2 B/cycle. The run takes 4.9M, and the flash link is busy 32% of
the time. The LSU is busy 51% and the matrix array 1.9%: the core spends its
time loading operands and unpacking int4. Halving the bytes again would not
help much. Lowering the per-chunk unpack and operand-load cost would, as
would native int4 in Zvt.

### Against the 28M int8 kernels

These are the per-kernel numbers from `coral/ops/results/llm.md` ("fast":
flash 2 B/cycle, KV on PSRAM at 1 B/cycle, decode at position 1024). The
linear kernels and `lm_head` do not depend on position, so those rows
compare directly. Attention does not compare directly: the context and the
KV link differ.

| Kernel, one layer | 28M int8 | small int4 | Speedup |
|---|---:|---:|---:|
| qkv | 513,039 | 132,666 | 3.9x |
| attn_out | 184,036 | 50,513 | 3.6x |
| fc1 | 707,444 | 194,170 | 3.6x |
| fc2 | 644,736 | 158,645 | 4.1x |
| layernorm | 36,560 | 20,570 | 1.8x |
| lm_head (once per token) | 14,882,417 | 604,083 | 24.6x |

The linear layers have 4x fewer weights and run about 4x faster (3.6x to
4.1x). They are compute-bound in both models, so the halved bytes of int4 do
not add to that.
`lm_head` gains the most, from the 12x smaller vocabulary on top of int4.

## Limits

- The 16-head split is an assumption. The sweep table gives hidden size and
  layers but not heads.
- The `lm_head` is stored as a separate transposed matrix (540 KB), as in
  `coral/kernels`; the embedding table is not reused for it.
- Prefill is not measured here.
