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
| KV cache | int8, in flash | int4, packed, in PSRAM at 0x24000000 (the SoC plan) |
| Activations | int8 | int4 values, one per byte in the DTCM |
| Model in flash | about 74.5 MB | 5.89 MB |
| KV cache per position | 8 KB | 512 B (128 KB for all 256 positions) |

The shape is set by `E2E_HIDDEN`, `E2E_LAYERS`, `E2E_HEADS`, `E2E_MLP`,
`E2E_VOCAB`, `E2E_MAX_CONTEXT` and `E2E_LOCAL_WINDOW` in `npu.hpp`. The
defaults are config #92; config #16 (5.85M) builds with `-DE2E_HIDDEN=256
-DE2E_LAYERS=6 -DE2E_VOCAB=4096`.

Flags for the sweeps each change one thing against W4A4KV4 (`npu.hpp` and
`main.cc` explain them): `E2E_W8` (int8 weights), `E2E_W4_NATIVE` (native int4
lane, timing model), `E2E_KV8` (int8 KV cache), `E2E_NO_MATRIX` (MACs on the
vector unit), `E2E_NO_DMA` (core copies), `E2E_RANK` (low-rank linears) and
`E2E_EXIT_LAYER` / `E2E_EXIT_TAKEN` (early exit). `coral/tools/build_sweep.sh`
builds the ELFs in `coral/arch_sweep` and `coral/model_sweep` from them.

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

Run with reef-perf from `yuvesh-kernel-integration` (b9dc6b6), with the
weights on XSPI flash at 2 B/cycle and the KV cache on its own PSRAM link at
1 B/cycle. This is the "fast" config of `coral/ops/tools/run.sh`:

```
reef_perf --elf build/small/dec200/e2e.elf \
  -c configs/machines/m3.yaml -c configs/machines/m3_vme.yaml \
  -c configs/matrix/coral_vme.yaml \
  -c configs/memory/xspi_dtr.yaml -c configs/memory/psram_kv.yaml \
  -p top.memory.params.ext_ram_bytes_per_cycle 1 \
  -p top.memory.params.host_boot true --ext-mem-mb 160
```

`xspi_dtr.yaml` sets 2 B/cycle and a 68-cycle latency; `psram_kv.yaml` sets
the PSRAM at 0x24000000 with 30/16-cycle read/write latency and 100-byte
bursts.

## Results: one decode step at position 200

`e2e.elf` built with `-DE2E_START_POS=200 -DE2E_NEW_TOKENS=1`: the whole
model, one token, 200 positions already in the KV cache.

**4,818,151 cycles in the ROI: 96 ms at 50 MHz, about 10.4 tokens/s.**

| Kernel | Cycles | Share |
|---|---:|---:|
| embed | 2,570 | 0.1% |
| ln1 + ln2 | 75,421 | 1.6% |
| qkv | 480,922 | 10.0% |
| attention (global, 201 keys) | 385,171 | 8.0% |
| attn_out | 172,887 | 3.6% |
| fc1 + GeLU | 678,937 | 14.1% |
| fc2 + residual | 607,718 | 12.6% |
| ln_f | 37,542 | 0.8% |
| lm_head + argmax (512 x 8192) | 2,376,983 | 49.3% |

**lm_head is half the step.** With one layer, the 8k-vocabulary output
matrix (2.1 MB packed) is bigger than the layer itself (1.6 MB).

**Decode is compute-bound, not memory-bound.** One token reads 3.72 MB of
weights from flash, about 1.9M cycles at 2 B/cycle, and about 100 KB of KV
from PSRAM, about 0.1M cycles at 1 B/cycle. The run takes 4.8M: the flash
link is busy 43% of the time and the PSRAM link 3%. The LSU is busy 52% and
the matrix array 2.4%: the core spends its time loading operands and
unpacking int4.

### Against the 28M int8 kernels

The layer shape (512 hidden, MLP 2048) is the same as TinyStories-28M, so the
per-layer kernels compare int4 against int8 directly. The 28M numbers are
from `coral/ops/results/llm.md`, measured with the same "fast" memory config.
The linears and `lm_head` do not depend on position; attention does not
compare, because the 28M step was measured at context 1024.

| Kernel | 28M int8 | #92 int4 | Speedup |
|---|---:|---:|---:|
| qkv | 513,039 | 480,922 | 1.07x |
| attn_out | 184,036 | 172,887 | 1.06x |
| fc1 | 707,444 | 678,937 | 1.04x |
| fc2 | 644,736 | 607,718 | 1.06x |
| layernorm | 36,560 | 37,823 | 0.97x |
| lm_head (512 x 50,304 vs 512 x 8,192) | 14,882,417 | 2,376,983 | 6.3x |
| Whole decode step | 39,553,712 | 4,818,151 | 8.2x |

**At 2 B/cycle, int4 weights make the linears only 4-7% faster.** The int8
linears were already compute-bound at this flash speed, so halving the bytes
mostly moves idle time on the link. The fused unpack's savings in operand
loads give the few percent. int4 pays off where the link is the limit:
`coral/ops/results/llm.md` measured 1.79x at the 1 B/cycle base flash. The
speedup on the whole model comes from the shape: 1 layer instead of 8 and an
8k vocabulary instead of 50k.

### Config #16 for reference

Config #16 (5.85M: 256 hidden, 6 layers, 4k vocabulary), built from the same
sources with the defines above, took 4,913,111 cycles for the same decode
step (98 ms). That run predates the move of the KV cache to PSRAM: it had the
weights and the KV cache on one flash link at 2 B/cycle with latency 1.

## Limits

- The 16-head split is an assumption. The sweep table gives hidden size and
  layers but not heads.
- The `lm_head` is stored as a separate transposed matrix (2.1 MB), as in
  `coral/kernels`; the embedding table is not reused for it. With a tied
  head the model is 3.76 MB.
- Prefill is not measured here.
