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

The shape is set by `E2E_HIDDEN`, `E2E_LAYERS`, `E2E_VOCAB`,
`E2E_MAX_CONTEXT` and `E2E_LOCAL_WINDOW` in `npu.hpp`. The defaults are
config #92; config #16 (5.85M) builds with `-DE2E_HIDDEN=256 -DE2E_LAYERS=6
-DE2E_VOCAB=4096`.

## Variants

Flags for `coral/dse` (`npu.hpp` explains each). With none set the firmware
is the W4A4KV4 firmware described here, byte for byte.

- `E2E_W_BITS`, `E2E_A_BITS`, `E2E_KV_BITS` (4 or 8): weights, embeddings and
  LayerNorm parameters; activations; KV cache. int8 weights skip the unpack and
  use `mac4`; int8 activations widen the sums that int4 kept in int16
  (decode attention, the decode LayerNorm mean).
- `E2E_QUANT`: 0 static (one shift), 1 per channel (a multiplier and a shift
  per output feature, after each group's biases), 2 dynamic (decode only:
  each linear's int32 outputs are kept, their largest magnitude sets the
  scale; residual outputs are scaled after the residual add; K and V stay
  static).
- `E2E_MATRIX_FIFO`: the DMA sends weights from flash straight into the matrix
  engine's weight stream (assumed hardware, the link study's design) and
  `mac4_fifo` takes them from there instead of vector registers.

## How int4 is handled

Zvt multiplies int8 only, so int4 is a storage format, unpacked on the vector
unit before the matrix engine sees it. Everything that crosses the flash link
is int4; the multiplies are int8. Packing is the row-pair nibble packing from
`coral/ops`: a packed group of n bytes holds two rows of n values, row A in
the low nibbles and row B in the high nibbles, so unpacking is two shifts.

- **Linear layers** (`linear.cc`): each 32-row weight chunk is 1 KB packed.
  `mac4_i4` (`npu.hpp`) streams it in 8 stages of 2 packed rows: each row
  is loaded as two 32-byte halves and unpacked straight into the vtmm B
  registers (`x << 4` and `x & 0xF0`, 16 times the signed nibbles, so the
  sums are 16x and are shifted back exactly in the epilogue), with no DTCM
  round trip. Loads for the next stage are issued as soon as their
  registers are free, so the LSU stays busy behind the 8-entry ROB. This
  is the fused unpack of `coral/ops/kernels/llm_linear_i4.cc`, restructured. Weights are symmetric, so the
  zero-point correction (128 x sum of activations) is gone. Biases stay
  int32.
- **KV cache** (`attention.cc`): each 16-position block is DMA'd packed (256 B
  for K, 256 B for V). Prefill unpacks it into `key_block` / `value_block`
  for the matrix engine. Decode works on the packed block in registers on
  the vector unit (one query row would use one row of the array), and
  unpacks only the newest block, to insert the token. The newest block is
  repacked before it is written back. K^T packs dims d and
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

**2,685,318 cycles in the ROI: 54 ms at 50 MHz, about 18.6 tokens/s.**

| Kernel | Cycles | Share |
|---|---:|---:|
| embed | 2,571 | 0.1% |
| ln1 + ln2 | 6,440 | 0.2% |
| qkv | 266,002 | 9.9% |
| attention (global, 201 keys) | 203,108 | 7.6% |
| attn_out | 89,284 | 3.3% |
| fc1 + GeLU | 353,484 | 13.2% |
| fc2 + residual | 342,724 | 12.8% |
| ln_f | 3,199 | 0.1% |
| lm_head + argmax (512 x 8192) | 1,418,506 | 52.8% |

A 16-token prefill (`-DE2E_PROMPT=16 -DE2E_NEW_TOKENS=1`) takes 4,488,012.
Before the kernel tuning on `inference/small-kernels-fix` these were
4,818,151 and 6,993,947.

**lm_head is half the step.** With one layer, the 8k-vocabulary output
matrix (2.1 MB packed) is bigger than the layer itself (1.6 MB).

**Decode is close to the flash link, and the core keeps pace with it.** One
token reads 3.72 MB of weights from flash, about 1.9M cycles at 2 B/cycle
(2.1M with the 68-cycle latency per 1 KB transfer), and about 100 KB of KV
from PSRAM. The run takes 2.7M: the flash link is busy 76% of the time, the
LSU 83%, the matrix array 4%. Per 1 KB weight chunk the core needs about as
long as the transfer (~550-600 cycles, mostly the LSU loading and the ROB
waiting on vector results), and the single DMA channel's WAIT returns only
when every transfer is done, so compute and the next transfer overlap but
do not hide the link's idle time between transfers.

### Against the 28M int8 kernels

The layer shape (512 hidden, MLP 2048) is the same as TinyStories-28M, so the
per-layer kernels compare int4 against int8 directly. The 28M numbers are
from `coral/ops/results/llm.md`, measured with the same "fast" memory config.
The linears and `lm_head` do not depend on position; attention does not
compare, because the 28M step was measured at context 1024.

| Kernel | 28M int8 | #92 int4 | Speedup |
|---|---:|---:|---:|
| qkv | 513,039 | 266,002 | 1.93x |
| attn_out | 184,036 | 89,284 | 2.06x |
| fc1 | 707,444 | 353,484 | 2.00x |
| fc2 | 644,736 | 342,724 | 1.88x |
| layernorm | 36,560 | 3,247 | (decode path) |
| lm_head (512 x 50,304 vs 512 x 8,192) | 14,882,417 | 1,418,506 | 10.5x |
| Whole decode step | 39,553,712 | 2,685,318 | 14.7x |

**int4 weights make the linears about 2x faster at 2 B/cycle**, now that
the int4 kernels run at about the speed of the link. (Before the tuning on
`inference/small-kernels-fix` they were only 4-7% faster: the int4 kernels
were limited by the core, not the link.) The int8 numbers are from the
older kernels and have not been retuned the same way. The speedup on the
whole model also comes from the shape: 1 layer instead of 8 and an 8k
vocabulary instead of 50k.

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
- Prefill is measured only as the 16-token total above.
