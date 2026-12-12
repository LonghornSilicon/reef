# Architecture sweep ELFs: config #16, one change each

Every ELF here is the whole model, config #16 (256 hidden, 6 layers, 16
heads, MLP 1024, 4k vocabulary, context 256, alternating global / local 32
attention), running one decode step at position 200. `baseline.elf` is the
W4A4KV4 firmware from `coral/small_kernels`; each other ELF changes one thing
in it, or a few things at once where the name joins them with `+`. Compare
each ELF's ROI cycles (mcycle) with the baseline's.

Config #16 is the model inference picked (Dec 12): the sweep finalist, and
about 2.9 MB of weights in int4 against #92's 3.7 MB. int4 has not been
trained on #16 yet; that is the first training experiment.

| ELF | Change against the baseline | ROI cycles |
|---|---|---:|
| `baseline.elf` | none: int4 weights, KV and activations; int4 unpacked on the vector unit | 4,940,831 |
| `no_int4.elf` | no int4 support: int8 weights (2 KB chunks) and int8 KV cache | 4,994,194 |
| `native_int4_lane.elf` | native int4 lane: packed int4 straight into the matrix engine, no unpack (timing model, below) | 3,615,353 |
| `int8_kv_cache.elf` | no int4 KV: KV cache in int8 (2x PSRAM bytes, no unpack or repack) | 4,847,055 |
| `no_matrix_engine.elf` | no matrix engine: every MAC on the vector unit | 4,896,723 |
| `no_dma.elf` | no DMA: the core copies flash and PSRAM data with vector loads | 21,379,730 |
| `no_matrix_engine+no_dma.elf` | both of the above | 21,144,023 |
| `no_int4+no_matrix_engine.elf` | int8 weights and KV, MACs on the vector unit | 7,458,222 |
| `native_int4_lane+int8_kv_cache.elf` | native int4 lane, int8 KV cache | 3,522,061 |

Cycles are from reef-perf b9dc6b6 with the run command below. Build flags are
in `coral/tools/build_sweep.sh`; `coral/small_kernels/npu.hpp` explains each.

How the changes are modelled:

- **Native int4 lane.** Zvt has no int4 mode, so this is a timing model: int4
  bytes come from flash as in the baseline, the unpack is skipped, and the
  matrix engine gets the packed bytes as int8 operands with half the vtmm
  instructions of the unpacked path, as a lane doing two int4 k-steps per byte
  would. The results are not numerically right.
- **No matrix engine.** The vector unit does the same MACs: widening
  multiply-adds over 64 lanes, int16 sums for int4 and int32 for int8, with the
  four accumulators in the DTCM. Same vector unit as today, no extra lanes.
- **No DMA.** Every transfer the DMA would make is a vector load and store
  loop on the core, so it blocks until done.

## Where the baseline's decode step goes

| Part | Cycles | Share |
|---|---:|---:|
| Layer linears (Q, K, V, out, fc1, fc2) | 3,218,376 | 65% |
| of which fc1 + fc2 | 2,117,694 | 43% |
| Attention (6 layers x 16 heads) | 849,483 | 17% |
| lm_head | 604,150 | 12% |
| LayerNorms | 267,416 | 5% |

The LSU is busy 51% of the step, the flash link 34% and the matrix array 2%.
Every weight byte costs about 1.33 cycles, most of it unpacking int4 on the
vector unit, so the step is set by weight bytes plus a fixed cost per layer
and head (about 9k cycles per head per layer for attention at position 200).

## reef-perf settings

Changes that need no new ELF are reef-perf settings: run `baseline.elf` with
them.

| Setting | Values |
|---|---|
| Matrix engine size | `configs/matrix/` (`tree_8x8.yaml`, `os_systolic_16x16.yaml`, ...) |
| LSU | `lsu_v3_slots` 1 and 2; `lsu_v3_bus_bytes` 16 and 32 |
| Flash bandwidth | 1, 2, 4 B/cycle |
| PSRAM (KV) bandwidth | `ext_ram_bytes_per_cycle` 0.25, 0.5, 1 |
| Frontend width, scalar ROB | 1 or 2 instructions; current and larger ROB |

## Run command

From `reef-perf/`:

```
build/bin/reef_perf --elf ../inference-engine/coral/arch_sweep/baseline.elf \
  -c configs/machines/m3.yaml -c configs/machines/m3_vme.yaml \
  -c configs/matrix/coral_vme.yaml -c configs/memory/xspi_dtr.yaml \
  -c configs/memory/psram_kv.yaml \
  -p top.memory.params.ext_ram_bytes_per_cycle 1 \
  -p top.memory.params.host_boot true --ext-mem-mb 160
```

## Rebuilding

```
CORAL_TOOLCHAIN=/path/to/toolchain coral/tools/build_sweep.sh
```
