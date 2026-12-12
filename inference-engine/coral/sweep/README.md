# Sweep ELFs for config #16

Prebuilt kernel ELFs for the architecture team's hardware sweeps. The model is
fixed at config #16 (256 hidden, 6 layers, MLP 1024, 4k vocab, context 256),
and only the hardware changes between runs.

## Why config #16

- **It is the inference team's pick.** #16 is the finalist of the model sweep,
  and its quality is well ahead of #92's.
- **Smaller than #92 once in int4.** #16 has 5.85M parameters against #92's
  7.48M, so in int4 it is about 2.9 MB against #92's 3.7 MB. #92 only looked
  smallest because it was the one small model measured in int4.
- **Trade-offs.** int4 has not been tested on #16 yet, and int4 cost a lot of
  quality on a similar narrow model, so its first training run checks that.
  #16 also has 6 layers instead of 1, so a decode step runs six layers of
  small linears plus a smaller lm_head (256 x 4096 instead of 512 x 8192).

## Files

`elfs/i8/` is W8A8KV8 (`coral/kernels`, KV cache in flash). `elfs/i4/` is
W4A4KV4 (`coral/small_kernels`, packed int4 storage unpacked to int8 on the
vector unit, KV cache in PSRAM at 0x24000000). So comparing KV8 with KV4 also
moves the cache from flash to PSRAM.

| ELF | What it runs |
|---|---|
| `qkv`, `attn_out`, `fc1`, `fc2` | One linear for one decode token (layer 0) |
| `lm_head` | 256 x 4096 head plus argmax |
| `embed`, `layernorm` | Token + position embedding; one LayerNorm |
| `attention_pos32_global` | Decode attention at position 32, global layer |
| `attention_pos255_global` | Decode attention at position 255, global layer |
| `attention_pos255_local` | Decode attention at position 255, local layer (32-token window in int4; the int8 kernels use a 256 window, so it matches global here) |
| `decode_step_pos200` | The whole model, one decode token at position 200, for checking that the kernel sums add up |

The linears, `lm_head`, `embed` and `layernorm` do not depend on position.
A decode step is about embed + 6 x (2 layernorm + qkv + attention + attn_out
+ fc1 + fc2) + layernorm + lm_head, with even layers global and odd layers
local. The 16-head split is an assumption, as in `small_kernels`.

## Baseline results

Every ELF runs to completion on reef-perf `yuvesh-kernel-integration` b9dc6b6
with the fast config below. ROI cycles:

| ELF | int8 | int4 |
|---|---:|---:|
| qkv | 146,081 | 125,133 |
| attn_out | 55,197 | 47,848 |
| fc1 | 205,909 | 183,795 |
| fc2 | 174,601 | 148,492 |
| lm_head | 618,765 | 560,820 |
| embed | 907 | 1,304 |
| layernorm | 19,917 | 20,114 |
| attention_pos32_global | 37,103 | 45,772 |
| attention_pos255_global | 183,964 | 236,201 |
| attention_pos255_local | 183,966 | 59,404 |
| **decode_step_pos200** | **5,434,968** | **4,940,831** |

The int4 decode step is about the same as #92's (4,818,151 cycles in
`small_kernels/README.md`, which this build reproduces exactly). Adding up the
kernels, with attention at position 200 interpolated, comes within about 3%
(int8) and 7% (int4) of the full decode step.

## Running

Same command as `small_kernels/README.md` (the "fast" config: flash
2 B/cycle, PSRAM 1 B/cycle), changing one hardware parameter per run. `configs/matrix/` also has `tree_8x8.yaml`, `os_systolic_16x16.yaml` and `ws_systolic_16x16.yaml`, which may serve the array-size rows (not checked).

```
reef_perf --elf coral/sweep/elfs/i4/fc1.elf \
  -c configs/machines/m3.yaml -c configs/machines/m3_vme.yaml \
  -c configs/matrix/coral_vme.yaml \
  -c configs/memory/xspi_dtr.yaml -c configs/memory/psram_kv.yaml \
  -p top.memory.params.ext_ram_bytes_per_cycle 1 \
  -p top.memory.params.host_boot true --ext-mem-mb 160
```

## Rebuilding

```
coral/tools/build_sweep.sh                    # config #16 into build/sweep
SWEEP_SHAPE="" coral/tools/build_sweep.sh     # config #92 (512 hidden, 1 layer, 8k vocab)
```

Built with Coral's GCC (`coral/tools/setup_toolchain.sh`).
