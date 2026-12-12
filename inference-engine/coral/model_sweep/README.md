# Model sweep ELFs

One decode step (position 200, context 256) for each model config the
inference team is weighing, so the architecture team can compare their speed
on the same hardware configs. Each is built in int8 (`i8/`, W8A8KV8,
`coral/kernels`, KV cache in flash) and int4 (`i4/`, W4A4KV4,
`coral/small_kernels`, KV cache in PSRAM). All use 4k vocab except #92 (8k),
and MLP = 4 x hidden.

| ELF | Hidden x layers | Heads | int8 cycles | int4 cycles |
|---|---|---:|---:|---:|
| `cfg16_256x6` | 256 x 6 (config #16, the base) | 16 | 5,434,968 | 4,940,831 |
| `deep_192x8` | 192 x 8 | 12 | 4,647,817 | 4,165,684 |
| `deep_128x10` | 128 x 10 | 8 | 3,255,896 | 2,904,070 |
| `cfg92_512x1` | 512 x 1 (config #92, for reference) | 16 | 4,931,344 | 4,818,151 |

Cycles are ROI cycles on reef-perf `yuvesh-kernel-integration` b9dc6b6 with
the fast config (flash 2 B/cycle, PSRAM 1 B/cycle); the run command is in
`coral/arch_sweep/README.md`. `cfg16_256x6` is the same ELF as
`coral/arch_sweep/*/decode_step_pos200.elf`.

`deep_192x8` and `deep_128x10` are the smaller, deeper shapes in the training
plan. Their head counts keep the head dim at 16, which the int4 tiles need;
the sweep table doesn't give head counts, so all of them are assumptions.
Low-rank linears and early exit need new kernels and aren't here yet.

## Rebuilding

```
coral/tools/build_sweep.sh models
```

`E2E_HEADS` (default 16) is new in both `npu.hpp` files for these shapes.
