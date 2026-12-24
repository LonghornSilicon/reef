# LSU 2.5 as modelled in the link study

Every "LSU 2.5" number in this study comes from four reef-perf settings on the
stock simulator. There is no simulator code change and no firmware change: the
same ELFs run with different LSU costs.

## Definition used here

The double-buffered LSU only: two load/store slots that alternate.

| Setting (`top.core.lsu.params.`) | M3 as built | LSU 2.5 here | Meaning |
| --- | --- | --- | --- |
| `lsu_vector_load_reg_overhead` | 3 | 1 | Extra cycles per 16-byte vector register loaded (4 cycles per register becomes 2) |
| `lsu_vector_store_reg_overhead` | 2 | 1 | Extra cycles per vector register stored (3 becomes 2) |
| `lsu_vector_switch_cycles` | 1 | 0 | Cycles to switch between vector memory instructions |
| `lsu_scalar_occupancy_overhead` | 3 | 1 | One scalar memory operation every 2 cycles instead of every 4 |

`lsu25.yaml` holds these; `rob16.yaml` sets the scalar ROB to 16 entries (M3: 8).

What this is not:

- The wider (128-bit) barrel shifter is not modelled. There is no setting for it.
- The values are assumptions about what double buffering gives, not RTL
  measurements. First used in `../LOG.md` step 6.11.
- It is not the backend team's definition. Their slides change one thing at a
  time: a second LSU execution slot, or the load overhead alone (3 to 1). This
  one changes four costs together, so its gain is larger.

## Results: 7M (PR #64 ELFs), decode at token 200 and a 16-token prefill

Runner's default memory settings (flash first byte 68 cycles, PSRAM first byte
30, PSRAM burst 100 B):

| Core | Decode cycles | Decode tokens/s | vs M3 | Prefill ms | vs M3 |
| --- | --- | --- | --- | --- | --- |
| M3 as built | 2,685,318 | 18.62 | | 89.76 | |
| ROB 16 | 2,552,891 | 19.59 | +5.2% | 82.81 | -7.7% |
| LSU 2.5 | 2,478,737 | 20.17 | +8.3% | 81.51 | -9.2% |
| LSU 2.5 + ROB 16 | 2,443,851 | 20.46 | +9.9% | 78.47 | -12.6% |

Datasheet memory settings (flash first byte 18 cycles, PSRAM first byte 28,
PSRAM burst 372 B), as used for the handoff slides:

| Core | Decode cycles | Decode tokens/s | vs M3 | Prefill ms | vs M3 |
| --- | --- | --- | --- | --- | --- |
| M3 as built | 2,665,859 | 18.76 | | 89.44 | |
| ROB 16 | 2,422,446 | 20.64 | +10.0% | 79.97 | -10.6% |
| LSU 2.5 | 2,292,077 | 21.81 | +16.3% | 76.61 | -14.3% |
| LSU 2.5 + ROB 16 | 2,251,577 | 22.21 | +18.4% | 73.57 | -17.7% |

- The M3 and ROB 16 rows at the default settings are the backend slides' numbers
  (53.71 ms and 51.06 ms decode; 89.76 ms and 82.81 ms prefill).
- The core changes gain more at the datasheet settings because memory is faster
  there (first byte 18 cycles, not 68), so the core is more of the limit.

## Rerunning

```bash
DSE=<inference/dse checkout>/inference-engine/coral/dse REEF_PERF_DIR=<reef-perf at b9dc6b6> ./run.sh
```

`run.sh` uses Joshua Vigel's `run.py` from `inference/dse` at 145c11a (PR #64).
Straight on the simulator, add `-c lsu25.yaml` (and `-c rob16.yaml`) after the
machine and memory configs; that gives the same cycle counts.

| Path | What it is |
| --- | --- |
| `lsu25.yaml`, `rob16.yaml` | The settings as reef-perf config overlays |
| `run.sh` | The eight runs above |
| `runs/` | `run.py` output of each run (`<memory>_<core>.json`) |
