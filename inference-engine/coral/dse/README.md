# coral/dse

Runs the config #92 firmware (row 92 of the sweep, int4) on reef-perf with
the hardware parameters you choose. The model is fixed; only the hardware
changes.

## Setup

Build reef-perf at the commit in `manifest.json` (b9dc6b6), then:

```
export REEF_PERF_DIR=<checkout>/reef-perf    # contains build/bin/reef_perf
export REEF_PERF_IMAGE=<reef-perf docker image>   # default joshv-reef:latest
```

## Usage

```
run.py                                  # M3 target, decode and prefill
run.py --set flash_bw=4 --set lsu_load_cost=1
run.py --set vec_scale=4                # whole vector engine x4
run.py --set dtcm_kb=64
run.py --sweep flash_bw=1,2,4,8 --workload decode
run.py --list                           # every parameter and its default
```

Any reef-perf parameter also works by full path:
`--set top.memory.params.dtcm_latency=2`.

`dtcm_kb` and `matrix` pick the firmware instead of changing reef-perf:
`dtcm_kb` >= 64 runs prefill in 16-token blocks; `matrix=off` (vector only)
is not built yet.

Workloads: `decode` is one decode step at position 200; `prefill` is a
16-token prompt.

## Output

Per kernel: cycles, change from the M3 target, and the **floor** (the fewest
cycles the flash link, PSRAM link or matrix array allow). Far above the
floor means the core is the limit; the busy % per unit shows which part.

## Rebuilding the ELFs

After a kernel change, run `build_elfs.sh` (needs the Coral toolchain and
`REEF_PERF_DIR`) and commit the ELFs with `manifest.json`.
