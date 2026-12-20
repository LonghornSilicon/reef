# coral/dse

Runs the config #92 firmware (row 92 of the sweep, int4) on reef-perf with
the hardware parameters you choose. The model is fixed; only the hardware
changes.

## Setup

Build reef-perf at the commit in `manifest.json` (0ba8968 on
`inference/reef-perf-dtcm-fifo`: b9dc6b6 plus the operand FIFO below, which is
off unless `matrix_in=fifo`, so every other run keeps b9dc6b6's cycles), then:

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
run.py --set matrix_in=fifo --sweep fifo_depth=2,4,8,16
run.py --set quant=per_channel --set w_bits=8 --set a_bits=8
run.py --list                           # every parameter and its default
```

Any reef-perf parameter also works by full path:
`--set top.memory.params.dtcm_latency=2`.

These parameters pick the firmware instead of changing reef-perf. Any
combination works:

| Parameter | Values | What changes |
|---|---|---|
| `dtcm_kb` | 32, >= 64 | 64: prefill in 16-token blocks |
| `matrix_in` | `regs`, `fifo` | `fifo`: the matrix engine reads weights from the DTCM through an operand FIFO (below), with no vector loads or int4 unpack |
| `quant` | `static`, `per_channel`, `dynamic` | `static`: one shift for every output. `per_channel`: a Q31 multiplier and a shift per output feature, stored after each weight group's biases (320 B per group). `dynamic`: each linear's output range found at run time, decode only (K and V keep static scales) |
| `w_bits`, `a_bits`, `kv_bits` | 4, 8 | Weights (and embeddings, LayerNorm parameters), activations, KV cache. The matrix engine multiplies int8, so int4 is a storage format |

`matrix=off` (vector only) is not built yet. The committed ELFs in `elfs/` are
the variants in `manifest.json`. Any other combination is built on first use
into `build/dse_elfs/`, which needs the Coral toolchain (`build_elfs.sh`
below). `fifo_depth`, `fifo_beat_bytes` and `fifo_setup` need
`matrix_in=fifo`.

### The operand FIFO (assumed hardware)

A FIFO in the matrix engine, 64 int8 values (one MAC's B operand) per entry,
filled by its own reads of the DTCM: `fifo_depth` entries ahead, in DTCM port
cycles the core leaves free (the DMA's priority), `fifo_beat_bytes` per read.
int4 weights are expanded to int8 on the way in, at no cost. The firmware
starts one stream per 1 KB weight chunk with a single store, then issues MACs
whose B register is `v25`. Activations still go through vector registers.
reef-perf: `memory/OperandStream.h`, deviation A9. The report adds the
cycles MACs waited for the FIFO.

Workloads: `decode` is one decode step at position 200; `prefill` is a
16-token prompt.

Scales are placeholders in every scheme (reef-perf moves no data), so these
runs compare cycles, not accuracy.

## Output

Per kernel: cycles, change from the M3 target, and the **floor** (the fewest
cycles the flash link, PSRAM link or matrix array allow). Far above the
floor means the core is the limit; the busy % per unit shows which part.

## Rebuilding the ELFs

After a kernel change, run `build_elfs.sh` (needs the Coral toolchain and
`REEF_PERF_DIR`) and commit the ELFs with `manifest.json`.
