# coral/dse

Runs the config #92 firmware (row 92 of the sweep, int4) on reef-perf with
the hardware parameters you choose. The model is fixed; only the hardware
changes.

## Setup

Build reef-perf at b9dc6b6 with `reef_perf_weight_stream.patch` applied (it
adds the weight stream for `matrix_in=flash_fifo`; with that off, runs keep
b9dc6b6's cycles):

```
git -C <checkout> checkout b9dc6b6
git -C <checkout> apply <this dir>/reef_perf_weight_stream.patch
```

then build it and set:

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
run.py --set matrix_in=flash_fifo --sweep flash_bw=1,2,4,8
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
| `matrix_in` | `regs`, `flash_fifo` | `regs`: weights go flash -> DTCM (DMA) -> vector registers -> matrix engine, as on M3. `flash_fifo`: the DMA sends them from flash straight into a FIFO in the matrix engine (below) |
| `quant` | `static`, `per_channel`, `dynamic` | `static`: one shift for every output. `per_channel`: a Q31 multiplier and a shift per output feature, stored after each weight group's biases (320 B per group). `dynamic`: each linear's output range found at run time, decode only (K and V keep static scales) |
| `w_bits`, `a_bits`, `kv_bits` | 4, 8 | Weights (and embeddings, LayerNorm parameters), activations, KV cache. The matrix engine multiplies int8, so int4 is a storage format |

`matrix=off` (vector only) is not built yet. The committed ELFs in `elfs/` are
the variants in `manifest.json`. Any other combination is built on first use
into `build/dse_elfs/`, which needs the Coral toolchain (`build_elfs.sh`
below).

### The weight stream (assumed hardware)

The link study's design (Vikshar, `studies/link-study-100-50`, sim10.patch):
a DMA transfer to a stream window (0x50000000 for int8, 0x52000000 for int4)
goes from flash into a FIFO in the matrix engine instead of the DTCM. Each
64-value unit (one MAC's B operand) is in when its last byte arrives over the
link; int4 is expanded to int8 on the way in, at no cost. The firmware keeps
two 1 KB chunks in flight and issues MACs whose B register is `v25`; each
waits for its own unit. Biases still go to the DTCM. Activations still go
through vector registers. The FIFO has no size limit in the model; the report
gives the most it held. reef-perf: `memory/OperandStream.h`, deviation A9.

## Output

Per kernel: cycles, change from the M3 target, and the **floor** (the fewest
cycles the flash link, PSRAM link or matrix array allow). Far above the
floor means the core is the limit; the busy % per unit shows which part.

## Rebuilding the ELFs

After a kernel change, run `build_elfs.sh` (needs the Coral toolchain and
`REEF_PERF_DIR`) and commit the ELFs with `manifest.json`.
