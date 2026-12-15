# coral/dse: hardware what-if runs for the config #92 firmware

Prebuilt firmware for the config #92 model (row 92 of the architecture sweep:
7.48M parameters, 512 hidden, 1 layer, 8k vocabulary, everything int4) and a
script that runs it on reef-perf with the hardware parameters you choose.
The model is fixed; only the hardware changes.

```
run.py                                       # M3 target: decode and prefill
run.py --set lsu_load_cost=1                 # one change
run.py --set flash_bw=4 --set flash_latency=20 --workload decode
run.py --set vec_scale=4                     # 4x vector engine
run.py --set dtcm_kb=64                      # 64 KB DTCM (picks other firmware)
run.py --sweep flash_bw=1,2,4,8              # one point per value
run.py --list                                # all parameters and defaults
```

Each run prints, per workload, the cycles per kernel and in total, the change
from the M3 target, the lowest cycle count the memory links and the matrix
array would allow (the floor), and how busy each unit was. `--json FILE`
saves the same data.

## Setup

1. Build reef-perf at the commit in `manifest.json` (`reef_perf.commit`,
   currently b9dc6b6 on `yuvesh-kernel-integration`), inside the reef-perf
   Docker image:
   ```
   git worktree add --detach ../reef-perf-dse b9dc6b6
   docker run --rm -v "$PWD/../reef-perf-dse/reef-perf":/rp -w /rp <image> \
     bash -c 'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release &&
              cmake --build build -j 8 --target reef_perf'
   ```
   (`reef-perf/ext/` needs its submodules: map, spike, yaml-cpp.)
2. `export REEF_PERF_DIR=<that checkout>/reef-perf`, and
   `REEF_PERF_IMAGE=<image>` if it isn't `joshv-reef:latest`. To run the
   binary without Docker, set `REEF_PERF_NATIVE=1`.

run.py warns if `REEF_PERF_DIR` is at another commit: the timing model
changes between commits, so the baselines in `manifest.json` would not apply.

## Workloads

| Workload | ELF | What it runs |
|---|---|---|
| `decode` | `decode_p200.elf` | One decode step at position 200 (200 positions already in the KV cache) |
| `prefill` | `prefill_16.elf` | A 16-token prompt, then `lm_head` on the last token |

## Parameters

Hardware parameters change reef-perf only; the same ELF runs under all of
them. `params.json` lists them with their reef-perf paths and M3 defaults:
the flash and PSRAM links, LSU costs and queues, DTCM port and DMA, vector
unit counts and pipeline widths, the matrix array size and latencies, and the
scalar core. Any other reef-perf parameter works by its full path
(`--set top.memory.params.dtcm_latency=2`).

`vec_scale=N` scales the vector engine as a whole: ALUs, multipliers, permute
units, their reservation stations, decode, dispatch, uop queue, ROB and
retire. Scaling the units alone leaves them idle behind 3-uop dispatch.

Two parameters need different firmware, and run.py picks it:

| Parameter | Firmware | What changes |
|---|---|---|
| `dtcm_kb` 32-63 | `baseline` | 32 KB DTCM, prefill in 8-token blocks |
| `dtcm_kb` >= 64 | `dtcm64` | Prefill in 16-token blocks: all 16 tile rows, weights read once per 16 tokens. reef-perf runs with `--highmem` (DTCM at 0x100000) |
| `matrix=off` | `vector_only` | Not built yet |

run.py checks every value against the config reef-perf reports it used and
stops on an unknown name.

## Reading the results

- **cycles / vs M3**: per kernel, from the firmware's `mcycle` reads after
  each kernel (`small_kernels/main.cc`). The ROI excludes boot.
- **floor**: the largest of flash bytes / flash bandwidth, PSRAM bytes / PSRAM
  bandwidth and MACs / matrix peak (rows x cols x 4) for that kernel. A kernel
  near its floor (under 1.25x) is limited by that hardware. A kernel far above
  it is limited by the core: operand loads, int4 unpacking or instruction
  overheads. Check the busy units for which one.
- **busy**: busy cycles / (units x cycles) over the whole run after boot, so
  slightly diluted by start-up. `vec_alu` is the vector ALU pool (the JSON has
  no separate scalar ALU entry).

## What the ELFs assume

- Flash at 0x20000000, PSRAM (KV cache) at 0x24000000, VLEN 128. Moving
  `ext_ram_base` or changing VLEN needs new firmware.
- The 16-head split is an assumption; the sweep table gives no head count.
- reef-perf gives timing only. The requantization scales and the GeLU table
  are placeholders, so the firmware's outputs are not meaningful.

## Rebuilding

`build_elfs.sh` rebuilds every variant from `coral/small_kernels`, measures
each at the M3 target and writes the results into `manifest.json`
(`baselines`, with each ELF's SHA-256). Run it after any kernel change and
commit the ELFs with the manifest. It needs the Coral toolchain
(`coral/tools/build.sh`) and `REEF_PERF_DIR`.

| File | Contents |
|---|---|
| `run.py` | The script |
| `params.json` | Short names, reef-perf paths, M3 defaults, the `vec_scale` bundle |
| `manifest.json` | Model, reef-perf commit and configs, variants, workloads, baselines |
| `configs/m3_target.yaml` | Target memory system on top of the reef-perf configs: PSRAM at 1 B/cycle, host boot |
| `elfs/<variant>/*.elf` | Prebuilt firmware |
| `link_dtcm64.ld` | Linker script of the `dtcm64` variant |
| `build_elfs.sh` | Rebuilds the ELFs and the baselines |
