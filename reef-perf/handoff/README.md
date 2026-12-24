# Reef handoff results

One lookup table from (hardware configuration, workload ELF) to latency, to go
with the Final Reef Handoff deck.

| File | What |
| --- | --- |
| `reef_handoff_results.xlsx` | Start here. Headline table, all runs, deck checks, workloads, settings |
| `results.csv` | The same rows as the "All results" tab, for scripts |
| `design_space.csv`, `one_setting.csv` | The "Design space" and "One setting" tabs |
| `analysis.py` | Builds those tables |
| `sweeps.py` | Every run: workloads, settings, sweep groups |
| `run_sweep.py`, `build_sims.sh` | Build the simulators and run the sweep |
| `slide_checks.py` | The deck's numbers and the run behind each |
| `elfs/` | The 44 workload ELFs; `sources.json` says where each came from |
| `patches/` | The two simulator patches |

## Trading latency for a simpler design

| Tab | Question it answers |
| --- | --- |
| Start here | What does simplifying one block cost on its own? |
| Design space | What does a combination cost? Every block level crossed with every other |
| One setting | How does latency move across one setting's range? |
| All ELFs | Do the end points behave the same on the other model ELFs? |
| Block levels | What exactly is each level? |

Percentages are latency changes from M3 as built on the same workload and
memory profile. The sheet does not choose a design: filter "Design space" on the
loss you can accept.

"Simpler" here means fewer entries, narrower widths or slower shared units.
Area and timing are not estimated, so two levels cannot be compared by cost.

## Looking something up

In "All results", filter `workload`, then the settings you care about.
`latency_ms` is ROI cycles at 50 MHz. `pct_vs_m3` compares with M3 as built on
the same workload and memory profile. `command` reruns the row from this
directory in a fresh checkout.

## Limits

- These are reef-perf simulator results, not RTL measurements. Area is not
  estimated.
- The simulator has not been checked against RTL for the reduced designs, and
  its pipeline model is coarse. Confirm a chosen point in RTL.
- Removing a whole unit (vector, FPU) needs ELFs compiled without it. The one
  such case here is the matrix engine on the 5.8M model.
- The deck's "LSU 2.5" is not one thing. The `lsu` column names the definition;
  the "Simulators & knobs" tab lists what each changes.
- `lsuv3` rows use a newer commit with other fixes. Compare them with the
  `v2-in-lsuv3-build` rows, not with `base`.
- Matrix array sizes and the native int4 lane change timing only; the firmware
  and functional results are unchanged.
- The deck names Coral arrays by tile size. Its "16x16" is 64 PEs and its
  "8x8" is 32 PEs.
- Some deck numbers do not reproduce (see "Slide check"), and some have no ELF
  or simulator support (see "Not reproduced").

## Running it again

```sh
./build_sims.sh            # needs REEF_PERF_DEPS, default /opt/reef-perf
python3 run_sweep.py       # about 35 minutes on a 256-core machine
uv run --no-project --with openpyxl python make_sheet.py
```

`run_sweep.py` keeps total machine CPU use under 78% by default (`--cpu`) and
skips runs already in `results/`. `--only ID` runs single rows, and
`--verify 0.05` reruns a sample and compares.

`build_sims.sh` exports commits `b9dc6b6`, `06bcf53` and `9915cba` from the
local clone. They are on unmerged branches (`vikshar/*`,
`yuvesh-kernel-integration`), so keep those branches, or tag the commits before
deleting them.
