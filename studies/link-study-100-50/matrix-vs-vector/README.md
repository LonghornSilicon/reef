# Matrix engine vs iso-area vector units

Microbenchmark: C[M x 32] += A[M x 4096] x B[4096 x 32], int8. B (the weights)
streams from XSPI flash at 100 MB/s (2 B/cycle, 18-cycle first byte) in 2 KB
chunks into two DTCM buffers on the base DMA (wait for chunk i, start chunk
i+1, compute chunk i, as the end-to-end firmware does); A sits in the DTCM.
M is the number of rows that share each weight: 1 is decode at batch 1.

- `mm.S`: the 32-PE Coral matrix array (Zvt vtmmu, 2 accumulators of 16
  columns per 16-row block; 4 A and 4 B vector loads per accumulator step).
- `vv.S`: the vector unit, two rows per pass at e32 LMUL 8 (vle8 + vsext.vf2
  per B row, one lw per row per 4 K-rows with shift extraction, vwmacc.vx),
  software-pipelined.
- Vector x n (iso-area: 3 or 7 extra vector units) scales the pools and the
  backend widths and queues by n (`run.sh`).
- Designs, all with the normal (non-ideal) LSUs, plus one reference:

  | Design | Core |
  | --- | --- |
  | `m3` | M3 as built: ROB 8, M3 LSU |
  | `m3rob` | M3 LSU, ROB 64 |
  | `coral` | Coral core: ROB 16, upstream LsuV3 (step 3.3) |
  | `coralrob` | LsuV3, ROB 64 |
  | `ideal` | Reference only: ROB 64, LSU with no overheads, queue 64 |

## Results (MACs per cycle; flash limit = 2 x M)

Batch 1 (M = 1):

| Design | Matrix | Vector x1 | Vector x4 | Vector x8 |
| --- | --- | --- | --- | --- |
| M3 as built | 1.59 (flash 81% busy) | 1.64 (84%) | 1.81 (92%) | 1.81 (92%) |
| M3 LSU + ROB 64 | 1.88 (96%) | 1.74 (89%) | 1.88 (96%) | 1.88 (96%) |
| Coral core | 1.89 (96%) | 1.88 (96%) | 1.89 (96%) | 1.89 (96%) |
| LsuV3 + ROB 64 | 1.89 (96%) | 1.89 (96%) | 1.89 (96%) | 1.89 (96%) |
| Ideal (reference) | 1.91 (97%) | 1.90 (97%) | 1.90 (97%) | 1.90 (97%) |

M = 32:

| Design | Matrix | Vector x1 | Vector x4 | Vector x8 |
| --- | --- | --- | --- | --- |
| M3 as built | 31.9 | 2.7 | 3.1 | 3.1 |
| M3 LSU + ROB 64 | 49.7 | 3.1 | 3.7 | 3.8 |
| Coral core | 54.2 | 4.1 | 5.1 | 5.1 |
| LsuV3 + ROB 64 | 60.4 | 4.1 | 5.3 | 5.4 |
| Ideal (reference) | 60.8 | 5.0 | 7.1 | 7.3 |

All M in `results.json` (MACs/cycle, flash busy %, LSU busy %) and
`mb_iso_normal.png`.

- **Batch 1: matrix and vector tie.** Both wait on flash (about 1.9 MACs per
  cycle, flash 96% busy) on any core better than M3 as built. On M3 as built
  the vector unit is ahead (1.81 against 1.59): the matrix path issues more
  loads per byte and M3 cannot keep the flash busy (81%; matrix ROB full).
- **With reuse the matrix array wins about 10x** (M = 32: 54 against 5.1 on
  the Coral core) and follows the flash limit up to M = 16.
- **Vector x8 = x4.** From x1 to x4 gains about 25% at M >= 4; x8 adds
  nothing. The core cannot feed more units: 33 to 36% of dispatch slots wait
  on a load's result (scalar A load, shift, vwmacc) and the vector ROB is full
  21 to 28% of the time.
- The real decode at batch 1 (`../runs/mb_p199` 701 ms matrix firmware,
  `../runs/vb_p199` 879 ms vector-only firmware, M3 as built) differs by 25%
  where this benchmark ties: the vector-only firmware's linear kernel reloads
  and stores its accumulators; a register-accumulating vector kernel should
  close most of it.

## Reproducing

```bash
bash build.sh                                   # needs binutils-riscv64-linux-gnu
xargs -P 4 -L 1 env SIM=<reef-perf tree> bash run.sh < jobs.txt
python3 results.py && python3 plot_iso.py
```

`run.sh` needs a reef-perf built from `vikshar/dma-in-flight` (06bcf53) with
`../patches/sim/sim10.patch`. `results.py` turns `runs/*.json` into `results.json`
(MACs = M x 4096 x 32 over the ROI between the two mcycle reads).
