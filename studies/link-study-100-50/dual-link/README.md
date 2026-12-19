# Dual-link weights: a third of the weights over the PSRAM link

Every token reads all the weights, and the flash link caps how fast that goes.
The weights never change, so a copy of part of them can sit in spare PSRAM and
stream over the PSRAM link at the same time as the rest streams from flash.

This is the 7M model (config #92, W4A4KV4) decode step on a real two-link
simulation: two links, two DMA channels, and the KV cache still read and
written on the PSRAM link every token.

- Firmware: Joshua Vigel's PR #64 kernels (`inference/dse` at 145c11a,
  `coral/small_kernels`) plus `firmware.patch`. Each 1 KB weight chunk is
  split: the first 688 B come from flash and the last 336 B from the PSRAM
  copy, started together. A group's last chunk (1,280 B with its biases) takes
  368 B from PSRAM. Built with `-DE2E_DUAL_LINK=336 -DE2E_DUAL_LAST=368`.
- Memory: flash 100 MB/s (2 B/cycle, 18-cycle first byte); PSRAM 50 MB/s
  (1 B/cycle, 28-cycle first byte, 372 B bursts), 32 MB.
- Simulator: `vikshar/dma-in-flight` (06bcf53) + `../patches/sim/sim10.patch`,
  with `dma_channels` 2 for dual-link and `ext_ram_mb` 32.
- The ELFs in `elfs/` are clang builds, not Coral GCC, so flash only is 18.5
  tokens/s here against 18.6 for the PR's own ELF.

## Results (decode tokens/s)

![dual-link](duallink.png)

Token 200:

| Core | Flash only | Dual-link | Flash / PSRAM busy, dual-link |
| --- | --- | --- | --- |
| Today's core (M3 LSU, ROB 8) | 18.5 | 17.9 | 47% / 51% |
| LSU 2.5 | 21.6 | 24.5 | 65% / 70% |
| LSU 2.5 + ROB 16 | 22.3 | 28.8 | 76% / 83% |
| LsuV3 + ROB 16 | 22.2 | 28.0 | 74% / 80% |
| Ideal LSU + ROB 64 (reference) | 23.1 | 31.3 | 83% / 90% |

- Today's core is already the limit, so dual-link does not help it; the second
  DMA command per chunk makes it 3% slower.
- It needs two DMA channels. With one, the flash and PSRAM parts of a chunk go
  one after the other: 16.5 tokens/s with LSU 2.5 + ROB 16, 15.7 on today's
  core.
- Weights and KV do not collide: KV moves only during attention, weights only
  during the matmuls.

As the context grows (LSU 2.5 + ROB 16):

| Token | Flash only | Dual-link |
| --- | --- | --- |
| 17 | 23.5 | 30.9 |
| 100 | 23.0 | 30.0 |
| 200 | 22.3 | 28.8 |
| 255 | 22.1 | 28.6 |

Bytes of each 1 KB chunk from PSRAM (token 200):

| From PSRAM | LSU 2.5 | LSU 2.5 + ROB 16 |
| --- | --- | --- |
| 256 B | 24.5 | 27.3 |
| 304 B | 24.5 | 28.5 |
| 336 B | 24.5 | 28.8 |
| 368 B | 24.2 | 27.1 |

## Space taken from the KV cache

A third of the 7M weights is about 1.2 MB of the 32 MB PSRAM. A full 256-token
context is 128 KB of KV, so no context is lost.

## What is left to the memory ceiling

![ladder](ladder.png)

The analytical model's memory-only ceiling for dual-link is 35.6 tokens/s
(1,403K cycles, no compute). The 28.8 run takes 1,736K cycles:

| Where | Cycles |
| --- | --- |
| Weight kernels run at 2.39 B/cycle; the two links deliver 2.81 | about 235K |
| Attention compute on top of the KV load | about 55K |
| 1 KB chunks here, 2 KB in the model | about 33K |
| Embedding and layer norms | about 10K |

The last two rows of the figure are estimates, not simulated: a weight FIFO
into the matrix array would recover the first row (about 33 tokens/s), and
loading KV under the qkv weights would hide most of the KV load (about 35).

## Not covered

- The boot-time copy into PSRAM is not simulated. The runs measure timing; the
  copy's address (16 MB into the PSRAM, mirroring the flash layout) is for the
  simulation only.
- KV loading while weights stream is analytical only.
- Two DMA channels are a simulator assumption, not Reef RTL.

## Files

| Path | What it is |
| --- | --- |
| `firmware.patch` | The change to `coral/small_kernels` (`linear.cc`, `npu.hpp`) |
| `elfs/` | `flash_pN.elf`, `dual_pN.elf` (token N), `dual256/304/368_p200.elf` (other splits) |
| `run.sh`, `jobs.txt` | One run; every run (`SIM=<reef-perf tree> xargs -P 8 -L 1 ./run.sh < jobs.txt`) |
| `runs/` | Simulator output and log of every run |
| `results.py`, `results.json` | Tables above from `runs/` |
| `plot.py`, `ladder.py` | The two figures |
