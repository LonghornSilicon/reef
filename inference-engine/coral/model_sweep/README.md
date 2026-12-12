# Model sweep ELFs: other configs, low rank and early exit

Every ELF here is the whole model running one decode step at position 200 in
W4A4KV4 (`coral/small_kernels`), so the cycles compare models on the same
firmware. Shapes are rows of the Nov 22 model sweep table in #inference
(hidden, layers, MLP, vocabulary; all context 256 with alternating global /
local 32 attention). The table has no head counts: these use head dim 16, as
#16 does with 16 heads, except #92, which keeps PR 62's 16 heads.

| ELF | Model | ROI cycles |
|---|---|---:|
| `cfg16_256x6_4k.elf` | #16: 256 hidden, 6 layers, MLP 1024, 4k vocab (the pick) | 4,940,839 |
| `cfg5_256x8_4k.elf` | #5: 256 hidden, 8 layers, MLP 1024, 4k vocab | 6,379,075 |
| `cfg9_256x6_8k.elf` | #9: #16's shape with an 8k vocab | 5,546,280 |
| `cfg71_256x8_8k.elf` | #71: 256 hidden, 8 layers, MLP 1024, 8k vocab | 6,984,516 |
| `cfg83_384x3_8k.elf` | #83: 384 hidden, 3 layers, MLP 1536, 8k vocab | 6,127,698 |
| `cfg92_512x1_8k.elf` | #92: 512 hidden, 1 layer, MLP 2048, 8k vocab | 4,818,155 |
| `cfg16_lowrank64.elf` | #16 with every layer linear low rank, W = U V at rank 64 | 3,446,222 |
| `cfg16_exit3.elf` | #16, token exits after layer 3 | 3,248,148 |
| `cfg16_exit4.elf` | #16, token exits after layer 4 | 3,761,874 |
| `cfg16_exit3_not_taken.elf` | #16, exit head runs after layer 3 but the token goes on | 5,565,550 |
| `cfg16_lowrank64+exit3.elf` | low rank 64 and exit after layer 3 | 2,414,136 |

#92 matches PR 62's 4,818,151 cycles for the same step.

- **Low rank** (`E2E_RANK`): each layer linear (Q, K, V, out, fc1, fc2) is two
  matrices in flash, V [K x 64] then U [64 x N], with the 64-wide result in the
  DTCM in between. The embeddings and lm_head stay full.
- **Early exit** (`E2E_EXIT_LAYER`, `E2E_EXIT_TAKEN` in `main.cc`): an exit
  head (final LayerNorm and the tied lm_head) runs after the given layer. When
  the token exits, each remaining layer still computes K and V from the exit
  hidden state and writes them into its KV cache, so later tokens can attend
  to it. `exit3_not_taken` is the cost of checking without exiting; a real
  decode mixes the two by exit rate.

Quality for low rank and early exit needs training (Part 2 of the plan); these
ELFs give their speed.

Run each ELF with the command in `coral/arch_sweep/README.md`. Rebuild with
`CORAL_TOOLCHAIN=/path/to/toolchain coral/tools/build_sweep.sh models`.
