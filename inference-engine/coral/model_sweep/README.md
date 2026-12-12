# Model sweep ELFs: new shapes, low rank and early exit

Every ELF here is the whole model running one decode step at position 200 in
W4A4KV4 (`coral/small_kernels`), so the cycles compare models on the same
firmware. Compare them against `coral/arch_sweep/baseline.elf`, which is
config #16 (256 hidden, 6 layers, MLP 1024, 4k vocab) at 4,940,839 cycles.

None of these models has been trained yet. Each shape is new (not a row of
the Nov 22 model sweep table) and smaller than config #16 in int4. All use
context 256 with alternating global / local 32 attention and head dim 16.

| ELF | Model | Weights in int4 | ROI cycles | vs #16 |
|---|---|---:|---:|---:|
| `256x6_mlp512.elf` | #16 with MLP 512 | 2.1 MB | 3,926,911 | -21% |
| `256x8_mlp512.elf` | 8 layers, MLP 512 | 2.6 MB | 5,027,171 | +2% |
| `192x8_mlp768.elf` | 192 hidden, 8 layers, 12 heads, MLP 768 | 2.2 MB | 4,165,692 | -16% |
| `256x6_vocab2k.elf` | #16 with a 2k vocab | 2.6 MB | 4,638,658 | -6% |
| `cfg16_lowrank64.elf` | #16 with every layer linear low rank, W = U V at rank 64 | 1.4 MB | 3,446,222 | -30% |
| `cfg16_exit3.elf` | #16, token exits after layer 3 | 2.9 MB | 3,248,148 | -34% |
| `cfg16_exit4.elf` | #16, token exits after layer 4 | 2.9 MB | 3,761,874 | -24% |
| `cfg16_exit3_not_taken.elf` | #16, exit head runs after layer 3 but the token goes on | 2.9 MB | 5,565,550 | +13% |
| `cfg16_lowrank64+exit3.elf` | low rank 64 and exit after layer 3 | 1.4 MB | 2,414,136 | -51% |

Weights in int4 count the layer matrices and the tied embedding at half a byte
per weight (#16 is 2.9 MB).

## Where a decode step goes (config #16, position 200)

| Part | Cycles | Share |
|---|---:|---:|
| Layer linears (Q, K, V, out, fc1, fc2) | 3,218,376 | 65% |
| of which fc1 + fc2 | 2,117,694 | 43% |
| Attention (6 layers x 16 heads) | 849,483 | 17% |
| lm_head | 604,150 | 12% |
| LayerNorms | 267,416 | 5% |

The LSU is busy 51% of the step, the flash link 34% and the matrix array 2%.
Every weight byte costs about 1.33 cycles, most of it unpacking int4 on the
vector unit, so the step is set by weight bytes plus a fixed cost per layer and
head (about 9k cycles per head per layer for attention at position 200). A
smaller model only gets faster if it cuts weight bytes without adding layers
or heads: `192x8_mlp768` has 25% fewer weights than #16 but is only 16%
faster, because its 8 layers x 12 heads cost as much attention as #16.

- **Low rank** (`E2E_RANK`): each layer linear (Q, K, V, out, fc1, fc2) is two
  matrices in flash, V [K x 64] then U [64 x N], with the 64-wide result in the
  DTCM in between. The embeddings and lm_head stay full.
- **Early exit** (`E2E_EXIT_LAYER`, `E2E_EXIT_TAKEN` in `main.cc`): an exit
  head (final LayerNorm and the tied lm_head) runs after the given layer. When
  the token exits, each remaining layer still computes K and V from the exit
  hidden state and writes them into its KV cache, so later tokens can attend
  to it. `exit3_not_taken` is the cost of checking without exiting; a real
  decode mixes the two by exit rate.

Run each ELF with the command in `coral/arch_sweep/README.md`. Rebuild with
`CORAL_TOOLCHAIN=/path/to/toolchain coral/tools/build_sweep.sh models`.
