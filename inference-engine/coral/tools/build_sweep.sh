#!/usr/bin/env bash
# Builds the ELFs in coral/arch_sweep and coral/model_sweep. Every ELF is the
# whole model (main.cc) running one decode step at position 200, from
# coral/small_kernels (W4A4KV4 unless a flag changes it).
#
#   coral/tools/build_sweep.sh arch    config #16 with one hardware change
#                                      each (or a few at once)
#   coral/tools/build_sweep.sh models  other model configs, low rank and
#                                      early exit
#   coral/tools/build_sweep.sh         both
#
# Builds land in build/sweep/ and the ELFs are copied into the two folders.
set -euo pipefail

engine="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$engine"
what="${1:-all}"
work=build/sweep
decode=(-DE2E_TOKENS=1 -DE2E_START_POS=200 -DE2E_NEW_TOKENS=1)
cfg16=(-DE2E_HIDDEN=256 -DE2E_LAYERS=6 -DE2E_MLP=1024 -DE2E_VOCAB=4096
       -DE2E_HEADS=16)

build() { # dir name flags...
    local dir="$1" name="$2"
    shift 2
    echo "== $dir/$name"
    E2E_SRC=coral/small_kernels E2E_OUT="$work/$dir/$name" \
        coral/tools/build.sh "${decode[@]}" "$@" >/dev/null
    mkdir -p "coral/$dir"
    cp "$work/$dir/$name/e2e.elf" "coral/$dir/$name.elf"
}

if [[ $what == all || $what == arch ]]; then
    rm -f coral/arch_sweep/*.elf
    # Name, then the flags it adds to config #16 W4A4KV4.
    arch=(
        "baseline"
        "no_int4                    -DE2E_W8=1 -DE2E_KV8=1"
        "native_int4_lane           -DE2E_W4_NATIVE=1"
        "int8_kv_cache              -DE2E_KV8=1"
        "no_matrix_engine           -DE2E_NO_MATRIX=1"
        "no_dma                     -DE2E_NO_DMA=1"
        "no_matrix_engine+no_dma    -DE2E_NO_MATRIX=1 -DE2E_NO_DMA=1"
        "no_int4+no_matrix_engine   -DE2E_W8=1 -DE2E_KV8=1 -DE2E_NO_MATRIX=1"
        "native_int4_lane+int8_kv_cache -DE2E_W4_NATIVE=1 -DE2E_KV8=1"
    )
    for a in "${arch[@]}"; do
        read -r -a parts <<< "$a"
        build arch_sweep "${parts[0]}" "${cfg16[@]}" "${parts[@]:1}"
    done
fi

if [[ $what == all || $what == models ]]; then
    rm -f coral/model_sweep/*.elf
    # Rows of Richard's Nov 22 sweep table: hidden, layers, MLP, vocab. Head
    # counts are not in the table: head dim 16 as in #16 (16 heads), except
    # #92 (16 heads, head dim 32, as in PR 62).
    models=(
        "cfg16_256x6_4k    ${cfg16[*]}"
        "cfg5_256x8_4k     -DE2E_HIDDEN=256 -DE2E_LAYERS=8 -DE2E_MLP=1024 -DE2E_VOCAB=4096 -DE2E_HEADS=16"
        "cfg9_256x6_8k     -DE2E_HIDDEN=256 -DE2E_LAYERS=6 -DE2E_MLP=1024 -DE2E_VOCAB=8192 -DE2E_HEADS=16"
        "cfg71_256x8_8k    -DE2E_HIDDEN=256 -DE2E_LAYERS=8 -DE2E_MLP=1024 -DE2E_VOCAB=8192 -DE2E_HEADS=16"
        "cfg83_384x3_8k    -DE2E_HIDDEN=384 -DE2E_LAYERS=3 -DE2E_MLP=1536 -DE2E_VOCAB=8192 -DE2E_HEADS=24"
        "cfg92_512x1_8k    -DE2E_HIDDEN=512 -DE2E_LAYERS=1 -DE2E_MLP=2048 -DE2E_VOCAB=8192 -DE2E_HEADS=16"
        "cfg16_lowrank64   ${cfg16[*]} -DE2E_RANK=64"
        "cfg16_exit3       ${cfg16[*]} -DE2E_EXIT_LAYER=3"
        "cfg16_exit4       ${cfg16[*]} -DE2E_EXIT_LAYER=4"
        "cfg16_exit3_not_taken ${cfg16[*]} -DE2E_EXIT_LAYER=3 -DE2E_EXIT_TAKEN=0"
        "cfg16_lowrank64+exit3 ${cfg16[*]} -DE2E_RANK=64 -DE2E_EXIT_LAYER=3"
    )
    for m in "${models[@]}"; do
        read -r -a parts <<< "$m"
        build model_sweep "${parts[0]}" "${parts[@]:1}"
    done
fi
