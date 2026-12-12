#!/usr/bin/env bash
# Builds the kernel ELFs that the architecture team sweeps across hardware
# configs, for config #16 by default (256 hidden, 6 layers, 4k vocab), in int8
# (coral/kernels, W8A8KV8) and int4 (coral/small_kernels, W4A4KV4).
#
#   coral/tools/build_sweep.sh [OUT]          default OUT: build/sweep
#   SWEEP_SHAPE="" coral/tools/build_sweep.sh # config #92 (512 hidden, 1 layer, 8k vocab)
#
# Each variant lands in OUT/<precision>_<variant>/ with the usual build.sh
# outputs (one ELF per kernel plus e2e.elf). See coral/sweep/README.md for
# which ELF answers which question.
set -euo pipefail

engine="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$engine"
out="${1:-build/sweep}"
read -r -a shape <<< "${SWEEP_SHAPE--DE2E_HIDDEN=256 -DE2E_LAYERS=6 -DE2E_VOCAB=4096}"

# Variant name, then build.sh compiler flags.
variants=(
    "pos32_global   -DE2E_TOKENS=1 -DE2E_START_POS=31  -DE2E_LAYER=0 -DE2E_NEW_TOKENS=1"
    "pos255_global  -DE2E_TOKENS=1 -DE2E_START_POS=254 -DE2E_LAYER=0 -DE2E_NEW_TOKENS=1"
    "pos255_local   -DE2E_TOKENS=1 -DE2E_START_POS=254 -DE2E_LAYER=1 -DE2E_NEW_TOKENS=1"
    "dec200         -DE2E_TOKENS=1 -DE2E_START_POS=200 -DE2E_NEW_TOKENS=1"
)

for precision in i8 i4; do
    if [[ $precision == i8 ]]; then
        src=coral/kernels
        extra=(-DE2E_MAX_CONTEXT=256)   # int8 kernels default to 2064
    else
        src=coral/small_kernels
        extra=()
    fi
    for v in "${variants[@]}"; do
        read -r -a parts <<< "$v"
        name="${precision}_${parts[0]}"
        echo "== $name"
        E2E_SRC="$src" E2E_OUT="$out/$name" coral/tools/build.sh \
            "${shape[@]}" "${extra[@]}" "${parts[@]:1}"
    done
done
