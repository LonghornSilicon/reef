#!/usr/bin/env bash
# Builds the ELFs in coral/arch_sweep: config #16 with one hardware change
# each (or a few at once). Every ELF is the whole model (main.cc) running one
# decode step at position 200, from coral/small_kernels (W4A4KV4 unless a flag
# changes it).
#
#   coral/tools/build_sweep.sh
#
# Builds land in build/sweep/ and the ELFs are copied into coral/arch_sweep.
set -euo pipefail

engine="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$engine"
work=build/sweep
decode=(-DE2E_TOKENS=1 -DE2E_START_POS=200 -DE2E_NEW_TOKENS=1)
cfg16=(-DE2E_HIDDEN=256 -DE2E_LAYERS=6 -DE2E_VOCAB=4096)

build() { # dir name flags...
    local dir="$1" name="$2"
    shift 2
    echo "== $dir/$name"
    E2E_SRC=coral/small_kernels E2E_OUT="$work/$dir/$name" \
        coral/tools/build.sh "${decode[@]}" "$@" >/dev/null
    mkdir -p "coral/$dir"
    cp "$work/$dir/$name/e2e.elf" "coral/$dir/$name.elf"
}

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
