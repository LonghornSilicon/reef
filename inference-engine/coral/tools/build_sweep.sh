#!/usr/bin/env bash
# Builds the ELFs in coral/arch_sweep and coral/model_sweep, each in int8
# (coral/kernels, W8A8KV8) and int4 (coral/small_kernels, W4A4KV4).
#
#   coral/tools/build_sweep.sh arch    kernel ELFs for config #16, for the
#                                      architecture team's hardware sweeps
#   coral/tools/build_sweep.sh models  one decode step for each model config
#   coral/tools/build_sweep.sh         both
#
# Builds land in build/sweep/ and the ELFs are copied into the two folders.
set -euo pipefail

engine="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$engine"
what="${1:-all}"
work=build/sweep

# Precision name, kernel directory, extra flags.
precisions=(
    "i8 coral/kernels -DE2E_MAX_CONTEXT=256"
    "i4 coral/small_kernels"
)

build() { # precision out_dir flags...
    local p="$1" out="$2"
    shift 2
    local spec
    local -a parts
    for spec in "${precisions[@]}"; do
        read -r -a parts <<< "$spec"
        [[ ${parts[0]} == "$p" ]] || continue
        E2E_SRC="${parts[1]}" E2E_OUT="$out" coral/tools/build.sh \
            "${parts[@]:2}" "$@" >/dev/null
    done
}

if [[ $what == all || $what == arch ]]; then
    shape=(-DE2E_HIDDEN=256 -DE2E_LAYERS=6 -DE2E_VOCAB=4096)
    one=(-DE2E_TOKENS=1 -DE2E_NEW_TOKENS=1)
    for p in i8 i4; do
        echo "== arch_sweep $p"
        build "$p" "$work/arch/$p/pos32_global" "${shape[@]}" "${one[@]}" \
            -DE2E_START_POS=31 -DE2E_LAYER=0
        build "$p" "$work/arch/$p/pos255_global" "${shape[@]}" "${one[@]}" \
            -DE2E_START_POS=254 -DE2E_LAYER=0
        build "$p" "$work/arch/$p/pos255_local" "${shape[@]}" "${one[@]}" \
            -DE2E_START_POS=254 -DE2E_LAYER=1
        build "$p" "$work/arch/$p/dec200" "${shape[@]}" "${one[@]}" \
            -DE2E_START_POS=200
        dst=coral/arch_sweep/$p
        mkdir -p "$dst"
        src=$work/arch/$p
        for k in embed layernorm qkv attn_out fc1 fc2 lm_head; do
            cp "$src/pos32_global/$k.elf" "$dst/$k.elf"
        done
        for v in pos32_global pos255_global pos255_local; do
            cp "$src/$v/attention.elf" "$dst/attention_$v.elf"
        done
        cp "$src/dec200/e2e.elf" "$dst/decode_step_pos200.elf"
    done
fi

if [[ $what == all || $what == models ]]; then
    # Name, then shape flags. Head dim stays 16 or more for the int4 tiles.
    models=(
        "cfg16_256x6     -DE2E_HIDDEN=256 -DE2E_LAYERS=6  -DE2E_VOCAB=4096 -DE2E_HEADS=16"
        "deep_192x8      -DE2E_HIDDEN=192 -DE2E_LAYERS=8  -DE2E_VOCAB=4096 -DE2E_HEADS=12"
        "deep_128x10     -DE2E_HIDDEN=128 -DE2E_LAYERS=10 -DE2E_VOCAB=4096 -DE2E_HEADS=8"
        "cfg92_512x1     -DE2E_HIDDEN=512 -DE2E_LAYERS=1  -DE2E_VOCAB=8192 -DE2E_HEADS=16"
    )
    for p in i8 i4; do
        dst=coral/model_sweep/$p
        mkdir -p "$dst"
        for m in "${models[@]}"; do
            read -r -a parts <<< "$m"
            echo "== model_sweep $p ${parts[0]}"
            out="$work/models/$p/${parts[0]}"
            build "$p" "$out" "${parts[@]:1}" -DE2E_TOKENS=1 \
                -DE2E_START_POS=200 -DE2E_NEW_TOKENS=1
            cp "$out/e2e.elf" "$dst/${parts[0]}_decode_pos200.elf"
        done
    done
fi
