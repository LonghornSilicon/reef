#!/bin/bash
# Builds the four simulator variants used by the handoff spreadsheet into ./build/<label>.
# Needs the reef-perf dependencies (Sparta, Spike, yaml-cpp) in $REEF_PERF_DEPS, default
# /opt/reef-perf (the team Docker image has them), and these commits in the local clone:
# b9dc6b6 (vikshar/*), 06bcf53 (vikshar/dma-in-flight), 9915cba (yuvesh-kernel-integration).
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
REPO=$(git rev-parse --show-toplevel)
export REEF_PERF_DEPS=${REEF_PERF_DEPS:-/opt/reef-perf}
JOBS=${JOBS:-32}

build() { # label commit [patch]
    local out=$HERE/build/$1
    rm -rf "$out"
    mkdir -p "$out"
    git -C "$REPO" archive "$2" reef-perf | tar -x -C "$out"
    if [ -n "${3:-}" ]; then
        # build/ is git-ignored, so give the export its own repository for git apply.
        git -C "$out" init -q
        git -C "$out" apply --verbose "$HERE/patches/$3" 2>"$out/patch.log"
        grep -q "Applied patch" "$out/patch.log"
        rm -rf "$out/.git"
    fi
    cmake -S "$out/reef-perf" -B "$out/obj" -G Ninja -DCMAKE_BUILD_TYPE=Release >"$out/build.log" 2>&1
    nice cmake --build "$out/obj" -j "$JOBS" --target reef_perf >>"$out/build.log" 2>&1
    echo "built $1 ($2 ${3:-})"
}

build base b9dc6b6
build basefifo b9dc6b6 weight_stream.patch
build duallink 06bcf53 duallink_sim10.patch
build lsuv3 9915cba
