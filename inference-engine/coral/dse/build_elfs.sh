#!/usr/bin/env bash
# Rebuilds every firmware variant x workload listed in manifest.json from the
# kernel sources (coral/small_kernels) into coral/dse/elfs/<variant>/, then
# measures each at the M3 target and writes the baselines into manifest.json.
# Run after any kernel change and commit the ELFs with the manifest.
#
# Needs the Coral toolchain (coral/tools/build.sh: $CORAL_TOOLCHAIN, or
# Docker with the volume $CORAL_VOLUME) and REEF_PERF_DIR (see README.md).
set -euo pipefail

dse="$(cd "$(dirname "$0")" && pwd)"
engine="$(cd "$dse/../.." && pwd)"
cd "$engine"

builds="$(python3 - "$dse/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for vname, v in m["variants"].items():
    for wname, w in m["workloads"].items():
        print("\t".join([vname, w["elf"], v["link"], " ".join(v["flags"] + w["flags"])]))
PY
)"

while IFS=$'\t' read -r variant elf link flags; do
    out="build/dse_elfs/$variant/${elf%.elf}"
    echo "== $variant / $elf ($flags)"
    # shellcheck disable=SC2086
    E2E_SRC=coral/small_kernels E2E_LINK="$link" E2E_OUT="$out" \
        coral/tools/build.sh $flags | grep '^e2e.elf'
    mkdir -p "$dse/elfs/$variant"
    cp "$out/e2e.elf" "$dse/elfs/$variant/$elf"
done <<< "$builds"

python3 "$dse/run.py" --record-baseline --fresh
