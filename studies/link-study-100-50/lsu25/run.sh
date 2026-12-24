#!/bin/bash
# run.sh: 7M decode (token 200) and 16-token prefill on four cores, with the runner's default memory
# settings and with the datasheet ones. No simulator or firmware change: same ELFs, settings only.
# DSE: inference-engine/coral/dse of branch inference/dse at 145c11a (PR #64), with REEF_PERF_DIR set
#      as its README says (reef-perf at b9dc6b6).
cd "$(dirname "$0")"; mkdir -p runs; here=$(pwd)
DSE=${DSE:?set DSE to inference-engine/coral/dse}
L=top.core.lsu.params
LSU25="--set lsu_load_cost=1 --set lsu_store_cost=1 --set lsu_switch=0 --set $L.lsu_scalar_occupancy_overhead=1"
ROB16="--set top.core.rob.params.rob_entries=16"
DATASHEET="--set flash_latency=18 --set psram_latency=28 --set psram_burst=372"
for mem in default datasheet; do
  M=""; [ $mem = datasheet ] && M="$DATASHEET"
  (cd "$DSE" && python3 run.py $M --workload all --json "$here/runs/${mem}_today.json" >/dev/null) &
  (cd "$DSE" && python3 run.py $M $ROB16 --workload all --json "$here/runs/${mem}_rob16.json" >/dev/null) &
  (cd "$DSE" && python3 run.py $M $LSU25 --workload all --json "$here/runs/${mem}_lsu25.json" >/dev/null) &
  (cd "$DSE" && python3 run.py $M $LSU25 $ROB16 --workload all --json "$here/runs/${mem}_lsu25_rob16.json" >/dev/null) &
  wait
done
