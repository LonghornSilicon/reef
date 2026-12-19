#!/bin/bash
# run.sh <fw> <pos> <core> <channels>: one 7M decode step into runs/<fw>_p<pos>_<core>_ch<channels>.json
# fw: flash (flash only), dual (336 B of each 1 KB chunk from PSRAM), dual256 / dual304 / dual368 (other splits).
# SIM: a reef-perf tree built from vikshar/dma-in-flight (06bcf53) + ../patches/sim/sim10.patch.
# Fixed: M3 + VME configs, flash 2 B/cycle (100 MB/s) with an 18-cycle first byte, PSRAM 1 B/cycle (50 MB/s) with a
# 28-cycle first byte and 372 B bursts, 32 MB of PSRAM. All jobs: xargs -P 8 -L 1 ./run.sh < jobs.txt
cd "$(dirname "$0")"; mkdir -p runs
SIM=${SIM:-reef-perf}; C=$SIM/configs; fw=$1; pos=$2; core=$3; ch=$4
M="-p top.memory.params"; L="-p top.core.lsu.params"; R="-p top.core.rob.params.rob_entries"
LSU25="$L.lsu_vector_load_reg_overhead 1 $L.lsu_vector_store_reg_overhead 1 $L.lsu_vector_switch_cycles 0 $L.lsu_scalar_occupancy_overhead 1"
case $core in
  today)       X="" ;;
  lsu25)       X="$LSU25" ;;
  lsu25_rob16) X="$LSU25 $R 16" ;;
  v3_rob16)    X="$L.lsu_vector_load_reg_overhead 0 $L.lsu_vector_store_reg_overhead 0 $L.lsu_vector_switch_cycles 2 $R 16" ;;
  ideal_rob64) X="$L.lsu_vector_load_reg_overhead 0 $L.lsu_vector_store_reg_overhead 0 $L.lsu_vector_switch_cycles 0 $L.lsu_scalar_occupancy_overhead 0 $L.lsu_scalar_latency_overhead 0 $L.lsu_queue_entries 64 $R 64" ;;
esac
tag=${fw}_p${pos}_${core}_ch$ch
$SIM/build/bin/reef_perf --elf elfs/${fw}_p$pos.elf -c $C/machines/m3.yaml -c $C/machines/m3_vme.yaml -c $C/matrix/coral_vme.yaml \
  -c $C/memory/xspi_dtr.yaml -c $C/memory/psram_kv.yaml $M.host_boot true \
  $M.ext_mem_bytes_per_cycle 2 $M.ext_mem_latency 18 $M.ext_ram_latency 28 $M.ext_ram_max_burst_bytes 372 $M.ext_ram_bytes_per_cycle 1 \
  $M.ext_ram_mb 32 $M.dma_channels $ch $X --ext-mem-mb 160 --json runs/$tag.json > runs/$tag.log 2>&1
echo "rc=$?" >> runs/$tag.log
