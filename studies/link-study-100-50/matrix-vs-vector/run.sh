#!/bin/bash
# run.sh <tag> <elf> <design> <vx>: one run into runs/<tag>.json
# SIM: a reef-perf tree built from vikshar/dma-in-flight (06bcf53) + ../patches/sim/sim10.patch.
# Fixed: M3 + VME configs, Coral matrix 32 PEs (8x4), weights from XSPI flash at 2 B/cycle (100 MB/s), 18-cycle first byte.
cd "$(dirname "$0")"; mkdir -p runs
SIM=${SIM:-reef-perf}; C=$SIM/configs; tag=$1; elf=$2; design=$3; vx=$4
L="-p top.core.lsu.params"
case $design in
  m3)       D="" ;;
  m3rob)    D="-p top.core.rob.params.rob_entries 64" ;;
  coral)    D="-p top.core.rob.params.rob_entries 16 $L.lsu_vector_load_reg_overhead 0 $L.lsu_vector_store_reg_overhead 0 $L.lsu_vector_switch_cycles 2" ;;
  coralrob) D="-p top.core.rob.params.rob_entries 64 $L.lsu_vector_load_reg_overhead 0 $L.lsu_vector_store_reg_overhead 0 $L.lsu_vector_switch_cycles 2" ;;
  ideal)    D="-p top.core.rob.params.rob_entries 64 $L.lsu_vector_load_reg_overhead 0 $L.lsu_vector_store_reg_overhead 0 $L.lsu_vector_switch_cycles 0 $L.lsu_scalar_latency_overhead 0 $L.lsu_scalar_occupancy_overhead 0 $L.lsu_queue_entries 64" ;;
esac
V=""
if [ "$vx" -gt 1 ]; then n=$vx; P="-p top.vector.params"
  V="$P.vec_pool_counts [$((2*n)),$((2*n)),$n,$n,$((2*n)),$n,$n] $P.vec_station_entries [$((8*n)),$((8*n)),$((4*n)),$((8*n)),$((4*n))] $P.vec_rob_entries $((8*n)) $P.vec_retire_width $((4*n)) $P.vec_dispatch_width $((3*n)) $P.vec_uop_queue_entries $((16*n)) $P.vec_de2_uop_width $((6*n)) $P.vec_de1_width $((2*n)) $P.vec_de2_width $((2*n)) $P.vec_queue_entries $((8*n)) $P.vec_legal_queue_entries $((8*n))"
fi
$SIM/build/bin/reef_perf --elf elfs/$elf.elf \
  -c $C/machines/m3.yaml -c $C/machines/m3_vme.yaml -c $C/matrix/coral_vme.yaml -c $C/memory/xspi_str.yaml \
  -p top.matrix.params.mtx_pe_rows 8 -p top.matrix.params.mtx_pe_cols 4 \
  -p top.memory.params.ext_mem_bytes_per_cycle 2 \
  $D $V --ext-mem-mb 16 --json runs/$tag.json > runs/$tag.log 2>&1
echo "rc=$?" > runs/$tag.done
