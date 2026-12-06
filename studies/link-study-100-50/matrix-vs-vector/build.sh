#!/bin/bash
# build.sh: all ELFs into elfs/. mm_M<m>.elf, vv_M<m>.elf for M in 1 2 4 8 16 32.
cd "$(dirname "$0")"; mkdir -p elfs obj
AS="riscv64-linux-gnu-as -march=rv32imf_zicsr_zifencei_zve32f -mabi=ilp32"
LD="riscv64-linux-gnu-ld -m elf32lriscv -T link.ld"
for M in 1 2 4 8 16 32; do
  TM=$(( M < 16 ? M : 16 )); RB=$(( M > 16 ? 2 : 1 ))
  $AS --defsym M=$M --defsym TM=$TM --defsym RB=$RB mm.S -o obj/mm_M$M.o && $LD obj/mm_M$M.o -o elfs/mm_M$M.elf || echo FAIL mm $M
  ROWS=$(( M == 1 ? 1 : 2 )); PASSES=$(( M == 1 ? 1 : M / 2 ))
  $AS --defsym M=$M --defsym ROWS=$ROWS --defsym PASSES=$PASSES vv.S -o obj/vv_M$M.o && $LD obj/vv_M$M.o -o elfs/vv_M$M.elf || echo FAIL vv $M
done
ls elfs
