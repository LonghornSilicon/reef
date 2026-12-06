# Vector unit: two A rows per pass over a chunk (M = 1: one row), 32 columns at
# e32 LMUL 8 (v0, v8). Per 4 K-rows: one lw per row (4 int8 A values, extracted
# with shifts), 4 B row loads (vle8, 32 B), 4 vsext.vf2 to e16, vwmacc.vx per row.
# Software-pipelined: the next 4 B rows load before this group's MACs.
    .include "common.inc"
    .section .text.start, "ax"
    .globl _start
_start:
    la   sp, _stack_top
    li   t0, 1 << 9
    csrs mstatus, t0
    li   t0, 32
    vsetvli x0, t0, e16, m4, ta, ma
    vmv.v.i v0, 0                        # (zeroes e16 m4 views; the e32 m8 accumulators
    vmv.v.i v4, 0                        #  v0-v7 and v8-v15 start at zero)
    vmv.v.i v8, 0
    vmv.v.i v12, 0
    csrr s11, mcycle
    li   s0, FLASH
    la   s1, bbuf
    la   s2, bbuf + CHUNK
    la   s3, abuf
    la   s4, abuf + AWIN
    li   s5, NCH
    DMA_GO s0, s1
    li   t0, CHUNK
    add  s0, s0, t0
chunk:
    DMA_WAIT
    addi s5, s5, -1
    beqz s5, 1f
    DMA_GO s0, s2
    li   t0, CHUNK
    add  s0, s0, t0
1:  li   s6, PASSES                      # row pairs
    mv   s7, s3                          # A rows of this chunk: [M][64]
pass:
    mv   a1, s1                          # B rows [64][32]
    li   a2, 16                          # groups of 4 K-rows
    mv   a4, s7                          # row r
    addi a5, s7, 64                      # row r + 1
    vle8.v v16, (a1)                     # prologue: first group's B rows
    addi t0, a1, 32
    vle8.v v18, (t0)
    addi t0, a1, 64
    vle8.v v20, (t0)
    addi t0, a1, 96
    vle8.v v22, (t0)
grp:
    vsext.vf2 v24, v16
    vsext.vf2 v28, v18
    addi a1, a1, 128
    addi t0, a2, -1
    beqz t0, 3f                          # last group: nothing to prefetch
    vle8.v v16, (a1)
    addi t0, a1, 32
    vle8.v v18, (t0)
3:  lw   t1, 0(a4)
    slli t2, t1, 24
    srai t2, t2, 24
    slli t3, t1, 16
    srai t3, t3, 24
    vwmacc.vx v0, t2, v24
    .if ROWS == 2
    lw   t4, 0(a5)
    slli a6, t4, 24
    srai a6, a6, 24
    slli a7, t4, 16
    srai a7, a7, 24
    vwmacc.vx v8, a6, v24
    .endif
    vwmacc.vx v0, t3, v28
    .if ROWS == 2
    vwmacc.vx v8, a7, v28
    .endif
    vsext.vf2 v24, v20
    vsext.vf2 v28, v22
    addi t0, a2, -1
    beqz t0, 4f
    addi t0, a1, 64
    vle8.v v20, (t0)
    addi t0, a1, 96
    vle8.v v22, (t0)
4:  slli t2, t1, 8
    srai t2, t2, 24
    srai t3, t1, 24
    vwmacc.vx v0, t2, v24
    .if ROWS == 2
    slli a6, t4, 8
    srai a6, a6, 24
    srai a7, t4, 24
    vwmacc.vx v8, a6, v24
    .endif
    vwmacc.vx v0, t3, v28
    .if ROWS == 2
    vwmacc.vx v8, a7, v28
    .endif
    addi a4, a4, 4
    addi a5, a5, 4
    addi a2, a2, -1
    bnez a2, grp
    addi s7, s7, 64 * ROWS               # next row pair
    addi s6, s6, -1
    bnez s6, pass
    li   t0, 64 * M                      # next chunk's A, wrapping in the window
    add  s3, s3, t0
    bltu s3, s4, 2f
    la   s3, abuf
2:  mv   t0, s1
    mv   s1, s2
    mv   s2, t0
    bnez s5, chunk
    vmv4r.v v20, v0                      # wait for the last MACs
    vmv4r.v v20, v8
    csrr s10, mcycle
    .word 0x08000073
    .bss
    .align 6
bbuf: .space 2 * CHUNK
abuf: .space AWIN + 64
