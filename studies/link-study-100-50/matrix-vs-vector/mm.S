# Matrix engine (Zvt vtmmu): TM tile rows (= M up to 16), RB row blocks (M = 32: 2 x 16),
# 2 accumulators per row block (32 columns). Per 4 K-rows: 4 A loads per row block,
# 4 B loads per accumulator, one vtmm per (row block, accumulator).
    .include "common.inc"
    .section .text.start, "ax"
    .globl _start
_start:
    la   sp, _stack_top
    li   t0, (1 << 9) | (1 << 29)        # vector + matrix state on
    csrs mstatus, t0
    # int32 config, zero the accumulators
    li   t0, (16 << 10) | (1 << 5) | 1
    li   t1, 2 << 3
    .insn r 0x57, 7, 0x42, x0, t0, t1
    li   t0, 16
    .insn r 0x57, 7, 0x44, x0, t0, x0
    .insn r 0x57, 6, 0x21, x0, x0, x30
    .insn r 0x57, 6, 0x21, x8, x0, x30
    .insn r 0x57, 6, 0x21, x16, x0, x30
    .insn r 0x57, 6, 0x21, x24, x0, x30
    # int8 MAC config: TM rows, tk 4, tn 16
    li   t0, (TM << 10) | (4 << 5) | 3
    .insn r 0x57, 7, 0x42, x0, t0, x0
    li   t0, 16
    .insn r 0x57, 7, 0x44, x0, t0, x0
    csrr s11, mcycle                     # ROI start
    li   s0, FLASH                       # next flash chunk
    la   s1, bbuf                        # buffer of chunk i
    la   s2, bbuf + CHUNK                # the other buffer
    la   s3, abuf                        # A window pointer
    la   s4, abuf + AWIN
    li   s5, NCH                         # chunks left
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
1:  mv   a0, s3                          # A rows of this chunk: [64][M]
    mv   a1, s1                          # B rows: [64][32]
    li   a2, 16                          # 16 steps of 4 K-rows
    li   a3, M                           # A row stride
step:
    vle8.v v8, (a0)
    add  a0, a0, a3
    vle8.v v10, (a0)
    add  a0, a0, a3
    vle8.v v12, (a0)
    add  a0, a0, a3
    vle8.v v14, (a0)
    .if RB == 2
    addi t0, a0, 16
    sub  t0, t0, a3
    sub  t0, t0, a3
    sub  t0, t0, a3
    vle8.v v24, (t0)
    add  t0, t0, a3
    vle8.v v26, (t0)
    add  t0, t0, a3
    vle8.v v28, (t0)
    add  t0, t0, a3
    vle8.v v30, (t0)
    .endif
    add  a0, a0, a3
    # accumulator 0: columns 0-15
    mv   t1, a1
    vle8.v v16, (t1)
    addi t1, t1, 32
    vle8.v v18, (t1)
    addi t1, t1, 32
    vle8.v v20, (t1)
    addi t1, t1, 32
    vle8.v v22, (t1)
    .insn r 0x77, 0, 0x79, x0, x16, x8
    .if RB == 2
    .insn r 0x77, 0, 0x79, x16, x16, x24
    .endif
    # accumulator 1: columns 16-31
    addi t1, a1, 16
    vle8.v v16, (t1)
    addi t1, t1, 32
    vle8.v v18, (t1)
    addi t1, t1, 32
    vle8.v v20, (t1)
    addi t1, t1, 32
    vle8.v v22, (t1)
    .insn r 0x77, 0, 0x79, x8, x16, x8
    .if RB == 2
    .insn r 0x77, 0, 0x79, x24, x16, x24
    .endif
    addi a1, a1, 128
    addi a2, a2, -1
    bnez a2, step
    mv   s3, a0                          # next chunk's A, wrapping in the window
    bltu s3, s4, 2f
    la   s3, abuf
2:  mv   t0, s1                          # swap buffers
    mv   s1, s2
    mv   s2, t0
    bnez s5, chunk
    # read one slice of each accumulator back (waits for the array to finish)
    li   t0, (16 << 10) | (1 << 5) | 1
    li   t1, 2 << 3
    .insn r 0x57, 7, 0x42, x0, t0, t1
    li   t0, 16
    .insn r 0x57, 7, 0x44, x0, t0, x0
    li   t2, 0
    .insn r 0x57, 6, 0x21, x4, t2, x31
    li   t2, (4 << 27)
    .insn r 0x57, 6, 0x21, x4, t2, x31
    vmv4r.v v0, v4
    csrr s10, mcycle                     # ROI end
    .word 0x08000073                     # mpause
    .bss
    .align 6
bbuf: .space 2 * CHUNK
abuf: .space AWIN + 64
