# Shared by mm.S and vv.S: C[M x 32] += A[M x K] * B[K x 32], int8, K = NCH * 64.
# B (the weights) streams from flash (0x20000000) in 2 KB chunks of 64 K-rows x 32 B
# into two DTCM buffers: wait for chunk i, start chunk i+1, compute chunk i
# (the firmware's pattern on the base DMA). A sits in an 8 KB DTCM window.
    .equ NCH, 64
    .equ CHUNK, 2048
    .equ FLASH, 0x20000000
    .equ DMA, 0x40000000
    .equ AWIN, 8192
    .macro DMA_GO src, dst          # t5/t6 scratch
    li   t5, DMA
    sw   \src, 0(t5)
    sw   \dst, 4(t5)
    li   t6, CHUNK
    sw   t6, 8(t5)
    li   t6, 1
    sw   t6, 12(t5)
    .endm
    .macro DMA_WAIT
    li   t5, DMA
    lw   t6, 16(t5)
    .endm
