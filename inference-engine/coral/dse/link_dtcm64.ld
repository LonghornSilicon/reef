/* The M3 highmem memory map (reef_perf --highmem: ITCM 0x0, DTCM 0x100000),
 * with the DTCM limited to 64 KB: the dtcm64 firmware variant, which runs
 * prefill in blocks of 16 tokens. reef_perf models a 1 MB DTCM there; this
 * script keeps the program inside the first 64 KB so the variant stands for
 * a 64 KB DTCM. */
OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY {
  ITCM (rx) : ORIGIN = 0x00000000, LENGTH = 8K
  DTCM (rw) : ORIGIN = 0x00100000, LENGTH = 64K
}

SECTIONS {
  .text : {
    KEEP(*(.text.start))
    *(.text*)
  } > ITCM

  .mailbox : { KEEP(*(.mailbox)) } > DTCM
  .rodata  : { *(.rodata*) *(.srodata*) } > DTCM
  .data    : { *(.data*) *(.sdata*) } > DTCM
  .bss : {
    . = ALIGN(4);
    __bss_start = .;
    *(.bss*) *(.sbss*) *(COMMON)
    . = ALIGN(4);
    __bss_end = .;
  } > DTCM

  _stack_top = ORIGIN(DTCM) + LENGTH(DTCM);
  ASSERT(_stack_top - __bss_end >= 1024, "DTCM: less than 1 KB left for the stack")
}
