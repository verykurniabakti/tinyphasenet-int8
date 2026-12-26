/* MAC benchmark for Cortex-M3 (STM32F103) in Renode. No libc. KERNEL: 0=Float32 (soft-float), 1=16x8 (int16 x int8), 2=INT8; L elements per row, REP pengulangan. */
#ifndef KERNEL
#define KERNEL 0
#endif
#ifndef REP
#define REP 0
#endif
#define L 256
extern unsigned _estack;
void reset(void);
#ifdef __riscv
__attribute__((naked, section(".vectors"), used)) void _start(void) { __asm volatile("la sp, _estack\n j reset"); }   /* RISC-V: stack of the lompat ke reset */
#else
__attribute__((section(".vectors"), used)) unsigned vec[] = { (unsigned)&_estack, (unsigned)reset };
#endif
static float xf[L], wf[L]; static short x16[L]; static signed char w8[L], x8[L];
volatile float sf; volatile int si;
void reset(void) {
#ifdef __ARM_FP
  *(volatile unsigned *)0xE000ED88 |= (0xFu << 20); __asm volatile("dsb\n isb");   /* enable the FPU (CPACR) */
#endif
  for (int i = 0; i < L; i++) { xf[i] = 0.01f * i; wf[i] = 0.5f; x16[i] = i; w8[i] = (signed char)(i & 63); x8[i] = (signed char)(i & 31); }
#if KERNEL == 0
  float a = 0; for (int r = 0; r < REP; r++) for (int i = 0; i < L; i++) a += xf[i] * wf[i]; sf = a;
#elif KERNEL == 1
  int a = 0; for (int r = 0; r < REP; r++) for (int i = 0; i < L; i++) a += (int)x16[i] * (int)w8[i]; si = a;
#else
  int a = 0; for (int r = 0; r < REP; r++) for (int i = 0; i < L; i++) a += (int)x8[i] * (int)w8[i]; si = a;
#endif
  for (;;) __asm volatile("wfi");
}
