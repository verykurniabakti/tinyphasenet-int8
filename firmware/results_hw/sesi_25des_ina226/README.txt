Session of 25 December 2026: kernel ladder and unmodified library kernel.
Seed 42, single-channel models, INA226 current sensor (0.1 ohm shunt) in series with the 5 V line, one board session.
Names: <model>_<kernel>.log. Model: sep (separable), std (standard), fp32_1ch (Float32 separable). Kernel: v0 reference path of the corrected copy,
v1 / v2 / v3 steps of the ladder, v3_awal and v3_akhir the replacement kernel at the start and end of the session,
v3_sram the replacement kernel with the arena in SRAM, pustaka the unmodified library kernel (-DTCONV_STOCK).
Values are compared only inside this session; they are not mixed with the INA219 logs of the device table.

How each log was built (seed 42; every run also used PLATFORMIO_BUILD_FLAGS="-DINA226_SENSOR" plus the flags below).
Kernel flags: v0 = -DTCONV_REF; v1 = -DTCONV_VARIANT=1; v2 = -DTCONV_VARIANT=2; v3 = -DTCONV_VARIANT=3; pustaka = -DTCONV_VARIANT=3 -DTCONV_STOCK.
  sep_int8_*      env int8        (separable 8/8)
  sep_16x8_*      env 16x8_psram  (separable 8/16), plus -DARENA_PSRAM; sep_16x8_v3_sram: env 16x8, no extra flag
  std_int8_*      env int8        (standard 8/8; headers from 230_make_fw_standard.py)
  std_16x8_*      env 16x8_psram  (standard 8/16), plus -DARENA_PSRAM; std_16x8_v3_sram: env 16x8
  fp32_1ch_v*     env fp32f_1ch   (separable Float32, corrected kernel); fp32_1ch_pustaka: env fp32_1ch
The session ran on 25 and 26 December 2026. The driver scripts of the session were not preserved; the source changes for the INA226 sensor
and for TCONV_STOCK were restored afterwards from the recorded edits, so the binaries of a rebuild are not byte-identical to the measured ones.

