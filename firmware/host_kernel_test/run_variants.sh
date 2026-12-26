#!/bin/sh
# Builds and runs the test of the kernel variants V1, V2 and V3 on a computer (no board). From this folder: sh run_variants.sh
# M is the esp-tflite-micro source directory (default: managed_components of the firmware build); override with: M=/path sh run_variants.sh
# EXTRA adds compiler flags, for example EXTRA=-DMUTATION for the sensitivity test.
set -e
cd "$(dirname "$0")"
M=${M:-../managed_components/espressif__esp-tflite-micro}
c++ -std=c++17 -O2 -ffp-contract=off -DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON $EXTRA \
  -I$M -I$M/third_party/flatbuffers/include -I$M/third_party/gemmlowp -I$M/third_party/ruy -I$M/third_party/kissfft \
  variants_test.cc $M/tensorflow/lite/kernels/internal/common.cc -o variants_test_bin -Wl,-undefined,dynamic_lookup
./variants_test_bin
