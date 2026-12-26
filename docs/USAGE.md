# User guide

What each script reads, what it writes, which options it has and what you should see. For installation and the short reproduction recipe see
the [README](../README.md); for worked examples see [TUTORIAL.md](TUTORIAL.md).

## Conventions

- **Run from the repository root.** Scripts that import the shared modules need `scripts/core` on the path:
  `PYTHONPATH=scripts/core python3 scripts/<folder>/<script>.py [options]`.
- **Datasets** are not distributed. Point the scripts to your copies with the environment variables read by `scripts/core/config.py`:
  `STEAD_CSV`, `STEAD_HDF5`, `INSTANCE_EQ_CSV`, `INSTANCE_EQ_HDF5`, `INSTANCE_NOISE_CSV`, `INSTANCE_NOISE_HDF5` and `ETHZ_DIR`
  (defaults: `data_external/...`).
- **Seeds** are 42, 43 and 44 (and 42-51 for the final recipe). Differences between formats are always paired by seed.
- **Outputs** go to `results/final/` (JSON), `models/` (TensorFlow Lite files) or `_out/` (temporary summaries, ignored by git).
- **Formats** are named by the bits of weights/activations: Float32 (32/32), 16x8 = 8/16 (8-bit weights, 16-bit activations), INT8 = 8/8, and the
  4-bit variants W4A16 and W4A8 (accuracy emulation only).
- **Language of the device logs.** The shipped raw logs in `firmware/results_hw/` are kept as recorded, with report labels in Indonesian:
  `Latensi Invoke` = Invoke latency, `Tensor Arena Digunakan` = tensor arena used, `Daya Idle` = idle power, `Energi per Inferensi` = energy per
  inference, `Energi Bersih di atas Idle` = net energy above idle, `Kesesuaian Keputusan` = decision agreement. The current firmware prints the English
  labels, and the summary scripts read both.

## 1. Smoke test (no dataset)

`python3 tests/smoke_test_synthetic.py [--models-dir models] [--seed-tag seed42]`

- **Reads:** every `.tflite` file of seed 42 under `models/`.
- **Does:** builds a synthetic 30.72 s window (3072 samples at 100 Hz, noise plus a P and an S wavelet), z-scores it, quantizes it with the input
  scale and zero point of the model, runs the TensorFlow Lite interpreter twice.
- **Expected:** one line per model starting with `ok` (or `FAIL`) with the input type, the largest deviation of the output sum from one and the position of the peak of each output, then
  `N of N models passed`; exit status 0. A model passes if the output has shape `(1, 3072, 3)` (probabilities of P, S and noise), is finite, sums to about one per
  sample and is identical on the second run. It checks that the models load and run, not their accuracy.
- **Needs:** `numpy` and `tflite_runtime` or `tensorflow`.

## 2. Device summaries from the raw logs

`python3 scripts/analysis/summarize_device_logs.py [--out DIR] [--check]`

- **Reads:** the session logs in `firmware/results_hw/` (serial output of the board: 100 STEAD windows, INA219 energy).
- **Writes:** `hw_3seed.json`, `hw_standard_3seed.json`, `hw_standard_quant_3seed.json` to `--out` (default `_out/device_summary`): latency, energy, tensor arena
  and on-board F1-score per seed, `mean` and sample standard deviation `sd` over the seeds, and the ratios between standard and separable models.
- **`--check`:** compares each written file with the one in `results/final/` and prints `IDENTICAL` or `DIFFERENT`. Expected: `IDENTICAL` three times.
- **Needs:** the Python standard library only.

## 3. MACs, FLOPs and parameters

`PYTHONPATH=scripts/core python3 scripts/analysis/202_mac_flops.py` (TensorFlow)

- **Reads:** the four Keras models of seed 42 (`models/ablation_final/`, `models/svariants/`).
- **Writes:** `results/final/mac_flops.json`: parameters, MACs of the TensorFlow Lite graph (transposed convolution counted explicitly), FLOPs (2 x MACs), the
  breakdown per operator and two cross-checks.
- **Expected:** four lines `<channels> <type> params ... MAC TFLite ...` and the standard/separable ratios (parameters 2.44 and 2.47, MACs 1.87 and 3.15).

## 4. Latency and energy simulation

208, 209, 195 and 202 run on a computer and read the shipped files only; run 202 and 208 before 209. 211 and 212 need external tools.

| Script | Reads | Writes | What it does |
|---|---|---|---|
| `scripts/simulation/208_energy_model.py` | `hw_3seed.json`, `hw_standard_3seed.json`, `transpose_kernel_esp32.json` | `energy_model.json` | Effective board power during inference (energy / latency) and a leave-one-configuration-out error of two energy models (expected MAPE about 1.2% and 1.1%) |
| `scripts/simulation/209_mcu_cost_simulation.py` | `mac_flops.json`, `operator_profile_16x8.json`, `operator_profile_esp32.json`, `energy_model.json`, `hw_3seed.json` | `mcu_cost_simulation.json` | Latency and energy per window on the microcontrollers: assumed notebook constants (Float32), a calibration from one model family to the other on the ESP32-S3, and a back-test against the measurements |
| `scripts/simulation/195_tflm_planner_simulation.py` | the four Keras models (converted to Float32 TensorFlow Lite graphs), `hw_3seed.json`, `hw_standard_3seed.json` | `tflm_planner_simulation.json` | Simulates the TensorFlow Lite Micro memory planner to explain the measured tensor arena sizes |
| `scripts/simulation/211_renode_stm32.py`, `212_xtensa_instructions.py` | Renode 1.17.0 and a cross compiler (211); the compiled code of the kernel (212) | `renode_stm32.json`, `xtensa_instructions.json` | Instructions per MAC (instruction counts, not cycles). They need the simulator and toolchains, so they are not re-run here; their outputs are shipped |

The simulated latency is not a measurement. In 209 every row carries a `source` field (`assumed` or `calibrated (rate of the other family)`) so that they cannot be mixed up with measurements.

Reproducibility: 195, 202 and 208 reproduce the shipped JSON files byte for byte. 209 does so with NumPy 2.5; with NumPy 1.26.4 the last digit of some floating-point values
of `mcu_cost_simulation.json` differs (relative difference below 1e-15).

## 5. Accuracy, quantization and picking (need the datasets)

`scripts/pipeline/` holds the steps in numerical order. The main ones:

| Script | Reads | Writes | Options |
|---|---|---|---|
| `01_prepare_data.py` | STEAD and INSTANCE | `data/stead_z.npy`, `data/stead_meta.csv`, `data/instance_z.npy`, `data/instance_meta.csv` | none. Evaluation windows are drawn once here and then locked |
| `02_train.py` | `data/` | a trained Keras model in `models/` | seed and recipe constants in `scripts/core/config.py` |
| `03_convert_int8.py` | the trained model | `models/tinyphasenet_int8.tflite`, `models/tinyphasenet_16x8.tflite` | calibration with 300 random training windows |
| `04_evaluate.py` | models and `data/` | `results/metrics.json` (as shipped) | window-level metrics (precision, recall, F1, FPR); the threshold is chosen on the STEAD validation split and then fixed for all test sets |
| `87_quantize_16x8_final.py`, `89_train_ablation_final.py`, `90_eval_ablation_final.py` | | the final models and their evaluation | `[seeds]` or `<variant> <seed>`; one group per process to save memory |
| `159_quantization_spectrum_3seed.py`, `161_w4a8_perchannel_3seed.py` | | `quantization_spectrum_3seed.json`, `w4a8_perchannel_3seed.json` | `[1ch\|3ch]` |
| `197_picking_formats.py`, `199_ptq_standard.py` | models, datasets | `picking_formats*.json`, `ptq_standard_3seed.json` | `[1ch\|3ch]`, `--limit N` (first N windows per set, quick test that does not write the final result) |
| `150_`, `151_`, `153_` | | `three_stage_comparison.json`, `phasenet_three_channel_chain.json` | `measured` repeats the timing on the local computer |

Expected behaviour: each script prints its progress, ends with `DONE.` (or its final table) and exits with status 0. Training and quantization were checked for presence
and imports only; they were not re-run to confirm bit-identical weights (see README, Known limitations).

## 6. Firmware inputs and device tools

- `10_make_hw_eval_inputs.py`, `88_make_fw_seed_inputs.py`, `163_make_fw_int8_final.py`, `165_make_fw_3ch_int8.py`, `170_make_fw_float32.py`, `191_make_fw_float32_standard.py`, `230_make_fw_standard.py`
  write C headers (model array, 100 STEAD windows as int16, thresholds, Python reference scores) into the include directory given as the first argument,
  and a `fw_input_*.json` with the Python reference. They need STEAD, so the headers are not shipped.
- `firmware/read_serial.py <port> [seconds]` and `firmware/read_until_done.py <port> <file> <seconds>` record the serial output of the board (115200 baud).
- `sh firmware/host_kernel_test/run.sh` builds and runs the equivalence test of the replacement `TRANSPOSE_CONV` kernel against the reference kernel on a computer
  (25,600 cases per format); expected: no mismatching output, see `firmware/host_kernel_test/RESULTS.txt`.

## 7. Summaries of the additional experiments (no dataset)

`python3 scripts/analysis/<script>.py`, run from the repository root; output in `_out/tables/`.

| Script | Reads | Writes |
|---|---|---|
| `264_table_remedies_8x8.py` | `quantization_study/results/` | F1-score of the 8/8 remedies |
| `266_table_energy_above_idle.py` | `firmware/results_hw/session_*.log` | energy above idle and preprocessing latency |
| `274_table_xiaonet.py` | `results/xiaonet/`, `firmware/results_hw/session_26dec_xiaonet/` | XiaoNet and the three-channel separable model |
| `275_figure_kernel_ladder.py` (matplotlib) | `results/kernel_ladder.csv` | figure of the kernel versions |

## 8. Result files

`results/final/*.json` are written with two-space (`indent=1`) JSON. Field names are English since v1.0.2 (see `CHANGELOG.md` for the old names).
Common fields: `mean` and `sd` (mean and sample standard deviation over the seeds), `latency_ms`, `energy_mj`, `arena_kb`, `power_mw`, `f1`, `recall`, `fpr`, `thr` (decision threshold),
`source` (origin of a simulated number), `note`, `results`. `supplement/per_seed_results.csv` lists the device measurements of every seed.
