# TinyPhaseNet: code, trained models and ESP32-S3 measurements

Code, trained models, device logs and result files behind the manuscript on a depthwise separable seismic phase picker (TinyPhaseNet) and its
standard-convolution counterpart (PhaseNet), compressed with post-training quantization and measured on an ESP32-S3 microcontroller
(accuracy on STEAD, INSTANCE, ETHZ and TXED; latency and energy on the device and in simulation).

**Documentation:** [docs/USAGE.md](docs/USAGE.md) is the user guide (inputs, outputs, options and expected behaviour of every script) and
[docs/TUTORIAL.md](docs/TUTORIAL.md) walks through the typical use cases (pick P and S on your own trace, recompute the device summaries, re-run the simulations, re-run the accuracy experiments, rebuild the firmware). [CHANGELOG.md](CHANGELOG.md) lists the changes between versions.

## Quick check without any dataset

```
python3 tests/smoke_test_synthetic.py
```

Runs every shipped TensorFlow Lite model of seed 42 (one and three channels; 16x8, INT8 and the 4-bit variants) on a synthetic window of 3072 samples (30.72 s at 100 Hz)
and checks that the output has shape (1, 3072, 3), is finite, sums to about one per sample and is identical on a second run. It needs `numpy` and
`tflite_runtime` or `tensorflow`, and no waveform. It verifies that the models load and run; it does not evaluate accuracy.

## What is here

| Folder | Content |
|---|---|
| `models/` | trained models, seeds 42, 43 and 44: Keras Float32 (`ablation_final/`, `svariants/`) and TensorFlow Lite 16x8 and INT8 (`final_16x8*/`, `quant_spectrum/`, `quant_standard/`); the XiaoNet re-implementation (`xiaonet/`, seed 42) |
| `firmware/` | ESP32-S3 firmware (PlatformIO, ESP-IDF 4.4.7, esp-tflite-micro 1.3.4, ESP-NN 1.2.9) with the replacement transposed-convolution kernel (`src/transpose_conv_act_fix.cc`), the operator profiler, the kernel equivalence test on a computer (`host_kernel_test/`) and the raw device logs (`results_hw/`) |
| `scripts/core/` | modules imported by every script (`config.py`, `data.py`, `data3ch.py`, `model.py`, `phasenet_keras.py`) |
| `scripts/pipeline/` | training, post-training quantization, evaluation, arrival-time picking and firmware input generation |
| `scripts/analysis/` | `summarize_device_logs.py` (device summaries from the raw logs), `202_mac_flops.py` (MACs and FLOPs), `264_`, `266_`, `274_`, `275_` (summaries of the 8/8 remedies, the energy above idle, the XiaoNet comparison and the kernel ladder) |
| `scripts/xiaonet/` | training, evaluation, INT8 quantization and firmware inputs of the XiaoNet re-implementation |
| `quantization_study/` | remedies for the 8/8 loss: configurations, scripts and result files |
| `scripts/simulation/` | latency and energy simulation for five microcontrollers (`208_`, `209_`, `211_`, `212_`, `195_`) and the sources used by the Renode and static-count steps |
| `results/` | result files (JSON) of the scripts and of the device sessions |
| `supplement/` | `per_seed_results.csv`: device measurements for each seed, with mean and sample standard deviation |
| `data/` | `test_windows_100.csv`: the 100 STEAD test windows run on the device (trace name, label, start sample) |
| `tests/` | the synthetic smoke test |
| `docs/` | user guide and tutorial |

## Environment

- **Python** 3.11: `conda env create -f environment.yml` (or `pip install -r requirements.txt`). TensorFlow/Keras 2.15.0 and NumPy 1.26.4 are pinned; on Apple silicon the file selects `tensorflow-macos`.
- **Firmware:** PlatformIO Core 6.2.0 with `framework-espidf` ~3.40407 (ESP-IDF 4.4.7) and `toolchain-xtensa-esp32s3`; managed components are pinned in `firmware/dependencies.lock`. `firmware/platformio.ini` does not pin the platform release, so use one that ships ESP-IDF 4.4.x.

Run every script from the repository root and put `scripts/core` on the path, for example `PYTHONPATH=scripts/core python3 scripts/pipeline/04_evaluate.py`.

## Reproducing the reported numbers

1. **Device measurements from the raw logs** (no dataset, standard library only):
   `python3 scripts/analysis/summarize_device_logs.py --check` recomputes the three summaries (`hw_3seed.json`, `hw_standard_3seed.json`, `hw_standard_quant_3seed.json`: latency, energy, arena and on-board F1-score, mean and sample standard deviation over seeds 42, 43 and 44) and compares them with `results/final/`. All three must report IDENTICAL.
2. **Latency and energy simulation:** `PYTHONPATH=scripts/core python3 scripts/simulation/208_energy_model.py` and `209_mcu_cost_simulation.py` read JSON files and reproduce `energy_model.json` and `mcu_cost_simulation.json`; `195_tflm_planner_simulation.py` (TensorFlow) reproduces the planner simulation. `211_renode_stm32.py` and `212_xtensa_instructions.py` need Renode and the GCC toolchains of the target cores; their JSON results are included.
3. **MACs and FLOPs:** `PYTHONPATH=scripts/core python3 scripts/analysis/202_mac_flops.py` (TensorFlow) reproduces `mac_flops.json`.
4. **Accuracy, quantization and picking** (needs the datasets, see Data): `scripts/pipeline/` holds the steps in numerical order: `01_prepare_data.py`, `02_train.py`, `03_convert_int8.py`, `04_evaluate.py`; the final models and their quantization (`87_`, `89_`, `90_`, `151_`, `159_`, `161_`, `199_`); and the arrival-time picking of all formats (`197_picking_formats.py`). The outputs are the JSON files in `results/final/` and `results/`.

On 4 Dec 2026 item 1, the scripts `208_`, `209_` and `195_` of item 2, and item 3 were run from this layout and reproduced the shipped JSON files exactly (`209_` byte for byte with NumPy 2.5; with NumPy 1.26.4 the last digit of a few floating-point values differs, relative difference below 1e-15).

## Rebuilding the firmware and repeating the measurements

1. Install PlatformIO and a toolchain for ESP-IDF 4.4.7 (ESP32-S3).
2. Regenerate the window and model headers with the `scripts/pipeline/` scripts `10_make_hw_eval_inputs.py`, `88_`, `163_`, `165_`, `170_`, `191_` and `230_make_fw_*` (they need STEAD; the headers contain STEAD windows and are therefore not shipped).
3. `pio run -e <env> -t upload` for an environment of `firmware/platformio.ini` (`int8`, `16x8`, `3ch_*`, `fp32_*`, `16x8_psram`, `xiaonet_*`, `prof_*` for the operator profile, `*_hash*` for the kernel equivalence test, `*_sram` for the arena location).
4. Read the serial output with `firmware/read_serial.py`; `firmware/standard_measurement_scripts/` holds the measurement scripts for the standard-convolution models. The board is an ESP32-S3-DevKitC-1 with 8 MB octal PSRAM and an INA219 current sensor on the board supply. The logs in `firmware/results_hw/` are the sessions of the manuscript. The firmware prints its report in English; the shipped logs were recorded with an earlier build that printed it in Indonesian, and the summary scripts read both.
5. The kernel equivalence test runs on a computer: `sh firmware/host_kernel_test/run.sh`.

## Material added in 1.1.0

Run the summary scripts from the repository root; they read the shipped logs and result files and write to `_out/tables/` (no dataset needed; `275_` needs matplotlib and reads `results/kernel_ladder.csv`):

```
python3 scripts/analysis/264_table_remedies_8x8.py
python3 scripts/analysis/266_table_energy_above_idle.py
python3 scripts/analysis/274_table_xiaonet.py
python3 scripts/analysis/275_figure_kernel_ladder.py
```

- **Kernel versions.** `sh firmware/host_kernel_test/run_variants.sh` on a computer. On the board, set `PLATFORMIO_BUILD_FLAGS` as listed in `firmware/results_hw/session_25dec_ina226/README.txt`.
- **XiaoNet** (Xiao et al., PNAS Nexus 2026), retrained here; the layer layout follows the public script of Zenodo record 10.5281/zenodo.22097958 (CC BY 4.0), and no weights of the authors are used. Scripts `scripts/xiaonet/269_` to `273_`, run with `PYTHONPATH=scripts/core:scripts/pipeline`; they need the prepared datasets.
- **Remedies for the 8/8 loss.** `quantization_study/scripts/qat/` (percentile calibration `22_`, activation equalization `08_`, quantization-aware training `04_`, cross-dataset runs `26_`, channel ratios `09_`). The scripts need the prepared datasets; their result files are in `quantization_study/results/qat/`.

## Data

No seismic waveform is redistributed. They come from public datasets that must be obtained from their original sources and given to the scripts through environment variables (`STEAD_CSV`, `STEAD_HDF5`, `INSTANCE_EQ_CSV`, `INSTANCE_EQ_HDF5`, `INSTANCE_NOISE_CSV`, `INSTANCE_NOISE_HDF5`, `ETHZ_DIR`; defaults in `scripts/core/config.py`).

| Dataset | Used for | License |
|---|---|---|
| STEAD (Mousavi et al., IEEE Access 2019) | training, validation and test of all models; the 100 windows run on the device | CC BY 4.0 |
| INSTANCE (Michelini et al., ESSD 2021) | cross-domain test | CC BY 4.0 |
| TXED (Chen et al., SRL 2024) | cross-domain test | no license for the data found |
| ETHZ (Swiss Seismological Service, via SeisBench) | cross-domain test | no license statement found |

`data/test_windows_100.csv` lists the 100 STEAD windows run on the device. They are drawn by `select()` in `scripts/pipeline/10_make_hw_eval_inputs.py` (windows of the STEAD test split without a flat trace; 50 noise and 50 earthquake windows; fixed seed).

## Known limitations

- **Language of the device logs.** The shipped raw logs (`firmware/results_hw/`) were recorded with an earlier firmware build that printed its report in Indonesian. They are kept as recorded; a glossary is in `docs/USAGE.md`. The code, comments, file names, result files and documentation are in English.

- `hw_eval_3ch_100.h` (the 100 three-channel STEAD windows) has no generating script in the authors' working repository, so the environments `3ch_16x8` and `3ch_int8` cannot be rebuilt from scratch from this repository; the device logs of those configurations are included.
- The firmware model headers are generated from the models in `models/` by the `make_fw` scripts and are not included.
- Training and quantization were checked for presence and imports only; they were not re-run to confirm bit-identical weights.
- The 4-bit variants (W4A16, W4A8) are emulations of accuracy: the weights are stored one per byte and no runtime executes 4-bit convolutions.

## License and citation

Source code (`scripts/`, firmware sources, `tests/`): Apache License 2.0 (`LICENSE`, `NOTICE`); the replacement kernel is a modified copy of the TensorFlow Lite Micro `TRANSPOSE_CONV` kernel, also Apache 2.0, with its copyright header kept.
Models, result files, device logs and documentation: CC BY 4.0 (`LICENSE-DATA.md`); keep the attribution to Mousavi et al. 2019. Cite this repository with `CITATION.cff` (GitHub shows a "Cite this repository" button) and the manuscript when published.
