# Tutorial: typical use cases

Short recipes with the commands to run and what to expect. Details of every script are in [USAGE.md](USAGE.md). All commands are run from the repository root.

## 1. Set up and check that the models run

```
conda env create -f environment.yml && conda activate tinyphasenet      # Python 3.11, TensorFlow/Keras 2.15.0, NumPy 1.26.4
python3 tests/smoke_test_synthetic.py
```

Expected: one `ok` line per shipped model of seed 42 and `N of N models passed` (no dataset is needed).

## 2. Pick P and S arrivals on your own trace

The shipped TensorFlow Lite models take a window of 3072 samples (30.72 s at 100 Hz). One-channel models (`models/final_16x8/`, `models/quant_spectrum/1ch_*`) take the vertical component;
three-channel models (`models/final_16x8_pndw/`, `models/quant_spectrum/3ch_*`) take the three components with the vertical one last. The output has shape `(1, 3072, 3)`: the probability
of a P arrival, of an S arrival and of noise at every sample. The recipe below follows the evaluation protocol of the paper: a causal band-pass of 1-45 Hz on the full trace, a
window cut, a z-score per window, then quantization of the input with the scale and zero point stored in the model (16x8 models take `int16`, INT8 models `int8`).

```python
import numpy as np
from scipy.signal import butter, sosfilt
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

FS, N = 100.0, 3072                        # 100 Hz, 30.72 s window
SOS = butter(4, (1.0, 45.0), btype='band', fs=FS, output='sos')   # same causal band-pass as scripts/core/data.py


def picks(trace, model_path='models/final_16x8/seed42.tflite'):
    """trace: array (samples,) of the vertical component, in counts, at 100 Hz (at least 3072 samples).
    Returns the sample (within the first 3072 filtered samples) with the highest P and S probability and the two probabilities."""
    x = sosfilt(SOS, np.asarray(trace, dtype=np.float64))[:N]          # causal filter on the full trace, then cut the window
    x = ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)[None, :, None]   # per-window z-score, shape (1, 3072, 1)
    it = Interpreter(model_path=model_path)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    scale, zero = i['quantization']                                   # 16x8: int16 input; INT8 models: int8 input
    info = np.iinfo(i['dtype'])
    it.set_tensor(i['index'], np.clip(np.round(x / scale) + zero, info.min, info.max).astype(i['dtype']))
    it.invoke()
    scale, zero = o['quantization']
    y = (it.get_tensor(o['index']).astype(np.float32) - zero) * scale  # (1, 3072, 3): probabilities of P, S and noise
    return int(y[0, :, 0].argmax()), float(y[0, :, 0].max()), int(y[0, :, 1].argmax()), float(y[0, :, 1].max())


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    t = np.arange(4000) / FS
    trace = 50 * rng.standard_normal(4000)
    for onset, f, a in ((9.0, 5.0, 300.0), (13.0, 3.0, 600.0)):
        m = t >= onset
        trace[m] += a * np.exp(-(t[m] - onset) / 1.5) * np.sin(2 * np.pi * f * (t[m] - onset))
    print(picks(trace))
```

Running it on the synthetic trace prints `(900, 0.07, 1280, 0.13)`: the sample of the largest P probability (9.0 s) and its value, then the same for S.
To decide whether a window contains an earthquake, compare the maximum P probability with the threshold of that model, which was chosen on the STEAD validation split:
`results/final/quant16x8_per_seed.json` (`thr_fp32`, `thr_16x8` for each seed of the one-channel models) and `results/final/quant16x8_pndw_per_seed.json` (three channels).
Use the threshold of the format you run; a threshold from another format is not valid because quantization shifts the probabilities.

## 3. Recompute the device summaries from the raw logs

```
python3 scripts/analysis/summarize_device_logs.py --check
```

Expected: `IDENTICAL` three times and a line with the mean latency of the six separable configurations (for example 168.8 ms for one-channel Float32). The values are the means over seeds 42-44 of 100 STEAD
windows on the ESP32-S3. To look at one number yourself, open `results/final/hw_3seed.json` and read `["1ch_fp32"]["mean"]["latency_ms"]` and `["sd"]` (sample standard deviation over the seeds).

## 4. Re-run the simulations and change an assumption

```
PYTHONPATH=scripts/core python3 scripts/analysis/202_mac_flops.py            # MACs and FLOPs (TensorFlow)
PYTHONPATH=scripts/core python3 scripts/simulation/208_energy_model.py       # board power and the leave-one-out error of the energy model
PYTHONPATH=scripts/core python3 scripts/simulation/209_mcu_cost_simulation.py
git diff --stat results/final                                                # empty if the shipped files are reproduced
```

The assumed constants of the boards (clock in MHz, supply in V, active current in mA, cycles per floating-point operation, RAM) are the tuples of the dictionary `MCU` in section (a) of
`209_mcu_cost_simulation.py`. Change one (for example the clock of the ESP32-S3) and run the script again: only the rows marked `"source": "assumed"` in `mcu_cost_simulation.json` change; the rows
`calibrated (rate of the other family)` use the measured profile of the ESP32-S3. The result is a simulation, not a measurement.

## 5. Re-run the accuracy experiments with your own copy of the data

1. Download STEAD and INSTANCE (and TXED and ETHZ for the cross-domain tests) from their original sources and set the environment variables listed in USAGE.md.
2. `PYTHONPATH=scripts/core python3 scripts/pipeline/01_prepare_data.py` writes the arrays and the locked evaluation windows into `data/`.
3. For the final models, `87_quantize_16x8_final.py`, `159_quantization_spectrum_3seed.py` and `197_picking_formats.py` give the F1-scores and picking accuracy per seed; use `--limit 200` on
   `197_` and `199_` first to check the set-up quickly (this run does not write the final result files).

## 6. Rebuild the firmware and repeat the energy measurement

You need an ESP32-S3-DevKitC-1 (8 MB PSRAM), an INA219 current sensor in series with the 5 V supply, PlatformIO Core 6.2.0 (ESP-IDF 4.4.7) and STEAD.

1. Generate the headers with the scripts of section 6 of USAGE.md into `firmware/include/` (they contain STEAD windows and are not shipped).
2. `cd firmware && pio run -e int8 -t upload` (other environments in `platformio.ini`: `16x8`, `3ch_*`, `fp32_*`, `prof_*`, `*_hash*`, `*_sram`).
3. `python3 firmware/read_serial.py <port> 300 > session.log` records the report. The report is printed in English; `summarize_device_logs.py` reads it, and also the Indonesian labels of the shipped logs (see USAGE.md).
4. To check the replacement kernel against the reference kernel without a board: `sh firmware/host_kernel_test/run.sh` (expected: all cases identical, see `RESULTS.txt`).
