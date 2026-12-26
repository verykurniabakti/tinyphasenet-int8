"""Step B16: does the block-wise localisation (E1, E2) survive a corrected calibration?

Original single-channel separable model (no equalization), block groups as in B9. Three calibrations:
    calibrator  ranges exactly as stored by TF 2.15 (control; must repeat the B10 numbers)
    true        true min/max of every activation tensor on the same 300 windows (B15, p = 100)
    percentile  the percentile chosen on validation for that seed in B15
For each: all INT8, only block k in INT8 (13 blocks), E1 float, E2 float, E1+E2 float, only E1+E2 in INT8.
Threshold picked on STEAD validation, metrics on the STEAD test set.

Reading rule, fixed before any B16 number exists. Loss = F1(all float) - F1(all INT8) under that calibration.
The localisation HOLDS under a calibration if, on all three seeds, (a) keeping E1+E2 in float recovers at least 75% of the
loss and (b) no block other than E1 or E2, alone in INT8, loses 25% of the loss or more.

One seed per process; finished configurations are skipped on rerun.
Output: ../../results/qat/b16_layerwise_calibration_seed<seed>.json
"""
import argparse
import gc
import importlib
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow.lite.python.convert import mlir_quantize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from _common import FINAL, RESULTS_QAT, MemoryWatchdog  # noqa: E402

a1 = importlib.import_module('02_a1_selective_float')
a5 = importlib.import_module('07_a5_bn_as_depthwise')
b9 = importlib.import_module('16_b9_layerwise')
b15 = importlib.import_module('22_b15_percentile_calibration')

# the original model keeps its BatchNormalization names (no '_asdw' suffix)
b9.GROUPS = [(g, [l.replace('_asdw', '') for l in layers]) for g, layers in b9.GROUPS]


def calibrated_model(model, gen):
    """Float model with the calibrator's min/max stats, as QuantizationDebugger builds it."""
    conc = tf.function(lambda x: model(x)).get_concrete_function(tf.TensorSpec([1, a1.C.WINDOW, 1], tf.float32))
    cv = tf.lite.TFLiteConverter.from_concrete_functions([conc], model)
    cv.optimizations = [tf.lite.Optimize.DEFAULT]
    cv.representative_dataset = gen
    cv._experimental_calibrate_only = True
    return cv.convert()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    args = ap.parse_args()
    out_path = os.path.join(RESULTS_QAT, f'b16_layerwise_calibration_seed{args.seed}.json')
    wd = MemoryWatchdog()
    wd.start()
    sets, train, z = a1.load_sets(0)
    gen = a1.make_calibration(train, z)
    calib = [x[0] for x in gen()]
    thr_fp32 = json.load(open(os.path.join(FINAL, 'quant16x8_per_seed.json')))[str(args.seed)]['thr_fp32']
    pct = float(json.load(open(os.path.join(RESULTS_QAT, f'b15_percentile_seed{args.seed}.json')))['chosen'])
    model = tf.keras.models.load_model(a1.KERAS_MODEL['separable'].format(sd=args.seed), compile=False)

    float_blob = a1.build(model, gen, a1.ALL_OPS)
    nodes = b9.node_groups(float_blob)
    order = [n for n, _ in b9.GROUPS]
    stored = calibrated_model(model, gen)
    values = b15.activation_values(stored, calib)
    calibrations = {'calibrator': stored, 'true': b15.clip_stats(stored, values, 100.0),
                    'percentile': b15.clip_stats(stored, values, pct)}
    del values
    gc.collect()

    plan = [('int8_all', order)] + [(f'only:{n}', [n]) for n in order]
    plan += [(f'without:{"+".join(g)}', [n for n in order if n not in g]) for g in (['E1'], ['E2'], ['E1', 'E2'])]
    plan += [('only:E1+E2', ['E1', 'E2'])]
    res = (json.load(open(out_path)) if os.path.exists(out_path)
           else dict(meta=dict(seed=args.seed, percentile=pct), configs={}))

    def run(name, blob):
        t0 = time.perf_counter()
        r = a5.score_and_metrics(blob, sets, thr_fp32)
        r['ops'] = a1.op_summary(blob)
        res['configs'][name] = r
        b = r['B_repicked_on_validation']
        print(f"{args.seed} {name:30s} F1 {b['f1']:.4f} FPR {b['fpr']:.3f} AUC {r['auc_test']:.4f} "
              f"{time.perf_counter() - t0:.0f}s RSS {wd.peak_mb:.0f}", flush=True)
        json.dump(res, open(out_path, 'w'), indent=1)

    if 'float_all' not in res['configs']:
        run('float_all', float_blob)
    for cal, blob in calibrations.items():
        for name, int8 in plan:
            key = f'{cal}|{name}'
            if key in res['configs']:
                continue
            deny = [x for n in order if n not in int8 for x in nodes[n]]
            run(key, mlir_quantize(blob, denylisted_nodes=deny or None))
            gc.collect()
    print('finished seed', args.seed, '| peak RSS MB', round(wd.peak_mb))


if __name__ == '__main__':
    main()
