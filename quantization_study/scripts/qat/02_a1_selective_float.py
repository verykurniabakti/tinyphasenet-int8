"""Step A1 of the QAT study: selective float per operator group on the single-channel separable model.

Question
    Where does the accuracy loss of full INT8 arise? For each operator group the script builds real TFLite models in which
    that group is kept in float (direction "float_only": the rest INT8, shows how much accuracy returns) or is the only
    group in INT8 (direction "int8_only": the rest float, shows how much accuracy is lost). The models are produced with
    the TFLite QuantizationDebugger and its `denylisted_ops` option, so they are genuine TFLite models, not Keras fake-quant
    emulation (which agrees with the real INT8 model on only 72.6% of decisions for depthwise models).

Groups (TFLite builtin operator names)
    depthwise  DEPTHWISE_CONV_2D        conv2d   CONV_2D (the standard convolutions, including 1x1 pointwise)
    bn         MUL + ADD (folded batch normalization constants)
    transpose  TRANSPOSE_CONV           concat   CONCATENATION        softmax  SOFTMAX
    RESHAPE only changes the shape; it is kept INT8 in "float_only" and made float in "int8_only" so that no group is
    quantized by accident.

Protocols
    All models have float input and output (the debugger's output), so the baselines are built on the same path:
    "int8_all" (empty denylist) and "float_all" (every operator denylisted). Calibration: the same 300 STEAD training windows
    as the main study. Two threshold protocols are reported: A) the Float32 threshold of the seed is locked (isolates the
    quantization effect) and B) the threshold is re-picked on STEAD validation for each configuration (the manuscript protocol).
    A new converter is created for every configuration (a second call on one converter fails).

Safety
    A watchdog aborts above 4 GB resident memory; STEAD waveforms are read with pread. One seed per process.

Usage
    python 02_a1_selective_float.py --seed 42 [--model separable|standard] [--groups depthwise ...] [--combos conv2d+bn ...] [--directions float_only int8_only] [--n N]
    --n N limits each set to its first N windows (load tests only; do not use as results).
Output
    ../../results/qat/a1_selective_float[_standard]_seed<seed>.json (git-ignored; completed configurations are skipped on rerun)
Environment
    /opt/homebrew/Caskroom/miniforge/base/envs/tf-metal/bin/python (TensorFlow 2.15)
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import MODELS_DIR, FINAL, RESULTS_QAT, MemoryWatchdog, PreadArray  # noqa: E402

tf.config.set_visible_devices([], 'GPU')
from seismic_eval import config as C  # noqa: E402
from seismic_eval import windows as D  # noqa: E402
from seismic_eval import evaluation as ev  # noqa: E402


GROUPS = {'depthwise': ['DEPTHWISE_CONV_2D'], 'conv2d': ['CONV_2D'], 'bn': ['MUL', 'ADD'],
          'transpose': ['TRANSPOSE_CONV'], 'concat': ['CONCATENATION'], 'softmax': ['SOFTMAX']}
ALL_OPS = sorted({op for ops in GROUPS.values() for op in ops} | {'RESHAPE'})
KERAS_MODEL = {'separable': os.path.join(MODELS_DIR, 'svariants', 's10_w1_seed{sd}.keras'),
               'standard': os.path.join(MODELS_DIR, 'ablation_final', 'standard_seed{sd}.keras')}
N_CALIB = 300


def load_sets(n):
    """STEAD validation and test windows (locked evaluation start), flat windows dropped as in the main protocol."""
    meta = pd.read_csv(os.path.join(C.DATA_DIR, 'stead_meta.csv'), low_memory=False)
    z = PreadArray(os.path.join(C.DATA_DIR, 'stead_z.npy'))
    dropped = json.load(open(os.path.join(C.RESULTS_DIR, 'metrics.json')))['dropped_flat_windows']
    sets = {}
    for name, split in (('stead_val', 'val'), ('stead_test', 'test')):
        m = meta[meta.split == split]
        m = m[~m.trace_name.isin(dropped[name])]
        if n:
            m = m.iloc[:n]
        sets[name] = D.eval_windows(m, z)
    train = meta[meta.split == 'train'].sample(n=N_CALIB, random_state=C.SEED)
    return sets, train, z


def make_calibration(train, z):
    """Representative dataset: the same 300 random training windows as the main study."""
    def gen():
        rng = np.random.default_rng(C.SEED)
        for i, row in train.iterrows():
            s0 = D.random_start(rng, row.label, row.p_arrival_sample, C.STEAD_NPTS)
            yield [D.zscore(z[i][s0:s0 + C.WINDOW]).reshape(1, C.WINDOW, 1).astype(np.float32)]
    return gen


def build(model, gen, denylist):
    """Real TFLite model (float input and output) with the listed operator types kept in float."""
    conc = tf.function(lambda x: model(x)).get_concrete_function(tf.TensorSpec([1, C.WINDOW, 1], tf.float32))
    cv = tf.lite.TFLiteConverter.from_concrete_functions([conc], model)
    if set(denylist) >= set(ALL_OPS):  # everything in float: plain float conversion
        return cv.convert()
    cv.optimizations = [tf.lite.Optimize.DEFAULT]
    cv.representative_dataset = gen
    if not denylist:  # everything INT8, float input and output: the debugger rejects an empty denylist
        return cv.convert()
    opts = tf.lite.experimental.QuantizationDebugOptions(denylisted_ops=list(denylist))
    dbg = tf.lite.experimental.QuantizationDebugger(converter=cv, debug_dataset=gen, debug_options=opts)
    return dbg.get_nondebug_quantized_model()


def op_summary(blob):
    """Operator counts in the built model and how many were left in float (output tensor dtype)."""
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    td = {t['index']: t for t in it.get_tensor_details()}
    out = {}
    for op in it._get_ops_details():
        name = op['op_name']
        if name in ('QUANTIZE', 'DEQUANTIZE'):
            out[name] = out.get(name, 0) + 1
            continue
        dt = np.dtype(td[int(op['outputs'][0])]['dtype']).name
        out[f'{name}:{dt}'] = out.get(f'{name}:{dt}', 0) + 1
    return out


def scores_float_io(blob, X):
    """P-arrival score per window (max of output channel 0) for a model with float input and output."""
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    s = np.empty(len(X), dtype=np.float32)
    for k in range(len(X)):
        it.set_tensor(inp['index'], X[k:k + 1].astype(np.float32))
        it.invoke()
        s[k] = it.get_tensor(out['index'])[0, :, 0].max()
    return s


def evaluate(blob, sets, thr_fp32):
    (Xv, yv), (Xt, yt) = sets['stead_val'], sets['stead_test']
    sv, st = scores_float_io(blob, Xv), scores_float_io(blob, Xt)
    thr_b = ev.pick_threshold(yv, sv)
    res = {}
    for tag, thr in (('A_locked_float32_threshold', thr_fp32), ('B_repicked_on_validation', thr_b)):
        m = ev.metrics(yt, (st >= thr).astype(int))
        res[tag] = dict(threshold=float(thr), f1=m['f1'], recall=m['recall'], precision=m['precision'], fpr=m['fpr'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--model', choices=['separable', 'standard'], default='separable',
                    help='single-channel separable model, or its standard-convolution counterpart (control; has no depthwise group)')
    ap.add_argument('--groups', nargs='*', default=None, help='single groups to test (default: all; pass the flag with no value to skip them)')
    ap.add_argument('--combos', nargs='*', default=[], help='combinations of groups joined by +, e.g. conv2d+bn: the group set is kept in float '
                    '(float_only) or is the only INT8 part (int8_only)')
    ap.add_argument('--directions', nargs='+', default=['float_only', 'int8_only'], choices=['float_only', 'int8_only'])
    ap.add_argument('--n', type=int, default=0)
    args = ap.parse_args()
    if args.groups is None:
        args.groups = [g for g in GROUPS if not (args.model == 'standard' and g == 'depthwise')]
    tag = '' if args.model == 'separable' else '_standard'
    out_path = os.path.join(RESULTS_QAT, f'a1_selective_float{tag}_seed{args.seed}.json')
    os.makedirs(RESULTS_QAT, exist_ok=True)
    res = json.load(open(out_path)) if os.path.exists(out_path) and not args.n else {}
    res.setdefault('meta', dict(tensorflow=tf.__version__, seed=args.seed, n_limit=args.n, calibration_windows=N_CALIB, model=args.model))
    res.setdefault('configs', {})

    wd = MemoryWatchdog()
    wd.start()
    sets, train, z = load_sets(args.n)
    gen = make_calibration(train, z)
    # Locked Float32 threshold (protocol A): stored value for the separable model; for the standard model none is stored, so it is
    # the threshold picked on validation for the float_all baseline of this run (which is evaluated first).
    thr_fp32 = (json.load(open(os.path.join(FINAL, 'quant16x8_per_seed.json')))[str(args.seed)]['thr_fp32']
                if args.model == 'separable' else res['meta'].get('locked_float32_threshold'))
    model = tf.keras.models.load_model(KERAS_MODEL[args.model].format(sd=args.seed), compile=False)

    todo = [('float_all', ALL_OPS, 'baseline'), ('int8_all', [], 'baseline')]
    for g in args.groups:
        for d in args.directions:
            deny = GROUPS[g] if d == 'float_only' else [op for op in ALL_OPS if op not in GROUPS[g]]
            todo.append((f'{g}:{d}', deny, d))
    for combo in args.combos:
        names = combo.split('+')
        if args.model == 'standard' and 'depthwise' in names:
            print('skip (no depthwise operators in the standard model)', combo, flush=True)
            continue
        ops_c = sorted({op for g in names for op in GROUPS[g]})
        for d in args.directions:
            deny = ops_c if d == 'float_only' else [op for op in ALL_OPS if op not in ops_c]
            todo.append((f'{combo}:{d}', deny, d))
    for name, deny, kind in todo:
        if name in res['configs'] and not args.n:
            print('skip', name, flush=True)
            continue
        t0 = time.perf_counter()
        blob = build(model, gen, deny)
        r = dict(kind=kind, denylisted_ops=deny, model_bytes=len(blob), ops=op_summary(blob))
        if thr_fp32 is None:  # standard model: lock the threshold picked for its own float_all baseline
            thr_fp32 = evaluate(blob, sets, 0.5)['B_repicked_on_validation']['threshold']
            res['meta']['locked_float32_threshold'] = float(thr_fp32)
        r.update(evaluate(blob, sets, thr_fp32))
        r.update(seconds=round(time.perf_counter() - t0, 1), peak_rss_mb=round(wd.peak_mb))
        res['configs'][name] = r
        b = r['B_repicked_on_validation']
        print(f"{name:22s} F1 A={r['A_locked_float32_threshold']['f1']:.4f}  B={b['f1']:.4f} (thr {b['threshold']:.4f})  "
              f"{r['seconds']}s  RSS {r['peak_rss_mb']} MB", flush=True)
        del blob
        gc.collect()
        json.dump(res, open(out_path if not args.n else out_path.replace('.json', '_loadtest.json'), 'w'), indent=1)
    wd.stop()
    print('saved | peak RSS MB', round(wd.peak_mb))


if __name__ == '__main__':
    main()
