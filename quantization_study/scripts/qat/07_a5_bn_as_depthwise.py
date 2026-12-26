"""Step A5 of the QAT study: rewrite batch normalization as a 1x1 depthwise convolution, then quantize to full INT8.

Question
    A1 showed that the INT8 loss of the separable model sits in the block depthwise + pointwise + batch normalization (BN), and that
    keeping only the BN operators in INT8 already costs about 13 F1 points. A2 showed that in the converted TFLite file the BN
    operators are separate MUL and ADD operators whose constants have ONE quantization scale per tensor (n_scales = 1), whereas
    the depthwise and pointwise weights have one scale per channel. The BN constants of the separable model use a step about ten
    times coarser than those of the standard model (median scale 0.047-0.091 against 0.005-0.006). Sheng et al. (2018) trace the
    same failure in MobileNetV1 to BN factors with outliers that widen one shared quantization range.
    A5 asks: if the BN constants are given one scale PER CHANNEL, does full INT8 recover?

Why not "fold BN into the convolution"
    In this model every BN layer follows a ReLU (SeparableConv1D with activation relu, then BatchNormalization), so BN cannot be
    folded backward into the preceding convolution: ReLU does not commute with a per-channel affine map that can change sign.
    Folding forward into the next convolution is exact only away from the sequence borders, because the next layer zero-pads while
    the BN offset is not zero. Neither is used here.

What A5 does instead (exact, no retraining)
    Each BN layer, y = a*x + b per channel with a = gamma/sqrt(var+eps) and b = beta - mean*a, is replaced by a DepthwiseConv1D with
    kernel size 1 whose kernel is a and whose bias is b. In inference this is mathematically the same operation. The TFLite converter
    quantizes depthwise weights per axis, so the BN factor a gets one scale per channel. Everything else (weights, training,
    calibration set, input/output float) is unchanged. The script first checks that the rewritten Keras model reproduces the original
    outputs (max abs difference reported), and that its float TFLite conversion does too.

What it computes, per seed (1-channel separable model)
    equivalence       max abs difference original vs rewritten, Keras and float TFLite
    bn_diagnostics    per BN layer: channels, max|a| / median|a|, smallest and largest moving variance (zero-variance channels are the
                      mechanism reported by Sheng et al. for MobileNetV1; this shows whether they exist here)
    variants          float_rewritten     float conversion of the rewritten model (must equal Float32)
                      int8_all            full INT8 of the ORIGINAL model, built on the A1 path (empty denylist), for a same-run comparison
                      int8_bn_as_dw       full INT8 of the REWRITTEN model
    per variant       protocol A (Float32 threshold locked) and protocol B (threshold repicked on validation): test F1, recall,
                      precision, FPR; plus AUC of the window score; operator counts; number of tensors with more than one scale
    recovery_fraction (f1_int8_bn_as_dw - f1_int8_all) / (f1_float - f1_int8_all), per protocol

How to read the result (rule fixed BEFORE any A5 number exists; written 12 Dec 2026)
    recovers    : recovery_fraction >= 0.9 under both protocols, on all three seeds
    partial     : mean recovery_fraction >= 0.5 over the three seeds, but not 'recovers'
    no effect   : otherwise
    These cut-offs are an interpretation rule, not a statistical test. With three seeds report each seed, not only the mean.
    A negative result (no effect) is informative: it would mean the BN constants alone are not the cause.

Safety
    A watchdog aborts above 4 GB resident memory (a3 reached 3.67 GB on seed 44, so this script frees each model and score array
    as soon as it is used). One seed per process. --n limits the number of windows and saves nothing.

Usage (from this folder, environment /opt/homebrew/Caskroom/miniforge/base/envs/tf-metal/bin/python)
    python 07_a5_bn_as_depthwise.py --seed 42 [--n 200] [--force]
Output
    ../../results/qat/a5_bn_as_depthwise_seed<seed>.json   (git-ignored)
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import FINAL, RESULTS_QAT, MemoryWatchdog  # noqa: E402

a1 = importlib.import_module('02_a1_selective_float')   # load_sets, make_calibration, build, op_summary, scores_float_io, KERAS_MODEL
from seismic_eval import evaluation as ev  # noqa: E402

BN = tf.keras.layers.BatchNormalization
SUFFIX = '_asdw'
TOL_KERAS = 1e-4     # max abs output difference accepted between original and rewritten Keras model


def bn_affine(layer):
    """Per-channel a and b of an inference-mode BN layer (y = a*x + b)."""
    w = dict(zip([v.name.split('/')[-1].split(':')[0] for v in layer.weights], layer.get_weights()))
    gamma = w.get('gamma', np.ones_like(w['moving_mean']))
    beta = w.get('beta', np.zeros_like(w['moving_mean']))
    a = gamma / np.sqrt(w['moving_variance'] + layer.epsilon)
    return a.astype(np.float32), (beta - w['moving_mean'] * a).astype(np.float32), w['moving_variance']


def rewrite(model):
    """Clone of `model` with every BatchNormalization replaced by an equivalent 1x1 DepthwiseConv1D."""
    def fn(layer):
        if isinstance(layer, BN):
            assert layer.axis in (-1, [-1], (-1,), 2, [2], (2,)), f'unexpected BN axis {layer.axis} in {layer.name}'
            return tf.keras.layers.DepthwiseConv1D(kernel_size=1, depth_multiplier=1, use_bias=True, name=layer.name + SUFFIX)
        return layer.__class__.from_config(layer.get_config())
    new = tf.keras.models.clone_model(model, clone_function=fn)
    for layer in model.layers:
        if isinstance(layer, BN):
            a, b, _ = bn_affine(layer)
            nl = new.get_layer(layer.name + SUFFIX)
            kshape = nl.get_weights()[0].shape
            assert kshape == (1, len(a), 1), f'depthwise kernel shape {kshape} for {len(a)} channels'
            nl.set_weights([a.reshape(1, -1, 1), b])
        elif layer.weights:
            new.get_layer(layer.name).set_weights(layer.get_weights())
    return new


def bn_diagnostics(model):
    rows = []
    for layer in model.layers:
        if isinstance(layer, BN):
            a, b, var = bn_affine(layer)
            ma = np.abs(a)
            rows.append(dict(layer=layer.name, channels=int(len(a)), max_abs_a=float(ma.max()), median_abs_a=float(np.median(ma)),
                             max_over_median_a=float(ma.max() / max(np.median(ma), 1e-12)), min_var=float(var.min()),
                             max_var=float(var.max()), channels_zero_variance=int((var < 1e-6).sum())))
    return rows


def multi_scale_tensors(blob):
    """Number of tensors with more than one quantization scale (per-axis quantized), and how many are BN-like constants."""
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    n = 0
    for t in it.get_tensor_details():
        if len(t['quantization_parameters']['scales']) > 1:
            n += 1
    return n


def score_and_metrics(blob, sets, thr_fp32):
    (Xv, yv), (Xt, yt) = sets['stead_val'], sets['stead_test']
    sv, st = a1.scores_float_io(blob, Xv), a1.scores_float_io(blob, Xt)
    thr_b = ev.pick_threshold(yv, sv)
    res = {'auc_test': float(roc_auc_score(yt, st))}
    for tag, thr in (('A_locked_float32_threshold', thr_fp32), ('B_repicked_on_validation', thr_b)):
        m = ev.metrics(yt, (st >= thr).astype(int))
        res[tag] = dict(threshold=float(thr), f1=m['f1'], recall=m['recall'], precision=m['precision'], fpr=m['fpr'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n', type=int, default=0, help='limit windows per set (smoke test); nothing is saved')
    ap.add_argument('--force', action='store_true', help='overwrite an existing result file')
    args = ap.parse_args()
    out_path = os.path.join(RESULTS_QAT, f'a5_bn_as_depthwise_seed{args.seed}.json')
    if os.path.exists(out_path) and not args.n and not args.force:
        print('exists, use --force:', out_path)
        return
    os.makedirs(RESULTS_QAT, exist_ok=True)
    wd = MemoryWatchdog()
    wd.start()
    t0 = time.time()
    sets, train, z = a1.load_sets(args.n)
    gen = a1.make_calibration(train, z)
    thr_fp32 = json.load(open(os.path.join(FINAL, 'quant16x8_per_seed.json')))[str(args.seed)]['thr_fp32']
    model = tf.keras.models.load_model(a1.KERAS_MODEL['separable'].format(sd=args.seed), compile=False)
    new = rewrite(model)
    res = dict(meta=dict(tensorflow=tf.__version__, seed=args.seed, n_limit=args.n, calibration_windows=a1.N_CALIB, model='separable'),
               bn_diagnostics=bn_diagnostics(model), equivalence={}, variants={})

    # 1. Equivalence of the rewrite, in Keras (first 64 validation windows)
    X = sets['stead_val'][0][:64].astype(np.float32)
    d_keras = float(np.abs(model.predict(X, verbose=0) - new.predict(X, verbose=0)).max())
    res['equivalence']['keras_max_abs_diff'] = d_keras
    print(args.seed, 'keras max abs diff original vs rewritten:', d_keras, flush=True)
    assert d_keras < TOL_KERAS, f'rewrite is not equivalent (max abs diff {d_keras} >= {TOL_KERAS}); stop before any quantization'

    # 2. Float TFLite of the rewritten model (must equal Float32)
    blob = a1.build(new, gen, a1.ALL_OPS)
    res['variants']['float_rewritten'] = dict(ops=a1.op_summary(blob), **score_and_metrics(blob, sets, thr_fp32))
    del blob
    gc.collect()

    # 3. Full INT8: original (same-run reference) and rewritten
    for name, m in (('int8_all', model), ('int8_bn_as_dw', new)):
        blob = a1.build(m, gen, [])
        v = dict(ops=a1.op_summary(blob), tensors_with_per_axis_scales=multi_scale_tensors(blob), size_bytes=len(blob))
        v.update(score_and_metrics(blob, sets, thr_fp32))
        res['variants'][name] = v
        print(args.seed, name, 'auc', round(v['auc_test'], 4), 'F1 A', round(v['A_locked_float32_threshold']['f1'], 4),
              'F1 B', round(v['B_repicked_on_validation']['f1'], 4), flush=True)
        del blob
        gc.collect()

    # 4. Recovery fraction against the Float32 reference (the float TFLite of the rewritten model equals Float32 when equivalent)
    rec = {}
    for tag in ('A_locked_float32_threshold', 'B_repicked_on_validation'):
        f_fl = res['variants']['float_rewritten'][tag]['f1']
        f_all = res['variants']['int8_all'][tag]['f1']
        f_new = res['variants']['int8_bn_as_dw'][tag]['f1']
        loss = f_fl - f_all
        rec[tag] = dict(f1_float=f_fl, f1_int8_all=f_all, f1_int8_bn_as_dw=f_new, loss_points=100 * loss,
                        recovery_fraction=(f_new - f_all) / loss if loss > 1e-9 else None)
    res['recovery'] = rec
    res['meta']['seconds'] = round(time.time() - t0, 1)
    res['meta']['peak_rss_mb'] = round(wd.peak_mb)
    print(args.seed, 'recovery', {k: (None if v['recovery_fraction'] is None else round(v['recovery_fraction'], 3)) for k, v in rec.items()}, flush=True)
    if args.n:
        print('smoke test (--n): nothing saved')
        return
    json.dump(res, open(out_path, 'w'), indent=1)
    print('saved', out_path)


if __name__ == '__main__':
    main()
