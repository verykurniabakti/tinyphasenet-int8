"""Step QAT feasibility: can a quantization-aware fine-tuned separable model be exported to a REAL INT8 TFLite model that behaves as simulated?

Why a custom simulation
    The standard QAT library does not support this model (SeparableConv1D, Conv1DTranspose, and BatchNormalization that stands alone
    after the ReLU). The findings of steps A1 and A2 point at the activation outputs and at the batch-normalization (BN) scale and
    shift constants, which TFLite quantizes with one scale per tensor. This script therefore simulates exactly those quantizers:
      * 8-bit fake quantization (asymmetric, one range per tensor, exponential-moving-average range) after the input, after every
        convolution, transposed convolution, concatenation and BN operator, with a fixed [0, 255/256] range after the softmax;
      * BN written as the two operators TFLite uses, x*scale then +shift, with the scale and shift constants fake-quantized
        symmetrically (one range per tensor) and the MUL and ADD outputs fake-quantized.
    Convolution kernels are NOT fake-quantized during training (they are per-channel int8 and were harmless in the standard model);
    they are quantized by the final real conversion. BN statistics are frozen during the fine-tuning.

Procedure
    1. Wrap the trained float model with the quantizers and check that, with the quantizers bypassed, it reproduces the original
       outputs (guards against wrapper mistakes).
    2. Calibrate the ranges on random training windows. Evaluate the simulated model BEFORE training and compare it with the real
       INT8 TFLite model of the original weights (does the simulation predict the real model?).
    3. Fine-tune with the original loss on random training windows (Adam, constant learning rate).
    4. Evaluate the simulated model after training. Export the weights to the original float architecture, convert to a real
       full-integer TFLite model (same 300-window representative dataset as the main study) and evaluate it.

Feasibility criteria (fixed before running)
    C1 simulation fidelity (before training): |F1 simulated - F1 real INT8| <= 3 points and decision agreement >= 90%.
    C2 QAT works in simulation: F1 of the simulated model after training >= 0.93 (float: 0.967; INT8 without QAT: 0.824).
    C3 export fidelity (after training): |F1 simulated - F1 real INT8| <= 2 points and decision agreement >= 95%.
    C4 (added after a smoke test showed that C1 and C3 measure how well the simulation predicts the real model, not whether the real
       model improves; decision agreement at the threshold of the real model is also very sensitive to that threshold):
       the REAL INT8 model exported after training reaches F1 >= 0.93 on STEAD test (float 0.967; INT8 without QAT 0.824).
    Extra diagnostics (not criteria): ROC AUC, rank correlation of the scores and decision agreement at each model's own threshold.

Safety
    A watchdog aborts above 4 GB resident memory; STEAD waveforms are read with pread; CPU only.

Usage
    python 04_qat_feasibility.py [--seed 42] [--steps 1500] [--lr 1e-4] [--n-eval N]   (--n-eval limits the evaluation windows: smoke tests only)
Output
    ../../results/qat/qat_feasibility_seed<seed>_lr<lr>_steps<steps>.json and the real INT8 model (same tag, .tflite) (git-ignored)
Environment
    /opt/homebrew/Caskroom/miniforge/base/envs/tf-metal/bin/python (TensorFlow 2.15)
"""
import argparse
import importlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import MODELS_DIR, RESULTS_QAT, MemoryWatchdog, PreadArray  # noqa: E402

tf.config.set_visible_devices([], 'GPU')
from seismic_eval import config as C  # noqa: E402
from seismic_eval import windows as D  # noqa: E402
from seismic_eval import evaluation as ev  # noqa: E402
from seismic_eval.sequences import TrainSequence  # noqa: E402

_spec = importlib.util.spec_from_file_location('a1', os.path.join(os.path.dirname(os.path.abspath(__file__)), '02_a1_selective_float.py'))
a1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a1)  # reuse load_sets and make_calibration (the module's main() is guarded)

L = tf.keras.layers
KERAS_MODEL = os.path.join(MODELS_DIR, 'svariants', 's10_w1_seed{sd}.keras')
INT8_PTQ = os.path.join(MODELS_DIR, 'quant_spectrum', '1ch_int8_seed{sd}.tflite')


class Quant:
    bypass = False  # when True every quantizer returns its input unchanged (wrapper test only)
    tap = None      # when a list, every quantizer appends (input, output) to it in execution order (diagnosis only, eager mode)
    bn_standard = False  # True: batch normalization uses batch statistics in training and updates the moving statistics
    ema = False          # True: activation ranges follow a moving average of the batch ranges in training (not for tied quantizers)


class ActQuant(L.Layer):
    """8-bit asymmetric fake quantization with one range per tensor. The range is the min and max over the calibration batches and is then frozen
    (a quantizer shared by several tensors therefore gets the union of their ranges, as TFLite does for concatenation)."""

    def __init__(self, fixed_range=None, **kw):
        super().__init__(**kw)
        self.fixed_range, self.calibrating, self.ema_ok, self.decay = fixed_range, False, True, 0.99

    def build(self, input_shape):
        lo, hi = self.fixed_range or (-1.0, 1.0)
        self.mn = self.add_weight(name='mn', shape=(), initializer=tf.constant_initializer(lo), trainable=False)
        self.mx = self.add_weight(name='mx', shape=(), initializer=tf.constant_initializer(hi), trainable=False)
        self.seen = self.add_weight(name='seen', shape=(), initializer='zeros', trainable=False)

    def call(self, x, training=None):
        if Quant.bypass:
            if Quant.tap is not None:
                Quant.tap.append((x, x))
            return x
        if self.fixed_range is None:
            bmin, bmax = tf.stop_gradient(tf.reduce_min(x)), tf.stop_gradient(tf.reduce_max(x))
            if self.calibrating:  # eager passes only: running min and max over the calibration batches
                first = self.seen < 0.5
                self.mn.assign(tf.where(first, bmin, tf.minimum(self.mn, bmin)))
                self.mx.assign(tf.where(first, bmax, tf.maximum(self.mx, bmax)))
                self.seen.assign(1.0)
            elif training and Quant.ema and self.ema_ok:  # moving average of the range while the weights change
                self.mn.assign(self.decay * self.mn + (1.0 - self.decay) * bmin)
                self.mx.assign(self.decay * self.mx + (1.0 - self.decay) * bmax)
        mn = tf.minimum(self.mn, 0.0)  # the range must contain zero, as in TFLite
        mx = tf.maximum(tf.maximum(self.mx, 0.0), mn + 1e-6)
        out = tf.quantization.fake_quant_with_min_max_vars(x, mn, mx, num_bits=8, narrow_range=False)
        if Quant.tap is not None:
            Quant.tap.append((x, out))
        return out


def fq_sym(v):
    """Symmetric 8-bit fake quantization with one range per tensor (the way TFLite stores constants)."""
    if Quant.bypass:
        return v
    m = tf.maximum(tf.reduce_max(tf.abs(v)), 1e-8)
    return tf.quantization.fake_quant_with_min_max_vars(v, -m, m, num_bits=8, narrow_range=True)


def fq_channel(w):
    """Symmetric 8-bit fake quantization per output channel (last axis), the way TFLite stores convolution kernels."""
    if Quant.bypass:
        return w
    axes = list(range(len(w.shape) - 1))
    m = tf.maximum(tf.reduce_max(tf.abs(w), axis=axes), 1e-8)
    return tf.quantization.fake_quant_with_min_max_vars_per_channel(w, -m, m, num_bits=8, narrow_range=True)


class QSep(L.Layer):
    """SeparableConv1D written as the two operators TFLite uses (depthwise, then 1x1 convolution with bias and ReLU), with the
    depthwise output quantized as its own tensor, the kernels fake-quantized per channel, and the output quantized."""

    def __init__(self, inner, aq_out=None, **kw):
        super().__init__(**kw)
        self.inner, self.aq_dw, self.aq = inner, ActQuant(), aq_out or ActQuant()

    def build(self, input_shape):
        self.inner.build(input_shape)  # creates the kernels; the inner layer's own call is never used
        super().build(input_shape)

    def call(self, x, training=None):
        s = self.inner
        k, cin, mult = s.depthwise_kernel.shape
        # Layout as in Keras: time on the first spatial axis, width 1, so the strides in both spatial axes are equal.
        dw = tf.reshape(fq_channel(tf.reshape(s.depthwise_kernel, (k, cin * mult))), (k, 1, cin, mult))
        pw = fq_channel(tf.expand_dims(s.pointwise_kernel, 0))  # (1, cin*mult, filters) -> (1, 1, cin*mult, filters) after the next line
        pw = tf.reshape(pw, (1, 1, cin * mult, -1))
        st = s.strides[0]
        y = tf.nn.depthwise_conv2d(tf.expand_dims(x, 2), dw, strides=[1, st, st, 1], padding=s.padding.upper())
        y = self.aq_dw(y, training=training)
        y = tf.nn.conv2d(y, pw, strides=1, padding='VALID') + s.bias
        y = tf.squeeze(tf.nn.relu(y), 2)
        return self.aq(y, training=training)


class QTrans(L.Layer):
    """Conv1DTranspose with its kernel fake-quantized per output channel and its output quantized (ReLU fused, as in TFLite)."""

    def __init__(self, inner, aq_out=None, **kw):
        super().__init__(**kw)
        self.inner, self.aq = inner, aq_out or ActQuant()

    def build(self, input_shape):
        self.inner.build(input_shape)
        super().build(input_shape)

    def call(self, x, training=None):
        s = self.inner
        k = s.kernel  # (width, filters, in_channels)
        kq = tf.transpose(fq_channel(tf.transpose(k, (0, 2, 1))), (0, 2, 1))
        st = s.strides[0]
        out_shape = tf.stack([tf.shape(x)[0], x.shape[1] * st, k.shape[1]])
        y = tf.nn.conv1d_transpose(x, kq, out_shape, strides=st, padding=s.padding.upper())
        return self.aq(tf.nn.relu(y + s.bias), training=training)


class QOut(L.Layer):
    """Output convolution: kernel quantized per channel, the logits quantized as their own tensor, then softmax, then the fixed-range output."""

    def __init__(self, inner, **kw):
        super().__init__(**kw)
        self.inner, self.aq_logit, self.aq = inner, ActQuant(), ActQuant(fixed_range=(0.0, 255.0 / 256.0))

    def build(self, input_shape):
        self.inner.build(input_shape)
        super().build(input_shape)

    def call(self, x, training=None):
        s = self.inner
        y = tf.nn.conv1d(x, fq_channel(s.kernel), stride=1, padding='VALID') + s.bias
        y = self.aq_logit(y, training=training)
        return self.aq(tf.nn.softmax(y), training=training)


class QWrap(L.Layer):
    """A layer followed by an activation quantizer."""

    def __init__(self, inner, fixed_range=None, aq=None, **kw):
        super().__init__(**kw)
        self.inner, self.aq = inner, aq or ActQuant(fixed_range)

    def call(self, x, training=None):
        return self.aq(self.inner(x), training=training)


class QBN(L.Layer):
    """Batch normalization (frozen statistics) written as MUL then ADD with quantized constants and quantized outputs."""

    def __init__(self, inner, aq_out=None, **kw):
        super().__init__(**kw)
        self.inner, self.aq1, self.aq2 = inner, ActQuant(), aq_out or ActQuant()

    def build(self, input_shape):
        self.inner.build(input_shape)
        super().build(input_shape)

    def call(self, x, training=None):
        b = self.inner
        if training and Quant.bn_standard and not Quant.bypass:
            mean, var = tf.nn.moments(x, axes=[0, 1])
            b.moving_mean.assign(0.99 * b.moving_mean + 0.01 * tf.stop_gradient(mean))
            b.moving_variance.assign(0.99 * b.moving_variance + 0.01 * tf.stop_gradient(var))
        else:
            mean, var = b.moving_mean, b.moving_variance
        s = b.gamma * tf.math.rsqrt(var + b.epsilon)
        t = b.beta - mean * s
        y = self.aq1(x * fq_sym(s), training=training)
        return self.aq2(y + fq_sym(t), training=training)


def build_qat(model):
    # TFLite gives every input of a concatenation and its output the SAME quantization range: tie them to one quantizer.
    tie = {}
    for layer in model.layers:
        if isinstance(layer, L.Concatenate):
            shared = ActQuant(name='q_tied_' + layer.name)
            shared.ema_ok = False  # the union range of a concatenation is set by calibration only
            tie[layer.name] = shared
            for src in layer.inbound_nodes[0].inbound_layers:
                tie[src.name] = shared

    def clone_fn(layer):
        inner = layer.__class__.from_config(layer.get_config())
        if isinstance(layer, L.BatchNormalization):
            return QBN(inner, aq_out=tie.get(layer.name), name='q_' + layer.name)
        if isinstance(layer, L.SeparableConv1D):
            return QSep(inner, aq_out=tie.get(layer.name), name='q_' + layer.name)
        if isinstance(layer, L.Conv1DTranspose):
            return QTrans(inner, aq_out=tie.get(layer.name), name='q_' + layer.name)
        if layer.name == 'prob_output':
            return QOut(inner, name='q_' + layer.name)
        return QWrap(inner, (0.0, 255.0 / 256.0) if layer.name == 'prob_output' else None, aq=tie.get(layer.name), name='q_' + layer.name)
    core = tf.keras.models.clone_model(model, clone_function=clone_fn)
    inp = tf.keras.Input(model.input_shape[1:], name='qat_input')
    qin = ActQuant(name='q_input')
    q = tf.keras.Model(inp, core(qin(inp)), name='qat_model')
    for ql in core.layers:
        if isinstance(ql, (QWrap, QBN, QSep, QTrans, QOut)):
            ql.inner.set_weights(model.get_layer(ql.name[2:]).get_weights())
    return q, core, qin


def export_float(model, core):
    fl = tf.keras.models.clone_model(model)
    for ql in core.layers:
        if isinstance(ql, (QWrap, QBN, QSep, QTrans, QOut)):
            fl.get_layer(ql.name[2:]).set_weights(ql.inner.get_weights())
    return fl


def all_quantizers(q):
    out = []
    def walk(layer):
        if isinstance(layer, ActQuant):
            out.append(layer)
        for sub in getattr(layer, 'layers', []):
            walk(sub)
        for attr in ('aq', 'aq1', 'aq2', 'aq_dw', 'aq_logit'):
            if hasattr(layer, attr):
                out.append(getattr(layer, attr))
    walk(q)
    return list({id(a): a for a in out}.values())


def diagnostics(yt, s_sim, s_real, thr_sim, thr_real):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    return dict(auc_simulated=float(roc_auc_score(yt, s_sim)), auc_real=float(roc_auc_score(yt, s_real)),
                spearman_sim_vs_real=float(spearmanr(s_sim, s_real).correlation),
                agreement_at_own_thresholds=float(np.mean((s_sim >= thr_sim) == (s_real >= thr_real))))


def f1_at_val_threshold(yv, sv, yt, st):
    thr = ev.pick_threshold(yv, sv)
    m = ev.metrics(yt, (st >= thr).astype(int))
    return thr, m


def to_int8(model, gen):
    conc = tf.function(lambda x: model(x)).get_concrete_function(tf.TensorSpec([1, C.WINDOW, 1], tf.float32))
    cv = tf.lite.TFLiteConverter.from_concrete_functions([conc], model)
    cv.optimizations = [tf.lite.Optimize.DEFAULT]
    cv.representative_dataset = gen
    cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    cv.inference_input_type = tf.int8
    cv.inference_output_type = tf.int8
    return cv.convert()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--n-eval', type=int, default=0)
    ap.add_argument('--calib', choices=['gen300', 'train1280'], default='gen300',
                    help='ranges calibrated on the same 300 windows as the converter (default) or on 20 batches of 64 training windows')
    ap.add_argument('--bn', choices=['frozen', 'standard'], default='standard', help='batch normalization during fine-tuning')
    ap.add_argument('--ranges', choices=['frozen', 'ema'], default='ema', help='activation ranges during fine-tuning')
    ap.add_argument('--fidelity-only', action='store_true', help='stop after the simulation-versus-real comparison before training')
    args = ap.parse_args()
    wd = MemoryWatchdog()
    wd.start()
    Quant.bn_standard, Quant.ema = args.bn == 'standard', args.ranges == 'ema'
    res = dict(seed=args.seed, steps=args.steps, lr=args.lr, n_eval=args.n_eval, calib=args.calib, bn=args.bn, ranges=args.ranges,
               tensorflow=tf.__version__, criteria={})
    t_all = time.perf_counter()

    sets, train, z = a1.load_sets(args.n_eval)
    (Xv, yv), (Xt, yt) = sets['stead_val'], sets['stead_test']
    gen = a1.make_calibration(train, z)
    meta_all = __import__('pandas').read_csv(os.path.join(C.DATA_DIR, 'stead_meta.csv'), low_memory=False)
    seq = TrainSequence(meta_all[meta_all.split == 'train'], PreadArray(os.path.join(C.DATA_DIR, 'stead_z.npy')), seed=args.seed)

    model = tf.keras.models.load_model(KERAS_MODEL.format(sd=args.seed), compile=False)
    sc = lambda m, X: ev.scores_keras(m, X)
    s_fv, s_ft = sc(model, Xv), sc(model, Xt)
    res['float'] = dict(zip(('threshold', 'metrics'), f1_at_val_threshold(yv, s_fv, yt, s_ft)))

    # 1. wrapper test
    q, core, qin = build_qat(model)
    Quant.bypass = True
    d = float(np.max(np.abs(q(Xv[:8], training=False).numpy() - model(Xv[:8], training=False).numpy())))
    Quant.bypass = False
    res['wrapper_max_abs_diff'] = d
    print(f'wrapper test: max |qat(bypass) - original| = {d:.2e}', flush=True)
    assert d < 1e-4, 'the wrapped model does not reproduce the original; stop'

    # 2. calibration, then the simulation versus the real INT8 model of the original weights
    quants = all_quantizers(q)
    for a in quants:
        a.calibrating = True
    if args.calib == 'gen300':
        cal = np.concatenate([w[0] for w in gen()], axis=0)  # the 300 windows the converter uses
        for b in range(0, len(cal), 50):
            q(cal[b:b + 50], training=False)
    else:
        for b in range(20):
            q(seq[b][0], training=False)
    for a in quants:
        a.calibrating = False
    print(f'{len(quants)} quantizers calibrated', flush=True)
    s_qv, s_qt = sc(q, Xv), sc(q, Xt)
    thr0, m0 = f1_at_val_threshold(yv, s_qv, yt, s_qt)
    p_v, p_t = ev.scores_tflite(INT8_PTQ.format(sd=args.seed), Xv), ev.scores_tflite(INT8_PTQ.format(sd=args.seed), Xt)
    thr_p, mp = f1_at_val_threshold(yv, p_v, yt, p_t)
    agree0 = float(np.mean((s_qt >= thr_p) == (p_t >= thr_p)))
    res['before_training'] = dict(simulated=dict(threshold=thr0, **m0), real_int8_original=dict(threshold=thr_p, **mp), decision_agreement=agree0,
                                  mean_abs_score_diff=float(np.mean(np.abs(s_qt - p_t))))
    c1 = abs(m0['f1'] - mp['f1']) <= 0.03 and agree0 >= 0.90
    res['before_training']['diagnostics'] = diagnostics(yt, s_qt, p_t, thr0, thr_p)
    res['criteria']['C1_simulation_fidelity'] = bool(c1)
    dg = res['before_training']['diagnostics']
    print(f"before training: simulated F1 {m0['f1']:.4f} | real INT8 (original weights) F1 {mp['f1']:.4f} | agreement {agree0:.3f} | "
          f"AUC sim {dg['auc_simulated']:.3f} real {dg['auc_real']:.3f} | spearman {dg['spearman_sim_vs_real']:.2f} | C1 {c1}", flush=True)
    tag = f'seed{args.seed}_lr{args.lr:g}_steps{args.steps}_cal{args.calib}_bn{args.bn}_rg{args.ranges}' + (f'_n{args.n_eval}' if args.n_eval else '')
    if args.fidelity_only:
        wd.stop()
        res['peak_rss_mb'] = round(wd.peak_mb)
        json.dump(res, open(os.path.join(RESULTS_QAT, f'qat_fidelity_{tag}.json'), 'w'), indent=1)
        print('saved fidelity | peak RSS MB', res['peak_rss_mb'])
        return

    # 3. fine-tune
    q.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss='categorical_crossentropy')
    t0 = time.perf_counter()
    hist = q.fit(seq, steps_per_epoch=args.steps, epochs=1, verbose=0)
    res['train_seconds'] = round(time.perf_counter() - t0, 1)
    res['train_loss'] = float(hist.history['loss'][-1])
    print(f"fine-tuned {args.steps} steps in {res['train_seconds']} s, final loss {res['train_loss']:.4f}", flush=True)

    # 4. simulated model after training, then the real export
    s_qv, s_qt = sc(q, Xv), sc(q, Xt)
    thr1, m1 = f1_at_val_threshold(yv, s_qv, yt, s_qt)
    fl = export_float(model, core)
    s_xv, s_xt = sc(fl, Xv), sc(fl, Xt)
    thr_x, mx = f1_at_val_threshold(yv, s_xv, yt, s_xt)  # exported float weights without any quantization
    blob = to_int8(fl, gen)
    path = os.path.join(RESULTS_QAT, f'qat_{tag}_int8.tflite')
    os.makedirs(RESULTS_QAT, exist_ok=True)
    open(path, 'wb').write(blob)
    r_v, r_t = ev.scores_tflite(path, Xv), ev.scores_tflite(path, Xt)
    thr_r, mr = f1_at_val_threshold(yv, r_v, yt, r_t)
    agree1 = float(np.mean((s_qt >= thr_r) == (r_t >= thr_r)))
    res['after_training'] = dict(simulated=dict(threshold=thr1, **m1), exported_float_no_quantization=dict(threshold=thr_x, **mx),
                                 real_int8_exported=dict(threshold=thr_r, bytes=len(blob), **mr), decision_agreement=agree1,
                                 mean_abs_score_diff=float(np.mean(np.abs(s_qt - r_t))))
    c2 = m1['f1'] >= 0.93
    c3 = abs(m1['f1'] - mr['f1']) <= 0.02 and agree1 >= 0.95
    c4 = mr['f1'] >= 0.93
    res['after_training']['diagnostics'] = diagnostics(yt, s_qt, r_t, thr1, thr_r)
    res['criteria'].update(C2_qat_works_in_simulation=bool(c2), C3_export_fidelity=bool(c3), C4_real_int8_after_qat=bool(c4))
    print(f"after training : simulated F1 {m1['f1']:.4f} | exported float (no quantization) F1 {mx['f1']:.4f} | real INT8 F1 {mr['f1']:.4f} (thr {thr_r:.4f}) "
          f"| agreement {agree1:.3f}", flush=True)
    print('criteria:', res['criteria'], flush=True)
    wd.stop()
    res['peak_rss_mb'], res['total_seconds'] = round(wd.peak_mb), round(time.perf_counter() - t_all)
    json.dump(res, open(os.path.join(RESULTS_QAT, f'qat_feasibility_{tag}.json'), 'w'), indent=1)
    print('saved | peak RSS MB', res['peak_rss_mb'], '| total s', res['total_seconds'])


if __name__ == '__main__':
    main()
