"""Step B1: is the remaining INT8 loss caused by one activation scale being shared by channels of very different range?

Intervention (exact in float, no retraining): rescale every channel of an activation tensor so that all channels reach the
same maximum on the 300 calibration windows, and divide the weights of the consuming layer by the same factor. ReLU is
positive homogeneous and the other layers are linear, so the float output does not change (checked). Tensor families:
    dw    output of the depthwise part of each SeparableConv1D (compensated in its pointwise weights)
    relu  ReLU output of each convolution (compensated in the following BN, or in the following convolution)
    bn    output of each BatchNormalization (compensated in every consumer, also through concatenations)
Variants: the original model, per-channel BN constants (step A5), each family alone, all families, and all families with
per-channel BN constants.

Reading rule (fixed before any B1 number exists, same cut-offs as A5): 'recovers' if the recovered share of the INT8 loss is
>= 0.9 under both threshold protocols on all three seeds; 'partial' if the three-seed mean is >= 0.5; otherwise 'no effect'.

Usage: python 08_b1_activation_equalization.py --seed 42
Output: ../../results/qat/b1_equalization_seed<seed>.json (git-ignored)
"""
import argparse
import gc
import importlib
import json
import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import FINAL, RESULTS_QAT, MemoryWatchdog  # noqa: E402

a1 = importlib.import_module('02_a1_selective_float')
a5 = importlib.import_module('07_a5_bn_as_depthwise')

L = tf.keras.layers
MAX_GAIN = 1e3   # channels that are (almost) always zero are not amplified without limit


def graph(model):
    """consumers[name] = list of (consumer layer name, first input channel), following concatenations."""
    parents = {l.name: [p.name for n in l._inbound_nodes for p in tf.nest.flatten(n.inbound_layers)] for l in model.layers}
    children = {l.name: [c.name for c in model.layers if l.name in parents[c.name]] for l in model.layers}

    def follow(name, offset):
        out = []
        for c in children[name]:
            layer = model.get_layer(c)
            if isinstance(layer, L.Concatenate):
                before = parents[c][:parents[c].index(name)]
                off = offset + sum(model.get_layer(p).output_shape[-1] for p in before)
                out += follow(c, off)
            else:
                out.append((c, offset))
        return out

    return {l.name: follow(l.name, 0) for l in model.layers}, parents, children


def channel_max(model, X, parents):
    """Largest absolute value per channel of every dw, relu and bn tensor on the windows X."""
    names = [l.name for l in model.layers if isinstance(l, (L.SeparableConv1D, L.Conv1DTranspose, L.BatchNormalization))]
    inputs = {l.name: model.get_layer(parents[l.name][0]).output for l in model.layers if isinstance(l, L.SeparableConv1D)}
    outs = [model.get_layer(n).output for n in names] + list(inputs.values())
    fn = tf.function(tf.keras.Model(model.input, outs))
    best = {}
    for k in range(0, len(X), 50):
        vals = fn(tf.constant(X[k:k + 50]))
        cur = {}
        for n, v in zip(names, vals[:len(names)]):
            fam = 'bn' if isinstance(model.get_layer(n), L.BatchNormalization) else 'relu'
            cur[(fam, n)] = tf.reduce_max(tf.abs(v), axis=[0, 1]).numpy()
        for n, v in zip(inputs, vals[len(names):]):
            layer = model.get_layer(n)
            dk = layer.get_weights()[0]                                  # (kernel, in, 1)
            s = layer.strides[0]
            y = tf.nn.depthwise_conv2d(tf.expand_dims(v, 1), dk[None], [1, s, s, 1], layer.padding.upper())
            cur[('dw', n)] = tf.reduce_max(tf.abs(y), axis=[0, 1, 2]).numpy()
        for key, m in cur.items():
            best[key] = np.maximum(best.get(key, 0), m)
    return best


def gains(maxima, consumers, model):
    """Per-channel factor per tensor: target maximum / channel maximum. Tensors joined by a concatenation share the target."""
    target = {k: float(m.max()) for k, m in maxima.items()}
    groups = {}
    for (fam, n) in maxima:
        if fam == 'bn':
            for c, _ in consumers[n]:
                groups.setdefault(c, []).append((fam, n))
    changed = True
    while changed:
        changed = False
        for keys in groups.values():
            top = max(target[k] for k in keys)
            for k in keys:
                if target[k] < top:
                    target[k], changed = top, True
    return {k: np.minimum(target[k] / np.maximum(m, 1e-12), MAX_GAIN).astype(np.float32) for k, m in maxima.items()}


def equalize(model, g, consumers, children, families):
    new = tf.keras.models.clone_model(model)
    new.set_weights(model.get_weights())
    w = {l.name: l.get_weights() for l in model.layers if l.weights}

    def scale_input(consumer, offset, f):
        """Divide the weights that read input channels offset .. offset+len(f) by f."""
        layer = model.get_layer(consumer)
        sl = slice(offset, offset + len(f))
        if isinstance(layer, L.SeparableConv1D):
            w[consumer][0][:, sl, 0] /= f
        elif isinstance(layer, L.Conv1DTranspose):
            w[consumer][0][:, :, sl] /= f[None, None, :]
        elif isinstance(layer, L.Conv1D):
            w[consumer][0][:, sl, :] /= f[None, :, None]
        else:
            raise ValueError(consumer)

    for (fam, n), f in g.items():
        if fam not in families:
            continue
        layer = model.get_layer(n)
        if fam == 'dw':
            w[n][0][:, :, 0] *= f
            w[n][1] /= f[None, :, None]
        elif fam == 'relu':
            if isinstance(layer, L.SeparableConv1D):
                w[n][1] *= f
                w[n][2] *= f
            else:
                w[n][0] *= f[None, :, None]
                w[n][1] *= f
            for c in children[n]:
                if isinstance(model.get_layer(c), L.BatchNormalization):
                    w[c][0] /= f          # gamma
                    w[c][2] *= f          # moving mean
                else:
                    scale_input(c, 0, f)
        else:  # bn: gamma and beta up, consumers down
            w[n][0] *= f
            w[n][1] *= f
            for c, off in consumers[n]:
                scale_input(c, off, f)
    for name, weights in w.items():
        new.get_layer(name).set_weights(weights)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    args = ap.parse_args()
    out_path = os.path.join(RESULTS_QAT, f'b1_equalization_seed{args.seed}.json')
    wd = MemoryWatchdog()
    wd.start()
    sets, train, z = a1.load_sets(0)
    gen = a1.make_calibration(train, z)
    calib = np.concatenate([x[0] for x in gen()]).astype(np.float32)
    thr_fp32 = json.load(open(os.path.join(FINAL, 'quant16x8_per_seed.json')))[str(args.seed)]['thr_fp32']
    model = tf.keras.models.load_model(a1.KERAS_MODEL['separable'].format(sd=args.seed), compile=False)
    consumers, parents, children = graph(model)
    maxima = channel_max(model, calib, parents)
    g = gains(maxima, consumers, model)
    spread = {f'{fam}:{n}': float(m.max() / max(np.median(m), 1e-12)) for (fam, n), m in maxima.items()}
    X = sets['stead_val'][0][:64].astype(np.float32)
    ref = model.predict(X, verbose=0)

    res = dict(meta=dict(seed=args.seed, max_over_median_channel_max=spread), variants={})
    plan = [('int8_original', (), False), ('int8_perch_bn', (), True), ('eq_dw', ('dw',), False), ('eq_relu', ('relu',), False),
            ('eq_bn', ('bn',), False), ('eq_all', ('dw', 'relu', 'bn'), False), ('eq_all_perch_bn', ('dw', 'relu', 'bn'), True)]
    for name, fams, perch in plan:
        m = equalize(model, g, consumers, children, fams) if fams else model
        diff = float(np.abs(m.predict(X, verbose=0) - ref).max())
        assert diff < 1e-3, f'{name}: float output changed by {diff}'
        if perch:
            m = a5.rewrite(m)
        blob = a1.build(m, gen, [])
        v = dict(float_max_abs_diff=diff, **a5.score_and_metrics(blob, sets, thr_fp32))
        res['variants'][name] = v
        print(args.seed, f'{name:16s} diff {diff:.1e} AUC {v["auc_test"]:.4f} '
              f'F1 A {v["A_locked_float32_threshold"]["f1"]:.4f} F1 B {v["B_repicked_on_validation"]["f1"]:.4f}', flush=True)
        del blob
        gc.collect()
        json.dump(res, open(out_path, 'w'), indent=1)
    print('saved', out_path, '| peak RSS MB', round(wd.peak_mb))


if __name__ == '__main__':
    main()
