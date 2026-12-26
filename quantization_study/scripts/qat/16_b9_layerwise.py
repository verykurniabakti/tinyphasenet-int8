"""Step B9: where does the INT8 error that remains after equalization arise, layer by layer?

Model: eq_all_perch_bn (B1), converted as in B1, with chosen operators kept in float through the TFLite
QuantizationDebugger (`denylisted_nodes`). Operators are grouped by the first layer name of their output tensor into 13
computational groups (E1..E5 encoder, T1..T4 transposed convolutions, K6..K8 decoder convolutions with their concatenation,
OUT). For every group k:
    upto     groups 1..k in INT8, the rest float (where the error builds up)
    only     only group k in INT8
    without  only group k in float
Threshold of each configuration picked on STEAD validation; F1, FPR and AUC on the STEAD test set.

Reading rule (fixed before any B9 number exists). Remaining loss = F1(all float) - F1(all INT8). A group is a 'source' if, on
all three seeds, keeping it float recovers at least 25% of the remaining loss, or the upto curve loses at least 25% of it at
that group. If no group qualifies, the remaining error is 'spread'.

Usage: python 16_b9_layerwise.py --seed 42
Output: ../../results/qat/b9_layerwise_seed<seed>.json (git-ignored; finished configurations are skipped on rerun)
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from _common import FINAL, RESULTS_QAT, MemoryWatchdog  # noqa: E402

a1 = importlib.import_module('02_a1_selective_float')
a5 = importlib.import_module('07_a5_bn_as_depthwise')
b1 = importlib.import_module('08_b1_activation_equalization')

GROUPS = [('E1', ['separable_conv1d', 'batch_normalization_asdw']),
          ('E2', ['separable_conv1d_1', 'batch_normalization_1_asdw']),
          ('E3', ['separable_conv1d_2', 'batch_normalization_2_asdw']),
          ('E4', ['separable_conv1d_3', 'batch_normalization_3_asdw']),
          ('E5', ['separable_conv1d_4', 'batch_normalization_4_asdw']),
          ('T1', ['conv1d_transpose', 'batch_normalization_5_asdw']),
          ('K6', ['concatenate', 'separable_conv1d_5']),
          ('T2', ['conv1d_transpose_1', 'batch_normalization_6_asdw']),
          ('K7', ['concatenate_1', 'separable_conv1d_6']),
          ('T3', ['conv1d_transpose_2', 'batch_normalization_7_asdw']),
          ('K8', ['concatenate_2', 'separable_conv1d_7']),
          ('T4', ['conv1d_transpose_3', 'batch_normalization_8_asdw']),
          ('OUT', ['prob_output'])]


def group_of(name):
    first = name.split(';')[0]
    if first.startswith('StatefulPartitionedCall'):     # the softmax output; its suffix differs between conversions
        return 'OUT'
    for g, layers in GROUPS:
        if any(f'/{l}/' in first or first == l for l in layers):
            return g
    return None


def node_groups(float_blob):
    """group -> output tensor names of its operators, read from the plain float model."""
    it = tf.lite.Interpreter(model_content=float_blob, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    td = {t['index']: t for t in it.get_tensor_details()}
    nodes = {g: [] for g, _ in GROUPS}
    for op in it._get_ops_details():
        if op['op_name'] in ('QUANTIZE', 'DEQUANTIZE', 'DELEGATE'):
            continue
        name = td[int(op['outputs'][0])]['name']
        g = group_of(name)
        assert g is not None, f'operator without group: {op["op_name"]} {name}'
        nodes[g].append(name)
    return nodes


def build(model, gen, deny_nodes):
    conc = tf.function(lambda x: model(x)).get_concrete_function(tf.TensorSpec([1, a1.C.WINDOW, 1], tf.float32))
    cv = tf.lite.TFLiteConverter.from_concrete_functions([conc], model)
    cv.optimizations = [tf.lite.Optimize.DEFAULT]
    cv.representative_dataset = gen
    if not deny_nodes:
        return cv.convert()
    opts = tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=list(deny_nodes))
    return tf.lite.experimental.QuantizationDebugger(converter=cv, debug_dataset=gen, debug_options=opts).get_nondebug_quantized_model()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    args = ap.parse_args()
    out_path = os.path.join(RESULTS_QAT, f'b9_layerwise_seed{args.seed}.json')
    wd = MemoryWatchdog()
    wd.start()
    sets, train, z = a1.load_sets(0)
    gen = a1.make_calibration(train, z)
    calib = np.concatenate([x[0] for x in gen()]).astype(np.float32)
    thr_fp32 = json.load(open(os.path.join(FINAL, 'quant16x8_per_seed.json')))[str(args.seed)]['thr_fp32']
    model = tf.keras.models.load_model(a1.KERAS_MODEL['separable'].format(sd=args.seed), compile=False)
    consumers, parents, children = b1.graph(model)
    g = b1.gains(b1.channel_max(model, calib, parents), consumers, model)
    model = a5.rewrite(b1.equalize(model, g, consumers, children, ('dw', 'relu', 'bn')))
    float_blob = a1.build(model, gen, a1.ALL_OPS)
    nodes = node_groups(float_blob)
    order = [n for n, _ in GROUPS]
    all_nodes = [x for n in order for x in nodes[n]]

    plan = [('float_all', []), ('int8_all', order)]
    for k, n in enumerate(order):
        plan += [(f'upto:{n}', order[:k + 1]), (f'only:{n}', [n]), (f'without:{n}', [m for m in order if m != n])]
    # Added after the seed-42 results (not part of the fixed rule): E1 and E2 together, each sufficient on its own there.
    plan += [('extra_without:E1+E2', [m for m in order if m not in ('E1', 'E2')]), ('extra_only:E1+E2', ['E1', 'E2'])]
    res = json.load(open(out_path)) if os.path.exists(out_path) else dict(meta=dict(seed=args.seed, operators={n: len(v) for n, v in nodes.items()}), configs={})
    for name, int8_groups in plan:
        if name in res['configs']:
            continue
        t0 = time.perf_counter()
        if name == 'float_all':
            blob = float_blob
        else:
            deny = [x for n in order if n not in int8_groups for x in nodes[n]]
            assert len(deny) == len(all_nodes) - sum(len(nodes[n]) for n in int8_groups)
            blob = build(model, gen, deny)
        r = a5.score_and_metrics(blob, sets, thr_fp32)
        r['ops'] = a1.op_summary(blob)
        res['configs'][name] = r
        b = r['B_repicked_on_validation']
        print(f"{args.seed} {name:12s} F1 {b['f1']:.4f} FPR {b['fpr']:.3f} AUC {r['auc_test']:.4f} {time.perf_counter() - t0:.0f}s RSS {wd.peak_mb:.0f}", flush=True)
        json.dump(res, open(out_path, 'w'), indent=1)
        del blob
        gc.collect()
    print('finished seed', args.seed, '| peak RSS MB', round(wd.peak_mb))


if __name__ == '__main__':
    main()
