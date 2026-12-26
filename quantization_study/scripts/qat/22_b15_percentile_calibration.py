"""Step B15: does percentile (or simply correct min/max) calibration recover the INT8 loss of the single-channel separable picker?

TensorFlow 2.15 has no percentile option. The converter runs as usual (calibrate, then MLIR quantize); between the two
steps the min/max stored for every activation tensor (model input included) is replaced by the [100-p, p] percentiles
of the values that tensor takes on the same 300 calibration windows. Weights and everything else are unchanged.

Configurations: 'calibrator' is the plain converter (control); 'p=...' uses ranges recomputed from the true tensor values.
The cross-check in the first smoke test showed that the TF 2.15 calibrator does NOT store the true min/max of several
tensors (for example the first ReLU output gets the range of the following batch-normalization MUL), so p = 100 (true
min/max) is a configuration of its own, not a copy of the control. It was added after that finding, before any F1.

Reading rules, fixed before any result:
- p in PERCENTILES.
- For each seed, p is chosen by F1 on STEAD VALIDATION (threshold also from validation); the test F1 of that p is the result.
- "recovered": at least 90% of the lost F1 (Float32 minus original INT8) returns on all three seeds;
  "partially recovered": mean of the three seeds at least 50%.

One seed per process. Output: ../../results/qat/b15_percentile_seed<seed>.json
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.lite.python import lite
from tensorflow.lite.tools import flatbuffer_utils as fbu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from _common import FINAL, RESULTS_QAT, MemoryWatchdog  # noqa: E402

a1 = importlib.import_module('02_a1_selective_float')
a5 = importlib.import_module('07_a5_bn_as_depthwise')

CONFIGS = ('calibrator', 100.0, 99.999, 99.99, 99.9, 99.0)
_quantize = lite._mlir_quantize


def activation_values(blob, calib):
    """Values of every non-constant float tensor that has calibration stats, pooled over the calibration windows."""
    model = fbu.convert_bytearray_to_object(bytearray(blob))
    model.signatureDefs = None
    graph = model.subgraphs[0]
    wanted = list(graph.inputs) + [int(o) for op in graph.operators for o in op.outputs]
    wanted = [i for i in wanted
              if graph.tensors[i].quantization is not None and graph.tensors[i].quantization.min is not None
              and len(graph.tensors[i].quantization.min) == 1]
    # Declare every wanted tensor as a model output so that the memory planner cannot overwrite it
    # (experimental_preserve_all_tensors returned overwritten buffers for this calibrated model).
    graph.outputs = [i for i in wanted if i not in list(graph.inputs)]
    it = tf.lite.Interpreter(model_content=bytes(fbu.convert_object_to_bytearray(model)),
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    values = {i: [] for i in wanted}
    for x in calib:
        it.set_tensor(it.get_input_details()[0]['index'], x)
        it.invoke()
        for i in wanted:
            values[i].append(it.get_tensor(i).astype(np.float32).ravel())
    return {i: np.concatenate(v) for i, v in values.items()}


def calibrator_mismatch(blob, values):
    """Every tensor whose stored range differs from the true one by more than 1% of the stored span."""
    tensors = fbu.convert_bytearray_to_object(bytearray(blob)).subgraphs[0].tensors
    out = []
    for i, v in values.items():
        q = tensors[i].quantization
        lo, hi = float(q.min[0]), float(q.max[0])
        span = max(hi - lo, 1e-6)
        if abs(v.max() - hi) > 0.01 * span or abs(v.min() - lo) > 0.01 * span:
            out.append(dict(tensor=int(i), stored=[lo, hi], true=[float(v.min()), float(v.max())]))
    return out


def clip_stats(blob, values, p):
    model = fbu.convert_bytearray_to_object(bytearray(blob))
    tensors = model.subgraphs[0].tensors
    for i, v in values.items():
        lo, hi = np.percentile(v, [100.0 - p, p])
        tensors[i].quantization.min = [float(lo)]
        tensors[i].quantization.max = [float(hi)]
    return bytes(fbu.convert_object_to_bytearray(model))


def build(model, gen, calib, p, cache):
    """INT8 model (float input/output) from the standard converter, with percentile ranges when p < 100."""
    def patched(blob, *args, **kwargs):
        if p != 'calibrator':
            if 'values' not in cache:
                cache['values'] = activation_values(blob, calib)
                cache['mismatch'] = calibrator_mismatch(blob, cache['values'])
            blob = clip_stats(blob, cache['values'], p)
        return _quantize(blob, *args, **kwargs)

    lite._mlir_quantize = patched
    try:
        return a1.build(model, gen, [])
    finally:
        lite._mlir_quantize = _quantize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n', type=int, default=0, help='limit windows per set (smoke test); nothing is saved')
    args = ap.parse_args()
    wd = MemoryWatchdog()
    wd.start()
    sets, train, z = a1.load_sets(args.n)
    gen = a1.make_calibration(train, z)
    calib = [x[0] for x in gen()]
    thr_fp32 = json.load(open(os.path.join(FINAL, 'quant16x8_per_seed.json')))[str(args.seed)]['thr_fp32']
    model = tf.keras.models.load_model(a1.KERAS_MODEL['separable'].format(sd=args.seed), compile=False)

    res, cache = {}, {}
    for p in CONFIGS:
        blob = build(model, gen, calib, p, cache)
        Xv, yv = sets['stead_val']
        sv = a1.scores_float_io(blob, Xv)
        thr = a5.ev.pick_threshold(yv, sv)
        r = a5.score_and_metrics(blob, sets, thr_fp32)
        r.update(val_f1=a5.ev.metrics(yv, (sv >= thr).astype(int))['f1'], size_bytes=len(blob), ops=a1.op_summary(blob))
        res[str(p)] = r
        b = r['B_repicked_on_validation']
        print(f"{args.seed} {str(p):<10} val F1 {r['val_f1']:.4f} | test F1 {b['f1']:.4f} FPR {b['fpr']:.3f} "
              f"recall {b['recall']:.3f} AUC {r['auc_test']:.4f}", flush=True)
    chosen = max((k for k in res if k != 'calibrator'), key=lambda k: res[k]['val_f1'])
    print('chosen on validation:', chosen, '| tensors with wrong stored range', len(cache['mismatch']), '| peak RSS MB', round(wd.peak_mb))
    if not args.n:
        json.dump(dict(chosen=chosen, n_tensors=len(cache["values"]), mismatch=cache.get('mismatch'), results=res),
                  open(os.path.join(RESULTS_QAT, f'b15_percentile_seed{args.seed}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
