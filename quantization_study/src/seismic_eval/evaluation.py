"""Window-level scoring and metrics (copied from eksperimen_phasenet_z_v2/04_evaluate.py; behaviour unchanged).

Kept: scores_keras, scores_tflite, pick_threshold, metrics. The STA/LTA scorer and the bootstrap intervals of the legacy
file are not used by seismic_eval and were not copied.
"""
import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_recall_curve


def scores_keras(model, X):
    return model.predict(X, batch_size=256, verbose=0)[:, :, 0].max(axis=1)


def scores_tflite(path, X):
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    in_s, in_zp = inp['quantization']
    out_s, out_zp = out['quantization']
    info = np.iinfo(inp['dtype'])                  # int8 (full INT8) or int16 (16x8)
    s = np.empty(len(X), dtype=np.float32)
    for k in range(len(X)):
        q = np.clip(np.round(X[k:k + 1] / in_s) + in_zp, info.min, info.max).astype(inp['dtype'])
        it.set_tensor(inp['index'], q)
        it.invoke()
        o = (it.get_tensor(out['index']).astype(np.float32) - out_zp) * out_s
        s[k] = o[0, :, 0].max()
    return s


def pick_threshold(y, s):
    """F1-maximising threshold on validation; decision rule: score >= threshold (same as precision_recall_curve)."""
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.argmax(f1)])


def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                accuracy=(tp + tn) / len(y), fpr=fp / (fp + tn) if fp + tn else 0.0,
                tp=tp, fp=fp, tn=tn, fn=fn)
