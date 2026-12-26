"""Step B2: largest channel maximum over median channel maximum of every ReLU output, separable and standard model.

Same 300 calibration windows as B1. A ratio of 1 means all channels share the 8-bit range equally; the median channel gets about
255 / ratio levels. Transposed convolutions are included. Output: ../../results/qat/b2_channel_ratio.json
"""
import importlib
import json
import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import RESULTS_QAT, MemoryWatchdog  # noqa: E402

a1 = importlib.import_module('02_a1_selective_float')

wd = MemoryWatchdog()
wd.start()
sets, train, z = a1.load_sets(1)
calib = np.concatenate([x[0] for x in a1.make_calibration(train, z)()]).astype(np.float32)
res = {}
for kind in ('separable', 'standard'):
    for seed in (42, 43, 44):
        model = tf.keras.models.load_model(a1.KERAS_MODEL[kind].format(sd=seed), compile=False)
        layers = [l for l in model.layers if getattr(getattr(l, 'activation', None), '__name__', '') == 'relu']
        fn = tf.function(tf.keras.Model(model.input, [l.output for l in layers]))
        best = [0] * len(layers)
        for k in range(0, len(calib), 50):
            for i, v in enumerate(fn(tf.constant(calib[k:k + 50]))):
                best[i] = np.maximum(best[i], tf.reduce_max(v, axis=[0, 1]).numpy())
        res[f'{kind}_{seed}'] = [dict(layer=l.name, channels=len(m), ratio=float(m.max() / max(np.median(m), 1e-12))) for l, m in zip(layers, best)]
        print(kind, seed, [round(r['ratio'], 1) for r in res[f'{kind}_{seed}']], flush=True)
json.dump(res, open(os.path.join(RESULTS_QAT, 'b2_channel_ratio.json'), 'w'), indent=1)
print('peak RSS MB', round(wd.peak_mb))
