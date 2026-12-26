"""Step A0 of the QAT study: replicate the single-channel separable baseline on STEAD validation and test.

What it does
    Re-evaluates three formats (Float32, 16x8, full INT8) of the EXISTING trained models (nothing is re-converted),
    picks the F1-maximizing threshold on STEAD validation for each model and format (the protocol of the companion
    earlier study), and compares the threshold and the test F1 with the stored values:
      Float32 and 16x8 : results/final/quant16x8_per_seed.json   (thr_fp32, thr_16x8, stead_test.*.f1)
      full INT8        : results/final/quantization_spectrum_3seed.json (1ch.<seed>.int8.thr, .quality.stead_test.f1)
    Pass criterion (fixed before running): |test F1 difference| <= 0.0005 (0.05 points) for every seed and format.
    If it fails, find the cause before moving on to step A1.

Safety
    A watchdog aborts the process above 4 GB resident memory. STEAD waveforms are read row by row with pread.

Usage
    python 01_a0_baseline_replication.py [--seeds 42 43 44] [--formats fp32 16x8 int8] [--n N] [--out FILE.json]
    --n N limits each set to its first N windows. This is only for load tests; the numbers must not be used as replication.
Output
    ../../results/qat/a0_baseline_replication.json (git-ignored)
Environment
    /opt/homebrew/Caskroom/miniforge/base/envs/tf-metal/bin/python (TensorFlow 2.15)
"""
import argparse
import gc
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _common import MODELS_DIR, FINAL, RESULTS_QAT, MemoryWatchdog, PreadArray  # noqa: E402

tf.config.set_visible_devices([], 'GPU')  # CPU only
from seismic_eval import config as C  # noqa: E402
from seismic_eval import windows as D  # noqa: E402
from seismic_eval import evaluation as ev  # noqa: E402


TOL = 0.0005  # 0.05 points of F1
KERAS_MODEL = os.path.join(MODELS_DIR, 'svariants', 's10_w1_seed{sd}.keras')
TFLITE = {'16x8': os.path.join(MODELS_DIR, 'final_16x8', 'seed{sd}.tflite'),
          'int8': os.path.join(MODELS_DIR, 'quant_spectrum', '1ch_int8_seed{sd}.tflite')}


def load_sets(n):
    """STEAD validation and test windows (locked evaluation start), flat windows dropped as in the main protocol."""
    meta = pd.read_csv(os.path.join(C.DATA_DIR, 'stead_meta.csv'), low_memory=False)
    z = PreadArray(os.path.join(C.DATA_DIR, 'stead_z.npy'))
    dropped = json.load(open(os.path.join(C.RESULTS_DIR, 'metrics.json')))['dropped_flat_windows']
    out = {}
    for name, split in (('stead_val', 'val'), ('stead_test', 'test')):
        m = meta[meta.split == split]
        m = m[~m.trace_name.isin(dropped[name])]
        if n:
            m = m.iloc[:n]
        out[name] = D.eval_windows(m, z)
        print(f'{name}: {len(m)} windows', flush=True)
    return out


def stored_reference(sd):
    """Threshold and test F1 stored by the earlier runs."""
    q = json.load(open(os.path.join(FINAL, 'quant16x8_per_seed.json')))[str(sd)]
    s = json.load(open(os.path.join(FINAL, 'quantization_spectrum_3seed.json')))['1ch'][str(sd)]['int8']
    return {'fp32': dict(thr=q['thr_fp32'], f1=q['stead_test']['fp32']['f1']),
            '16x8': dict(thr=q['thr_16x8'], f1=q['stead_test']['q16x8']['f1']),
            'int8': dict(thr=s['thr'], f1=s['quality']['stead_test']['f1'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--formats', nargs='+', default=['fp32', '16x8', 'int8'])
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(RESULTS_QAT, 'a0_baseline_replication.json'))
    args = ap.parse_args()

    wd = MemoryWatchdog()
    wd.start()
    sets = load_sets(args.n)
    (Xv, yv), (Xt, yt) = sets['stead_val'], sets['stead_test']
    res = dict(tensorflow=tf.__version__, os=platform.platform(), python=platform.python_version(), n_limit=args.n,
               tolerance_f1=TOL, calibration_windows=300, config_seed=C.SEED, seeds={})
    for sd in args.seeds:
        out = res['seeds'][str(sd)] = {}
        ref = stored_reference(sd)
        for fmt in args.formats:
            t0 = time.perf_counter()
            if fmt == 'fp32':
                model = tf.keras.models.load_model(KERAS_MODEL.format(sd=sd), compile=False)
                sv, st = ev.scores_keras(model, Xv), ev.scores_keras(model, Xt)
                del model
                tf.keras.backend.clear_session()
            else:
                path = TFLITE[fmt].format(sd=sd)
                sv, st = ev.scores_tflite(path, Xv), ev.scores_tflite(path, Xt)
            thr = ev.pick_threshold(yv, sv)
            m = ev.metrics(yt, (st >= thr).astype(int))
            d = m['f1'] - ref[fmt]['f1']
            out[fmt] = dict(threshold=thr, f1=m['f1'], recall=m['recall'], precision=m['precision'], fpr=m['fpr'],
                            stored_threshold=ref[fmt]['thr'], stored_f1=ref[fmt]['f1'], threshold_diff=thr - ref[fmt]['thr'],
                            f1_diff_points=100 * d, passed=bool(abs(d) <= TOL), seconds=round(time.perf_counter() - t0, 1),
                            peak_rss_mb=round(wd.peak_mb))
            print(sd, fmt, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out[fmt].items()}), flush=True)
            gc.collect()
    wd.stop()
    res['peak_rss_mb'] = round(wd.peak_mb)
    res['all_passed'] = all(f['passed'] for s in res['seeds'].values() for f in s.values())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    print('saved', args.out, '| peak RSS MB', res['peak_rss_mb'], '| all passed:', res['all_passed'])


if __name__ == '__main__':
    main()
