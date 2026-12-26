"""Step B19: do the diagnosis statements hold on datasets that played no part in it (INSTANCE, ETHZ, TXED)?

Ten separable seeds (42-51). Nothing is retrained and nothing is taken from the three datasets: the INT8 calibration uses the
same 300 STEAD training windows, the percentile is the one chosen on STEAD validation in B15, and the threshold of every model
is picked on STEAD validation. Models: float, int8 (stored calibrator ranges), true (true min/max), percentile,
equalization (all ranges, per-channel BN), mixed (E1+E2 in float).

What was already known when these rules were written (14 Dec 2026), so the test is not blind everywhere:
    - the companion study reports Float32 and INT8 of seeds 42-44 on INSTANCE, ETHZ and TXED;
    - Float32 of seeds 45-51 on these sets exists (results/final/metrics_per_seed.json).
INT8 of seeds 45-51 and every remedy on these sets had never been measured. Seeds 45-51 are therefore also reported alone.

Reading rules, fixed before any result of this script. Applied to each dataset separately.
    loss = F1(float) - F1(int8), in points. A seed collapses if loss >= 5.
    recovery(x) = (F1(x) - F1(int8)) / loss; seeds with loss < 2 are left out of recovery figures and listed (as in B17).
    R1 symptom       HOLDS if mean loss >= 5 and at least 8 of 10 seeds collapse; PARTLY if at least 5 collapse; else NO.
    R2 equalization  (unequal ranges are part of the cause) HOLDS if mean recovery >= 50%; FULL if >= 90% on every seed.
    R3 percentile    HOLDS if mean recovery >= 50%.
    R4 localisation  a seed passes if mixed recovers >= 75% (first half of the B16 rule; single-block runs are not repeated).
                     The paper's statement "does not hold across seeds" is CONFIRMED on the dataset if at least one seed
                     fails and CONTRADICTED if all pass.
    R5 true ranges   (correcting the ranges alone does little) HOLDS if mean recovery of 'true' < 50%.
A statement is written as holding across datasets only if it holds on all three; otherwise the paper names where it fails.
The rules are not changed after the results.

Gates (a seed is aborted if one fails): STEAD test F1 must repeat the stored B1/B15/B16 values within 0.05 point; Float32 F1 on
the three datasets must repeat metrics_per_seed.json within 0.1 point.

Usage: --prepare (cut the windows once), --seed N (one process per seed), --summary.
Output: ../../results/qat/b19_cross_seed<seed>.json and b19_cross_summary.json
"""
import argparse
import gc
import importlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from _common import FINAL, RESULTS_QAT, MemoryWatchdog, PreadArray  # noqa: E402

CROSS = ('instance', 'ethz', 'txed')
SEEDS = range(42, 52)
MODELS = ('float', 'int8', 'true', 'percentile', 'equalization', 'mixed')
CACHE = os.path.join(RESULTS_QAT, 'b19_windows')


def prepare():
    from seismic_eval import config as C
    from seismic_eval import windows as D
    os.makedirs(CACHE, exist_ok=True)
    dropped = json.load(open(os.path.join(C.RESULTS_DIR, 'metrics.json')))['dropped_flat_windows']
    for name in CROSS:
        meta = pd.read_csv(os.path.join(C.DATA_DIR, f'{name}_meta.csv'), low_memory=False)
        meta = meta[~meta.trace_name.isin(dropped.get(f'{name}_test', []))]
        X, y = D.eval_windows(meta, PreadArray(os.path.join(C.DATA_DIR, f'{name}_z.npy')))
        np.save(os.path.join(CACHE, f'{name}_X.npy'), X)
        np.save(os.path.join(CACHE, f'{name}_y.npy'), y)
        print(name, len(y), 'windows,', int((y == 1).sum()), 'earthquake', flush=True)
        del X
        gc.collect()


def run(seed, limit):
    import tensorflow as tf
    from sklearn.metrics import roc_auc_score
    from tensorflow.lite.python.convert import mlir_quantize
    a1 = importlib.import_module('02_a1_selective_float')
    a5 = importlib.import_module('07_a5_bn_as_depthwise')
    b1 = importlib.import_module('08_b1_activation_equalization')
    b9 = importlib.import_module('16_b9_layerwise')
    b15 = importlib.import_module('22_b15_percentile_calibration')
    b16 = importlib.import_module('23_b16_layerwise_calibration')  # also adapts b9.GROUPS to the original layer names
    ev = a1.ev

    out_path = os.path.join(RESULTS_QAT, f'b19_cross_seed{seed}.json')
    wd = MemoryWatchdog()
    wd.start()
    sets, train, z = a1.load_sets(limit)
    for name in CROSS:
        X, y = (np.load(os.path.join(CACHE, f'{name}_{k}.npy'), mmap_mode='r') for k in 'Xy')
        if limit:
            pick = np.r_[np.where(y == 1)[0][:limit], np.where(y == 0)[0][:limit]]
            X, y = X[pick], y[pick]
        sets[name] = (X, np.asarray(y))
    gen = a1.make_calibration(train, z)
    calib = [x[0] for x in gen()]
    b15_res = json.load(open(os.path.join(RESULTS_QAT, f'b15_percentile_seed{seed}.json')))
    b16_res = json.load(open(os.path.join(RESULTS_QAT, f'b16_layerwise_calibration_seed{seed}.json')))['configs']
    b1_res = json.load(open(os.path.join(RESULTS_QAT, f'b1_equalization_seed{seed}.json')))['variants']
    stored_f1 = lambda e: e['B_repicked_on_validation']['f1']
    stead_ref = dict(float=stored_f1(b16_res['float_all']), int8=stored_f1(b16_res['calibrator|int8_all']),
                     true=stored_f1(b16_res['true|int8_all']), percentile=stored_f1(b15_res['results'][b15_res['chosen']]),
                     equalization=stored_f1(b1_res['eq_all_perch_bn']), mixed=stored_f1(b16_res['calibrator|without:E1+E2']))
    cross_ref = json.load(open(os.path.join(FINAL, 'metrics_per_seed.json')))[str(seed)]['test']
    model = tf.keras.models.load_model(a1.KERAS_MODEL['separable'].format(sd=seed), compile=False)

    float_blob = a1.build(model, gen, a1.ALL_OPS)
    nodes = b9.node_groups(float_blob)
    stored = b16.calibrated_model(model, gen)
    values = b15.activation_values(stored, calib)
    true_stats = b15.clip_stats(stored, values, 100.0)
    del values
    gc.collect()

    def equalized():
        consumers, parents, children = b1.graph(model)
        maxima = b1.channel_max(model, np.concatenate(calib).astype(np.float32), parents)
        m = b1.equalize(model, b1.gains(maxima, consumers, model), consumers, children, ('dw', 'relu', 'bn'))
        return a1.build(a5.rewrite(m), gen, [])

    builders = dict(
        float=lambda: float_blob,
        int8=lambda: mlir_quantize(stored, denylisted_nodes=None),
        true=lambda: mlir_quantize(true_stats, denylisted_nodes=None),
        percentile=lambda: b15.build(model, gen, calib, float(b15_res['chosen']), {}),
        equalization=equalized,
        mixed=lambda: mlir_quantize(stored, denylisted_nodes=[x for g in ('E1', 'E2') for x in nodes[g]]))

    res = dict(meta=dict(seed=seed, percentile=b15_res['chosen'], n_limit=limit), models={})
    for name in MODELS:
        blob = builders[name]()
        Xv, yv = sets['stead_val']
        thr = ev.pick_threshold(yv, a1.scores_float_io(blob, Xv))
        entry = dict(threshold=thr)
        for ds in ('stead_test',) + CROSS:
            X, y = sets[ds]
            s = a1.scores_float_io(blob, X)
            m = ev.metrics(y, (s >= thr).astype(int))
            entry[ds] = dict(f1=m['f1'], fpr=m['fpr'], recall=m['recall'], auc=float(roc_auc_score(y, s)))
        res['models'][name] = entry
        print(seed, f'{name:13s}', ' '.join(f"{d[:6]} F1 {100 * entry[d]['f1']:5.1f} FPR {100 * entry[d]['fpr']:5.1f} |"
                                          for d in ('stead_test',) + CROSS), f'RSS {wd.peak_mb:.0f}', flush=True)
        if not limit:
            d = 100 * (entry['stead_test']['f1'] - stead_ref[name])
            assert abs(d) <= 0.05, f'{name}: STEAD F1 differs from the stored value by {d:.3f} points'
            if name == 'float':
                for ds in CROSS:
                    d = 100 * (entry[ds]['f1'] - cross_ref[f'{ds}_test']['f1'])
                    assert abs(d) <= 0.1, f'float on {ds}: differs from metrics_per_seed.json by {d:.3f} points'
            json.dump(res, open(out_path, 'w'), indent=1)
        del blob
        gc.collect()
    print('finished seed', seed, '| peak RSS MB', round(wd.peak_mb), flush=True)


def summary():
    from scipy import stats
    res = {s: json.load(open(os.path.join(RESULTS_QAT, f'b19_cross_seed{s}.json')))['models'] for s in SEEDS}
    assert all(len(r) == len(MODELS) for r in res.values())

    def interval(v):
        v = np.asarray(v, dtype=float)
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float('nan')
        return [float(v.mean()), float(v.mean() - half), float(v.mean() + half)]

    out = {}
    for ds in ('stead_test',) + CROSS:
        for label, seeds in (('42-51', list(SEEDS)), ('45-51', list(range(45, 52)))):
            f1 = {m: {s: 100 * res[s][m][ds]['f1'] for s in seeds} for m in MODELS}
            loss = {s: f1['float'][s] - f1['int8'][s] for s in seeds}
            usable = [s for s in seeds if loss[s] >= 2]
            rec = {m: [(f1[m][s] - f1['int8'][s]) / loss[s] for s in usable] for m in ('true', 'percentile', 'equalization', 'mixed')}
            d = dict(seeds=seeds, f1={m: interval(list(f1[m].values())) for m in MODELS},
                     fpr={m: interval([100 * res[s][m][ds]['fpr'] for s in seeds]) for m in MODELS},
                     auc={m: interval([res[s][m][ds]['auc'] for s in seeds]) for m in MODELS},
                     loss=interval(list(loss.values())), loss_per_seed=[round(loss[s], 1) for s in seeds],
                     collapse=sum(x >= 5 for x in loss.values()), left_out=[s for s in seeds if loss[s] < 2],
                     recovery={m: dict(mean_ci=interval(v), per_seed=[round(float(x), 3) for x in v], ge50=sum(x >= 0.5 for x in v),
                                       ge75=sum(x >= 0.75 for x in v), ge90=sum(x >= 0.9 for x in v), n=len(v)) for m, v in rec.items()})
            if label == '42-51':
                mean = {m: d['recovery'][m]['mean_ci'][0] for m in rec}
                d['rules'] = dict(
                    R1='HOLDS' if d['loss'][0] >= 5 and d['collapse'] >= 8 else 'PARTLY' if d['collapse'] >= 5 else 'NO',
                    R2='FULL' if d['recovery']['equalization']['ge90'] == len(usable) else 'HOLDS' if mean['equalization'] >= 0.5 else 'NO',
                    R3='HOLDS' if mean['percentile'] >= 0.5 else 'NO',
                    R4='CONFIRMED' if d['recovery']['mixed']['ge75'] < len(usable) else 'CONTRADICTED',
                    R5='HOLDS' if mean['true'] < 0.5 else 'NO')
            out[f'{ds}|{label}'] = d
            print(f"== {ds} seeds {label} | collapse {d['collapse']}/{len(seeds)} | loss {d['loss'][0]:.1f} | left out {d['left_out']}")
            print('   F1 ', ' '.join(f"{m} {d['f1'][m][0]:.1f}" for m in MODELS))
            print('   FPR', ' '.join(f"{m} {d['fpr'][m][0]:.1f}" for m in MODELS))
            for m in rec:
                r = d['recovery'][m]
                print(f"   recovery {m:13s} {r['mean_ci'][0]:.0%} ({r['mean_ci'][1]:.0%}..{r['mean_ci'][2]:.0%}) >=50% {r['ge50']}/{r['n']} >=75% {r['ge75']}/{r['n']}")
            if 'rules' in d:
                print('   rules', d['rules'])
    json.dump(out, open(os.path.join(RESULTS_QAT, 'b19_cross_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--n', type=int, default=0, help='smoke test: N windows per STEAD set and N per class elsewhere; nothing saved')
    args = ap.parse_args()
    if args.prepare:
        prepare()
    elif args.summary:
        summary()
    else:
        run(args.seed, args.n)
