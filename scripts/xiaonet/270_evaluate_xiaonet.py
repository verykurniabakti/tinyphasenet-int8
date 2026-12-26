"""Step 270: evaluate XiaoNet (trained with 269_train_xiaonet.py) with the SAME PROTOCOL as our three-channel models
(branch '3ch' of 90_eval_ablation_final.py): filtered windows, window score = maximum over time of the P output,
maximum-F1 threshold chosen on STEAD validation, the same flat-window quality control, test sets STEAD, INSTANCE, ETHZ and TXED,
P and S pick rates (tolerances 0.1 s and 0.5 s) on STEAD test and TXED.

The only difference: XiaoNet has a sigmoid output (not softmax); the score is still the maximum over time of channel 0 (P).
Usage (from the repository root, PYTHONPATH=scripts/core:scripts/pipeline): python3 scripts/xiaonet/270_evaluate_xiaonet.py <model.keras> [<model.keras> ...]
Output: results/xiaonet/eval_xiaonet.json
Memory guard: stops cleanly if the process footprint exceeds 4096 MB or the swap in use exceeds SWAP_MAX_MB.
"""
import os, sys, gc, re, json, subprocess, importlib
import numpy as np
import pandas as pd
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')

import config as C
import data3ch as D3
from xiaonet_keras import hard_swish

ev = importlib.import_module('04_evaluate')
paths = [p for p in sys.argv[1:] if os.path.exists(p)]
assert paths, 'no recognised model file'
SWAP_MAX_MB = 14000
FOOTPRINT_LIMIT_MB = 4096
SET_NAMES = ['stead_val', 'stead_test', 'instance_test', 'ethz_test', 'txed_test']
OUT = os.path.join(C.RESULTS_DIR, 'xiaonet'); os.makedirs(OUT, exist_ok=True)


def footprint_mb():
    try:
        out = subprocess.run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r'Footprint:\s*([0-9.]+)\s*(KB|MB|GB)', out)
        v = float(m.group(1)); return v / 1024.0 if m.group(2) == 'KB' else v * 1024.0 if m.group(2) == 'GB' else v
    except Exception:
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True).stdout.strip()
        return int(out) / 1024.0 if out else 0.0


def guard(where):
    used = float(subprocess.check_output(['sysctl', '-n', 'vm.swapusage']).decode().split('used =')[1].split('M')[0])
    fp = footprint_mb()
    print(f'  [{where}] footprint {fp:.0f} MB, swap {used:.0f} MB', flush=True)
    if used > SWAP_MAX_MB or fp > FOOTPRINT_LIMIT_MB:
        print(f'[GUARD] stopped at {where}: footprint {fp:.0f} MB, swap {used:.0f} MB', flush=True)
        sys.exit(2)


rng = np.random.default_rng(C.SEED)
dropped = json.load(open(os.path.join(C.RESULTS_DIR, 'metrics.json')))['dropped_flat_windows']
stead, sz = D3.load_stead3(); inst, iz = D3.load_instance3(); ethz, ez = D3.load_ethz3()
txz = np.load(os.path.join(C.DATA_DIR, 'txed_enz.npy'), mmap_mode='r')
txm = pd.read_csv(os.path.join(C.DATA_DIR, 'txed_meta.csv'), low_memory=False)
SETS = {'stead_val': (stead[stead.split == 'val'], sz), 'stead_test': (stead[stead.split == 'test'], sz),
        'instance_test': (inst, iz), 'ethz_test': (ethz, ez), 'txed_test': (txm, txz)}
for n in SET_NAMES[:4]:
    m, z = SETS[n]; SETS[n] = (m[~m.trace_name.isin(dropped[n])], z)


def curves(model, X):
    pr = np.concatenate([model(X[i:i + 128], training=False).numpy() for i in range(0, len(X), 128)])
    return pr[:, :, 0].max(axis=1), pr[:, :, 0].argmax(axis=1), pr[:, :, 1].argmax(axis=1)


models = [tf.keras.models.load_model(p, compile=False, custom_objects={'hard_swish': hard_swish}) for p in paths]
raw = [{} for _ in paths]
for n in SET_NAMES:
    guard('set ' + n)
    X = D3.eval_windows3(SETS[n][0], SETS[n][1], prefilter_input=True)[0]
    for k, m in enumerate(models):
        raw[k][n] = curves(m, X)
    del X; gc.collect()
    print('set', n, 'done', flush=True)

out = []
y_of = {n: SETS[n][0].label.to_numpy() for n in SET_NAMES}
for k, r in enumerate(raw):
    thr = ev.pick_threshold(y_of['stead_val'], r['stead_val'][0]); d = {'model': paths[k], 'threshold': float(thr)}
    for n in SET_NAMES[1:]:
        res = ev.with_ci(y_of[n], (r[n][0] >= thr).astype(int), rng)
        d[n] = {kk: float(v) for kk, v in res.items() if isinstance(v, (int, float))}
        if n in ('stead_test', 'txed_test'):
            meta = SETS[n][0]; eq = y_of[n] == 1; fired = r[n][0] >= thr
            pt = (meta.p_arrival_sample - meta.eval_start).to_numpy(dtype=float); st = (meta.s_arrival_sample - meta.eval_start).to_numpy(dtype=float)
            sin = eq & np.isfinite(st) & (st >= 0) & (st < C.WINDOW)

            def summ(res_, nt):
                a = np.asarray(res_); return dict(n_total=int(nt), recall_0p1=float((np.abs(a) < 0.1).sum() / nt), recall_0p5=float((np.abs(a) < 0.5).sum() / nt))
            d[n]['pick_P'] = summ((r[n][1][eq & fired] - pt[eq & fired]) / C.FS, eq.sum())
            d[n]['pick_S'] = summ((r[n][2][fired & sin] - st[fired & sin]) / C.FS, sin.sum())
    out.append(d)
    print('xiaonet', k, {n: round(100 * d[n]['f1'], 2) for n in SET_NAMES[1:]}, flush=True)
json.dump(out, open(os.path.join(OUT, 'eval_xiaonet.json'), 'w'), indent=1)
print('DONE', flush=True)
