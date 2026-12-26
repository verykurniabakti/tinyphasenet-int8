#!/usr/bin/env python3
"""Recomputes the ESP32-S3 device summaries of the paper from the raw session logs in firmware/results_hw/.

Three summaries are produced (per seed, mean and sample standard deviation over seeds 42, 43 and 44):
  hw_3seed.json            the six depthwise separable configurations (1 and 3 channels; Float32, 16x8, INT8) with the replacement kernel
  hw_standard_3seed.json     the two standard-convolution Float32 models, with the ratio to the separable ones
  hw_standard_quant_3seed.json  the four quantized standard-convolution models (16x8 and INT8), with the ratio to the separable ones
The summaries are written to the output folder (default _out/device_summary) and, with --check, compared with the files shipped in
results/final/. The comparison must report IDENTICAL for all three.

Each log is the serial output of one measurement session of the firmware (100 STEAD windows, INA219 energy). The shipped logs were recorded with an
earlier firmware that printed its report in Indonesian; the current firmware prints it in English. The regular expressions below accept both.
Two report layouts exist (an older and a newer one), both are handled by hw().

Usage (from the repository root): python3 scripts/analysis/summarize_device_logs.py [--out DIR] [--check]
Needs:   the Python standard library only.
"""
import argparse
import json
import os
import re
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
LOGS = os.path.join(ROOT, 'firmware', 'results_hw')
SEEDS = ('42', '43', '44')
SEP = ['1ch_fp32', '1ch_16x8', '1ch_int8', '3ch_fp32', '3ch_16x8', '3ch_int8']   # separable configurations
KEYS = ('latency_ms', 'energy_mj', 'arena_kb', 'f1_100', 'decisions_diff')


def hw(name, extra=False):
    """Parses one session log; returns latency (ms), arena (KB), energy (mJ), differing decisions out of 100 and the on-board F1-score."""
    t = open(os.path.join(LOGS, name), errors='ignore').read().replace('\r', '')
    g = lambda p: re.search(p, t)
    if g(r'(?:Latensi Invoke|Invoke latency) \(Median\)'):  # newer layout
        lat = float(g(r'(?:Latensi Invoke|Invoke latency) \(Median\)\s*\|\s*([\d.]+)')[1]); ar = float(g(r'(?:Tensor Arena Digunakan|Tensor arena used)\s*\|\s*([\d.]+)')[1]); en = float(g(r'(?:Energi per Inferensi|Energy per inference)\s*\|\s*([\d.]+)')[1])
        k = g(r'(?:Kesesuaian Keputusan|Decision agreement)\s*\|\s*(\d+) / (\d+)'); diff, n = int(k[2]) - int(k[1]), int(k[2]); f1 = float(g(r'F1-Score:\s*([\d.]+)')[1])
    else:  # older layout
        lat = float(g(r'(?:Latensi Invoke|Invoke latency) \(ms\)\s*\|\s*([\d.]+)')[1]); ar = float(g(r'(?:Tensor arena terpakai|Tensor arena in use) \(KB\)\s*\|\s*([\d.]+)')[1]); en = float(g(r'(?:Energi per inferensi|Energy per inference) \(mJ\)\s*\|\s*([\d.]+)')[1])
        k = g(r'(?:Keputusan berbeda|Differing decisions)\s*:\s*(\d+) / (\d+)'); diff, n = int(k[1]), int(k[2]); f1 = float(g(r'F1\s+([\d.]+)\s+FPR')[1])
    out = dict(latency_ms=lat, arena_kb=ar, energy_mj=en, decisions_diff=diff, decisions_n=n, f1_100=f1)
    if extra:  # standard Float32 summary: idle and active power (newer layout only); the number of windows is not stored in that file
        del out['decisions_n']
        out['idle_mw'] = float(g(r'(?:Daya Idle|Idle power)\s*\|\s*([\d.]+)')[1]); out['active_mw'] = float(g(r'(?:Daya Aktif \(saat Invoke\)|Active power \(during Invoke\))\s*\|\s*([\d.]+)')[1])
    return out


def add_stats(d, keys):
    for key in keys:
        xs = [d[s][key] for s in SEEDS]
        d.setdefault('mean', {})[key] = st.mean(xs)   # 'mean' = mean, 'sd' = sample standard deviation (key names kept from the original files)
        d.setdefault('sd', {})[key] = st.stdev(xs)


def separable():
    p42 = {v: (f'session_07nov_float32_fastpath_{v[:3]}_stead.log' if v.endswith('fp32') else f'session_06nov_kernel_new_{v}_stead.log') for v in SEP}
    R = {v: {'42': hw(p42[v]), '43': hw(f'session_07nov_seed43_{v}_stead.log'), '44': hw(f'session_07nov_seed44_{v}_stead.log')} for v in SEP}
    # one-channel Float32: the main number is the arena in internal SRAM (it fits, 203 KB); the PSRAM version is kept as 1ch_fp32_psram
    R['1ch_fp32_psram'] = R['1ch_fp32']
    R['1ch_fp32'] = {sd: hw(f'session_07nov_seed{sd}_1ch_fp32_sram_stead.log') for sd in SEEDS}
    for v in SEP + ['1ch_fp32_psram']:
        add_stats(R[v], KEYS)
    return R


def standard_fp32(H):
    log = {'1ch': 'session_10nov_standard_seed{s}_1ch_fp32_sram_stead.log', '3ch': 'session_10nov_standard_seed{s}_3ch_fp32_psram_stead.log'}
    out = {}
    for fam in ('1ch', '3ch'):
        std = {s: hw(log[fam].format(s=s), extra=True) for s in SEEDS}
        add_stats(std, ('latency_ms', 'arena_kb', 'energy_mj', 'idle_mw', 'active_mw', 'decisions_diff', 'f1_100'))
        dw = H[f'{fam}_fp32']
        std['depthwise_mean'] = dw['mean']; std['depthwise_sd'] = dw['sd']
        std['ratio_standard_depthwise'] = {k: std['mean'][k] / dw['mean'][k] for k in ('latency_ms', 'energy_mj', 'arena_kb')}
        out[fam] = std
    return out


def standard_quantized(H):
    out = {}
    for v in ('1ch_16x8', '1ch_int8', '3ch_16x8', '3ch_int8'):
        R = {s: hw(f'session_27nov_standard_seed{s}_{v}_stead.log') for s in SEEDS}
        add_stats(R, KEYS)
        R['ratio_standard_separable'] = {k: R['mean'][k] / H[v]['mean'][k] for k in ('latency_ms', 'energy_mj', 'arena_kb')}
        out[v] = R
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, '_out', 'device_summary'))
    ap.add_argument('--check', action='store_true', help='compare with results/final/*.json')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = separable()
    res = {'hw_3seed.json': H, 'hw_standard_3seed.json': standard_fp32(H), 'hw_standard_quant_3seed.json': standard_quantized(H)}
    status = 0
    for name, obj in res.items():
        json.dump(obj, open(os.path.join(a.out, name), 'w'), indent=1)
        line = 'written %s' % os.path.join(a.out, name)
        if a.check:
            same = json.load(open(os.path.join(ROOT, 'results', 'final', name))) == json.load(open(os.path.join(a.out, name)))
            line += '  ->  %s' % ('IDENTICAL' if same else 'DIFFERENT')
            status |= 0 if same else 1
        print(line)
    print('separable, mean latency (ms): ' + '  '.join('%s %.1f' % (v, H[v]['mean']['latency_ms']) for v in SEP))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
