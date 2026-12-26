"""Energy above idle per device configuration.

Reads, without running anything on the board, the hardware logs of the three seeds
(firmware/results_hw). Each log records the idle power (3,000 samples),
the power during Invoke(), the energy per inference and the energy above idle.

Seed-to-log mapping: the one that reproduces the device table (checked cell by cell,
see handover 12.12): seed 42 of the 8/16 and 8/8 separable rows comes from the
06nov_kernel_new logs, seeds 43 and 44 from 07nov_seedNN.

Consistency check per log: energy above idle = (power during Invoke - idle power) x latency.

Writes to _out/tables/:
  tab_net_energy.tex      table rows (idle power, energy above idle, share of the energy per window)
  numbers_netenergy.tex   number derived values
"""
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = ROOT / 'firmware' / 'results_hw'
OUT = ROOT / '_out' / 'tables'
OUT.mkdir(parents=True, exist_ok=True)

P = {
    'idle': r'(?:Daya idle|Idle power)[^|]*\|\s*([\d.]+)',
    'active': r'(?:Daya (?:aktif|selama invoke)|Active power|Power during Invoke)[^|]*\|\s*([\d.]+)',
    'net': r'(?:Energi (?:bersih )?di atas idle|(?:Net energy|Energy) above idle)[^|]*\|\s*([\d.]+)',
    'total': r'(?:Energi per inferensi|Energy per inference)[^|]*\|\s*([\d.]+)',
    'pre': r'(?:Latensi prapemrosesan total|Total preprocessing latency)[^|]*\|\s*([\d.]+)',
    'bp': r'(?:Latensi bandpass|Bandpass latency)[^|]*\|\s*([\d.]+)',
    'lat': r'(?:Latensi Invoke|Invoke latency) \(Mean \+- Std\)\s*\|\s*([\d.]+)|(?:Latensi Invoke|Invoke latency) \(ms\)\s*\|\s*([\d.]+)',
}


def parse(name):
    text = (LOGS / f'session_{name}.log').read_text(errors='ignore')
    out = {}
    for key, pat in P.items():
        m = re.search(pat, text, re.I)
        if not m:
            if key in ('pre', 'bp'):   # logged for the single-channel 8/8 and 8/16 runs only
                continue
            raise ValueError(f'{key} not found in {name}')
        out[key] = float([g for g in m.groups() if g][0])
    return out


def sep(ch, key, seed42):
    return [seed42, f'07nov_seed43_{ch}_{key}_stead', f'07nov_seed44_{ch}_{key}_stead']


ROWS = [  # (label, logs of seeds 42, 43, 44)
    ('Single-channel separable Float32', ['07nov_seed42_1ch_fp32_sram_stead', '07nov_seed43_1ch_fp32_sram_stead', '07nov_seed44_1ch_fp32_sram_stead']),
    ('Single-channel separable 8/16', sep('1ch', '16x8', '06nov_kernel_new_1ch_16x8_stead')),
    ('Single-channel separable 8/8', sep('1ch', 'int8', '06nov_kernel_new_1ch_int8_stead')),
    ('Three-channel separable Float32', ['07nov_float32_fastpath_3ch_stead', '07nov_seed43_3ch_fp32_stead', '07nov_seed44_3ch_fp32_stead']),
    ('Three-channel separable 8/16', sep('3ch', '16x8', '06nov_kernel_new_3ch_16x8_stead')),
    ('Three-channel separable 8/8', sep('3ch', 'int8', '06nov_kernel_new_3ch_int8_stead')),
    None,
    ('Single-channel standard Float32', [f'10nov_standard_seed{s}_1ch_fp32_sram_stead' for s in (42, 43, 44)]),
    ('Single-channel standard 8/16', [f'27nov_standard_seed{s}_1ch_16x8_stead' for s in (42, 43, 44)]),
    ('Single-channel standard 8/8', [f'27nov_standard_seed{s}_1ch_int8_stead' for s in (42, 43, 44)]),
    ('Three-channel standard Float32', [f'10nov_standard_seed{s}_3ch_fp32_psram_stead' for s in (42, 43, 44)]),
    ('Three-channel standard 8/16', [f'27nov_standard_seed{s}_3ch_16x8_stead' for s in (42, 43, 44)]),
    ('Three-channel standard 8/8', [f'27nov_standard_seed{s}_3ch_int8_stead' for s in (42, 43, 44)]),
]


def pm(xs, nd=1):
    return f'{st.mean(xs):,.{nd}f} $\\pm$ {st.stdev(xs):.{nd}f}'


lines, worst = [], 0.0
res = {}
for row in ROWS:
    if row is None:
        lines.append('\\midrule')
        continue
    label, names = row
    r = [parse(n) for n in names]
    for x in r:   # (active - idle) x latency against the energy above idle recorded in the log
        calc = (x['active'] - x['idle']) * x['lat'] / 1000.0
        worst = max(worst, abs(calc - x['net']) / x['net'])
    share = [100 * x['net'] / x['total'] for x in r]
    res[label] = dict(idle=[x['idle'] for x in r], net=[x['net'] for x in r], share=share, total=[x['total'] for x in r], r=r)
    lines.append(f"{label} & {pm([x['idle'] for x in r])} & {pm([x['net'] for x in r])} & {pm(share, 0)} \\\\")
lines.append('\\bottomrule')
(OUT / 'tab_net_energy.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

all_idle = [v for d in res.values() for v in d['idle']]
shares = [st.mean(d['share']) for d in res.values()]
M = {
    'NeIdleMin': min(all_idle), 'NeIdleMax': max(all_idle),
    'NeShareMin': min(shares), 'NeShareMax': max(shares),
    'NeRows': len(res), 'NeLogs': len(res) * 3,
}
def pre_mean(label, key):
    return st.mean(x[key] for x in res[label]['r'])


for fmt, tag in (('8/8', 'Eight'), ('8/16', 'Sixteen')):
    vals = [x['pre'] for lab in res if lab.endswith(fmt) and lab.startswith('Single') for x in res[lab]['r']]
    M[f'NePre{tag}'] = st.mean(vals)
M['NeBandpass'] = st.mean(x['bp'] for lab in res if lab.startswith('Single') and lab.endswith(('8/8', '8/16')) for x in res[lab]['r'])
M['NePreShareStd'] = 100 * M['NePreEight'] / pre_mean('Single-channel standard 8/8', 'lat')
M['NePreShareSep'] = 100 * M['NePreEight'] / pre_mean('Single-channel separable 8/8', 'lat')
rk = lambda key: [sorted(res, key=lambda l: st.mean(res[l][key])).index(l) for l in res]
print('rank of the 12 rows by total energy:', rk('total'))
print('rank of the 12 rows by energy above idle:', rk('net'))
(OUT / 'numbers_netenergy.tex').write_text(
    '\n'.join(f'\\newcommand{{\\dv{k}}}{{{v:.1f}}}' if isinstance(v, float) else f'\\newcommand{{\\dv{k}}}{{{v}}}'
              for k, v in M.items()) + '\n', encoding='utf-8')
print('rows:', len(res), '| largest relative deviation of (active - idle) x latency from the logged net energy:', f'{100 * worst:.2f}%')
for k, v in M.items():
    print(k, round(v, 1) if isinstance(v, float) else v)
