"""Latency and energy of the kernel versions on the ESP32-S3, drawn from results/kernel_ladder.csv. Output: _out/tables/kernel_ladder.pdf."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / '_out' / 'tables'
TAB.mkdir(parents=True, exist_ok=True)
SEP, STD, INK, MUT = '#1d4ed8', '#b45309', '#0f172a', '#475569'
KERNELS = [('Library kernel (unmodified)', 'Library'), ('V0 reference path, corrected', 'V0 reference'),
           ('V1 no tensor offsets', 'V1 no offsets'), ('V2 gather order, memory accumulation', 'V2 gather'),
           ('V3 replacement kernel', 'V3 replacement')]
PANELS = ['Separable Float32', 'Separable 8/8', 'Separable 8/16', 'Standard 8/8', 'Standard 8/16']

groups = {}
with open(ROOT / 'results' / 'kernel_ladder.csv', newline='') as f:
    for r in csv.DictReader(f):
        lat = f"{float(r['latency_ms']):,.1f}"
        groups.setdefault(r['model'], {})[r['kernel']] = [lat, r['energy_above_idle_mj'], r['speedup']]
assert list(groups) == PANELS, list(groups)

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica'],
                     'font.size': 7.5, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUT, 'ytick.color': INK})
fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.9), sharex=True)
flat = axes.ravel()
for n, (ax, g) in enumerate(zip(flat, PANELS)):
    color = SEP if g.startswith('Separable') else STD
    for y, (key, _) in enumerate(KERNELS):
        if key not in groups[g]:
            ax.text(30, y, 'not measured', va='center', fontsize=7, color=MUT)
            continue
        lat, energy = groups[g][key][0], groups[g][key][1]
        v = float(lat.replace(',', ''))
        ax.barh(y, v, height=0.68, color=color)
        ax.text(v + 50, y, f'{lat} / {energy}', va='center', fontsize=7)
    ax.set_title(f'{g}: {groups[g][KERNELS[-1][0]][2]}×', fontsize=8, loc='left')
    ax.set_yticks(range(len(KERNELS)), [s for _, s in KERNELS] if n % 3 == 0 else [''] * len(KERNELS))
    ax.set_ylim(len(KERNELS) - 0.4, -0.6)
    ax.set_xlim(0, 3100)
    ax.set_xticks([0, 1000, 2000], ['0', '1,000', '2,000'])
    ax.tick_params(length=2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if n >= 2:
        ax.set_xlabel('Latency (ms)')
        ax.tick_params(labelbottom=True)
flat[5].set_axis_off()
flat[5].text(0.0, 0.6, 'Panel title: speed-up of V3\nBar labels: latency (ms) /\nenergy above idle (mJ)', fontsize=7.5, va='center', transform=flat[5].transAxes)
fig.tight_layout(w_pad=0.8, h_pad=1.0)
fig.savefig(TAB / 'kernel_ladder.pdf')
print('ok')
