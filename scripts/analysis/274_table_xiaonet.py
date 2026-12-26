"""Comparison with XiaoNet on the ESP32-S3.

Reads, without running anything on the board or the models:
  - accuracy on the computer, seed 42, the protocol of 90_eval_ablation_final.py (threshold chosen on STEAD validation):
      results/xiaonet/eval_xiaonet.json                 XiaoNet Float32 (Keras)
      results/xiaonet/quant_int8_resize42.json          XiaoNet 8/8 (reference TFLite interpreter, no delegate)
      results/final/quant16x8_pndw_per_seed.json        three-channel separable model (pndw), Float32 (seed 42)
      results/final/quantization_spectrum_3seed.json      three-channel separable model, 8/8 (seed 42)
  - the serial logs of the board sessions (INA226 sensor, 100 STEAD windows, seed 42):
      firmware/results_hw/session_26dec_xiaonet/<name>.log

Usage: python3 -I 274_table_xiaonet.py [folder of the serial logs]

Writes to _out/tables/:
  tab_xiaonet.tex       rows of the table (accuracy and device measurements)
  numbers_xiaonet.tex   number derived values
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]   # repository root
OUT = HERE / '_out' / 'tables'
OUT.mkdir(parents=True, exist_ok=True)
HW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'firmware' / 'results_hw' / 'session_26dec_xiaonet'
SETS = ('stead_test', 'instance_test', 'ethz_test', 'txed_test')


def load(p):
    return json.load(open(HERE / p))


xf = load('results/xiaonet/eval_xiaonet.json')[0]
xq = load('results/xiaonet/quant_int8_resize42.json')['quality']
# The separable model on the board is pndw (109,384 parameters); 3ch_seed42.keras is a different, narrower model.
of = load('results/final/quant16x8_pndw_per_seed.json')['42']
oq = load('results/final/quantization_spectrum_3seed.json')['3ch']['42']['int8']['quality']

f1 = {
    ('XiaoNet', 'Float32'): [100 * xf[s]['f1'] for s in SETS],
    ('XiaoNet', '8/8'): [100 * xq[s]['f1'] for s in SETS],
    ('Separable', 'Float32'): [100 * of[s]['fp32']['f1'] for s in SETS],
    ('Separable', '8/8'): [100 * oq[s]['f1'] for s in SETS],
}
fpr = {
    'x8': [100 * xq[s]['fpr'] for s in SETS],
    'o8': [100 * oq[s]['fpr'] for s in SETS],
}


def parse(name):
    t = re.sub(r'\x1b\[[0-9;]*m', '', (HW / f'{name}.log').read_text(errors='replace'))

    def g(pat, cast=float):
        m = re.search(pat, t)
        assert m, (name, pat)
        return cast(m.group(1))
    return dict(
        mhz=g(r'CPU Frequency\s*\|\s*(\d+) MHz', int),
        file_b=g(r'Ukuran Bobot Model \(Flash\)\s*\|\s*(\d+) byte', int),
        place='SRAM' if 'Internal SRAM' in re.search(r'Lokasi Tensor Arena\s*\|\s*(.*)', t).group(1) else 'PSRAM',
        arena=g(r'(?:Tensor Arena Digunakan|Tensor arena used)\s*\|\s*([\d.]+) KB'),
        lat=g(r'(?:Latensi Invoke|Invoke latency) \(Mean \+- Std\)\s*\|\s*([\d.]+) \+-'),
        sd=g(r'(?:Latensi Invoke|Invoke latency) \(Mean \+- Std\)\s*\|\s*[\d.]+ \+- ([\d.]+) ms'),
        idle=g(r'(?:Daya Idle|Idle power)\s*\|\s*([\d.]+) mW'),
        net=g(r'(?:Energi Bersih di atas Idle|Net energy above idle)\s*\|\s*([\d.]+) mJ'),
        agree=g(r'(?:Kesesuaian Keputusan|Decision agreement)\s*\|\s*(\d+) /', int),
        f1=g(r'F1-Score: ([\d.]+)'),
    )


runs = [
    ('XiaoNet', '8/8', 'xiaonet_int8_sram'),
    ('XiaoNet', '8/8', 'xiaonet_int8_psram'),
    ('Separable', '8/8', 'sep3ch_int8_sram'),
    ('Separable', '8/8', 'sep3ch_int8_psram'),
    ('XiaoNet', 'Float32', 'xiaonet_fp32_psram'),
    ('Separable', 'Float32', 'sep3ch_fp32_psram'),
]
dev = {n: parse(n) for _, _, n in runs}
assert all(d['mhz'] == 240 for d in dev.values())

assert [x > o for x, o in zip(f1[('XiaoNet', 'Float32')], f1[('Separable', 'Float32')])] == [False, True, True, False]
assert all(dev[f'xiaonet_{k}']['arena'] > dev[f'sep3ch_{k}']['arena'] for k in ('int8_psram', 'fp32_psram'))

label = {'XiaoNet': 'XiaoNet', 'Separable': 'Separable (three-channel)'}
with open(OUT / 'tab_xiaonet.tex', 'w') as f:
    for fmt in ('Float32', '8/8'):
        if fmt == '8/8':
            f.write('\\midrule\n')
        for m in ('XiaoNet', 'Separable'):
            d = dev[{('XiaoNet', 'Float32'): 'xiaonet_fp32_psram', ('Separable', 'Float32'): 'sep3ch_fp32_psram',
                     ('XiaoNet', '8/8'): 'xiaonet_int8_psram', ('Separable', '8/8'): 'sep3ch_int8_psram'}[(m, fmt)]]
            assert d['place'] == 'PSRAM'
            f.write(f"{label[m]} & {fmt} & " + ' & '.join(f'{x:.1f}' for x in f1[(m, fmt)])
                    + f" & {d['lat']:.1f} & {d['net']:.1f} & {d['arena']:.0f} \\\\\n")
    f.write('\\bottomrule\n')


def mac(k, v):
    return f'\\newcommand{{\\dvXn{k}}}{{{v}}}\n'


x_loss = [a - b for a, b in zip(f1[('XiaoNet', 'Float32')], f1[('XiaoNet', '8/8')])]
o_loss = [a - b for a, b in zip(f1[('Separable', 'Float32')], f1[('Separable', '8/8')])]
xs, xp = dev['xiaonet_int8_sram'], dev['xiaonet_int8_psram']
os_, op = dev['sep3ch_int8_sram'], dev['sep3ch_int8_psram']
xfp, ofp = dev['xiaonet_fp32_psram'], dev['sep3ch_fp32_psram']
idles = [d['idle'] for d in dev.values()]
with open(OUT / 'numbers_xiaonet.tex', 'w') as f:
    f.write('% Generated by 274_table_xiaonet.py\n')
    f.write(mac('Params', '20.2'))
    f.write(mac('LossMin', f'{min(x_loss):.1f}'))
    f.write(mac('LossMax', f'{max(x_loss):.1f}'))
    f.write(mac('OurLossMax', f'{max(o_loss):.1f}'))
    f.write(mac('FprMin', f"{min(fpr['x8']):.0f}"))
    f.write(mac('FprMax', f"{max(fpr['x8']):.0f}"))
    f.write(mac('OurFprMin', f"{min(fpr['o8']):.1f}"))
    f.write(mac('OurFprMax', f"{max(fpr['o8']):.1f}"))
    f.write(mac('SramFaster', f"{100 * (1 - xs['lat'] / os_['lat']):.0f}"))
    f.write(mac('PsramFaster', f"{100 * (1 - xp['lat'] / op['lat']):.0f}"))
    f.write(mac('SramEnFewer', f"{100 * (1 - xs['net'] / os_['net']):.0f}"))
    f.write(mac('PsramEnFewer', f"{100 * (1 - xp['net'] / op['net']):.0f}"))
    f.write(mac('PlaceX', f"{100 * (xp['lat'] / xs['lat'] - 1):.1f}"))
    f.write(mac('PlaceOur', f"{100 * (op['lat'] / os_['lat'] - 1):.1f}"))
    f.write(mac('FpFaster', f"{100 * (1 - xfp['lat'] / ofp['lat']):.0f}"))
    f.write(mac('FpEnFewer', f"{100 * (1 - xfp['net'] / ofp['net']):.0f}"))
    f.write(mac('IdleMin', f'{min(idles):.0f}'))
    f.write(mac('IdleMax', f'{max(idles):.0f}'))
    f.write(mac('XArenaSram', f"{xs['arena']:.0f}"))
    f.write(mac('XFileInt', f"{xs['file_b'] / 1024:.1f}"))
    f.write(mac('OurFileInt', f"{os_['file_b'] / 1024:.1f}"))
    f.write(mac('XDevScore', f"{xs['f1']:.2f}"))
    f.write(mac('OurDevScore', f"{os_['f1']:.2f}"))
    f.write(mac('XAgree', str(xs['agree'])))
print((OUT / 'numbers_xiaonet.tex').read_text())
print((OUT / 'tab_xiaonet.tex').read_text())
