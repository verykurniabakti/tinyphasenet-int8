"""Remedies for the 8/8 loss of the single-channel separable picker.

Reads the per-seed results of quantization_study/results/qat (b19 cross-dataset remedies, qat_feasibility, a0 baseline) and writes
  _out/tables/tab_remedy.tex      rows of the table (mean +- SD over seeds 42-44; share of the loss recovered)
  _out/tables/numbers_remedy.tex  derived values (three-seed values, ten-seed check, QAT results)
Nothing is retrained; the models and thresholds are those of the diagnosis study (threshold and percentile chosen on STEAD validation).
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QAT = ROOT / "quantization_study" / "results" / "qat"
OUT = ROOT / "_out" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
DS = [("stead_test", "STEAD", "Stead"), ("instance", "INSTANCE", "Inst"), ("ethz", "ETHZ", "Ethz"), ("txed", "TXED", "Txed")]
THREE = (42, 43, 44)
TEN = tuple(range(42, 52))


def load(seed):
    return json.load(open(QAT / f"b19_cross_seed{seed}.json"))["models"]


def f1s(variant, ds, seeds):
    out = []
    for s in seeds:
        m = load(s)
        if variant in m and ds in m[variant]:
            out.append(m[variant][ds]["f1"] * 100)
    return out


def ms(v):
    return f"{st.mean(v):.1f} $\\pm$ {st.stdev(v):.1f}"


rows, mac = [], []
for key, name, tag in DS:
    f, i, p, e = (f1s(v, key, THREE) for v in ("float", "int8", "percentile", "equalization"))
    rec_p = (st.mean(p) - st.mean(i)) / (st.mean(f) - st.mean(i)) * 100
    rec_e = (st.mean(e) - st.mean(i)) / (st.mean(f) - st.mean(i)) * 100
    rows.append(f"{name} & {ms(f)} & {ms(i)} & {ms(p)} & {ms(e)} & {rec_p:.0f} & {rec_e:.0f} \\\\")
    mac += [(f"dvRmGap{tag}P", st.mean(f) - st.mean(p)), (f"dvRmRec{tag}P", rec_p), (f"dvRmRec{tag}E", rec_e)]
    f10, i10, p10, e10 = (f1s(v, key, TEN) for v in ("float", "int8", "percentile", "equalization"))
    mac += [(f"dvRmTenGap{tag}P", st.mean(f10) - st.mean(p10)),
            (f"dvRmTenRec{tag}P", (st.mean(p10) - st.mean(i10)) / (st.mean(f10) - st.mean(i10)) * 100),
            (f"dvRmTenRec{tag}E", (st.mean(e10) - st.mean(i10)) / (st.mean(f10) - st.mean(i10)) * 100),
            (f"dvRmTenN{tag}", len(p10))]
rows[-1] = rows[-1].rstrip("\\ ") + " \\\\\n\\bottomrule"
(OUT / "tab_remedy.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def rng(prefix, tags, lo_name, hi_name, fmt="{:.0f}"):
    v = [dict(mac)[f"{prefix}{t}"] for t in tags]
    return (lo_name, fmt.format(min(v))), (hi_name, fmt.format(max(v)))


tags = [t for _, _, t in DS]
d = dict(mac)
out = []
for name, val in (("dvRmRecPMin", min(d[f"dvRmRec{t}P"] for t in tags)), ("dvRmRecPMax", max(d[f"dvRmRec{t}P"] for t in tags)),
                  ("dvRmRecEMin", min(d[f"dvRmRec{t}E"] for t in tags)), ("dvRmRecEMax", max(d[f"dvRmRec{t}E"] for t in tags)),
                  ("dvRmGapPMin", min(d[f"dvRmGap{t}P"] for t in tags)), ("dvRmGapPMax", max(d[f"dvRmGap{t}P"] for t in tags)),
                  ("dvRmTenRecPMin", min(d[f"dvRmTenRec{t}P"] for t in tags)), ("dvRmTenRecPMax", max(d[f"dvRmTenRec{t}P"] for t in tags)),
                  ("dvRmTenRecEMin", min(d[f"dvRmTenRec{t}E"] for t in tags)), ("dvRmTenRecEMax", max(d[f"dvRmTenRec{t}E"] for t in tags)),
                  ("dvRmTenGapPMin", min(d[f"dvRmTenGap{t}P"] for t in tags)), ("dvRmTenGapPMax", max(d[f"dvRmTenGap{t}P"] for t in tags))):
    out.append((name, f"{val:.0f}" if "Rec" in name else f"{val:.1f}"))
# QAT on STEAD, seeds 42-44, two learning rates (1500 steps)
a0 = json.load(open(QAT / "a0_baseline_replication.json"))["seeds"]
qat = []
for lr in ("0.0001", "0.0005"):
    for s in THREE:
        r = json.load(open(QAT / f"qat_feasibility_seed{s}_lr{lr}_steps1500.json"))["after_training"]["real_int8_exported"]["f1"]
        fl, i8 = a0[str(s)]["fp32"]["f1"], a0[str(s)]["int8"]["f1"]
        qat.append((lr, s, r * 100, (r - i8) / (fl - i8) * 100))
better = sum(1 for q in qat if q[3] > 0)
worse = sum(1 for q in qat if q[3] <= 0)
bet = [q[3] for q in qat if q[3] > 0]
wor = [q[3] for q in qat if q[3] <= 0]
out += [("dvRmQatBetterMin", f"{min(bet):.0f}"), ("dvRmQatWorseMax", f"{max(wor):.0f}"), ("dvRmQatNoHelp", str(len(wor)))]
drop = max((a0[str(q[1])]["int8"]["f1"] * 100 - q[2]) for q in qat)
out += [("dvRmQatWorstDrop", f"{drop:.1f}")]
out += [("dvRmQatRuns", str(len(qat))), ("dvRmQatBetter", str(better)), ("dvRmQatWorse", str(worse)),
        ("dvRmQatBestRec", f"{max(q[3] for q in qat):.0f}"), ("dvRmQatWorstRec", f"{min(q[3] for q in qat):.0f}")]
out += [(n, f"{v:.0f}" if "Rec" in n else (f"{v:.1f}" if "Gap" in n else f"{v:.0f}")) for n, v in mac if n.startswith("dvRmTenN")]
# ratio of the largest to the median channel maximum of the ReLU outputs (b2), three seeds, separable and standard model
b2 = json.load(open(QAT / "b2_channel_ratio.json"))
for kind, tag in (("separable", "Sep"), ("standard", "Std")):
    rr = [r["ratio"] for s in THREE for r in b2[f"{kind}_{s}"]]
    out += [(f"dvRmRatio{tag}Max", f"{max(rr):.1f}"), (f"dvRmRatio{tag}Mean", f"{st.mean(rr):.1f}"), (f"dvRmRatio{tag}N", str(len(rr)))]
txt = "% generated by 264_table_remedies_8x8.py\n" + "".join(f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v in out)
(OUT / "numbers_remedy.tex").write_text(txt, encoding="utf-8")
print("rows:"); print((OUT / "tab_remedy.tex").read_text())
for q in qat: print("QAT lr", q[0], "seed", q[1], "F1 %.1f recovery %.0f" % (q[2], q[3]))
print(txt)
