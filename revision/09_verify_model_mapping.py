r"""
09_verify_model_mapping.py - LIGHT and READ-ONLY (reads only the saved result CSVs, loads no model, safe while seed 1 runs).
Recomputes accuracy / precision / recall / F1 / FPR of every row of the ORIGINAL result files from their confusion counts and shows
which model label owns which numbers, and which model carries epsilon. Output: revision\diagnostics\model_mapping.txt
Run:  python revision\09_verify_model_mapping.py
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
RD = ROOT / "outputs" / "dp_results"; OUT = ROOT / "revision" / "diagnostics"; OUT.mkdir(parents=True, exist_ok=True)
lines = []
def say(s=""): print(s); lines.append(s)
def rec(tp, fp, fn, tn):
    n = tp + fp + fn + tn; return dict(acc=(tp + tn) / n, prec=tp / (tp + fp) if tp + fp else np.nan, rec=tp / (tp + fn) if tp + fn else np.nan,
                                       f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0, fpr=fp / (fp + tn))
def letter(label):
    l = label.lower()
    if "centralized" in l: return "A"
    if "dp-sgd" in l: return "D"
    if "same arch" in l or "no dp" in l: return "C"
    return "B"
f = RD / "threshold_comparison.csv"
d = pd.read_csv(f); d.columns = [c.lower() for c in d.columns]
d = d[np.isclose(d["threshold"], 0.5)]
say(f"{f.name}: rows at threshold 0.5 (label -> counts -> recomputed metrics)")
bad = 0
for _, r in d.iterrows():
    m = rec(r["tp"], r["fp"], r["fn"], r["tn"])
    ok = all(abs(m[k] - r[c]) < 1e-3 for k, c in (("acc", "accuracy"), ("prec", "precision"), ("rec", "recall"), ("f1", "f1"), ("fpr", "fpr")))
    bad += (not ok)
    say(f"  {letter(r['model'])}  {r['model']:45s} TP={int(r['tp']):6d} FP={int(r['fp']):5d} FN={int(r['fn']):6d} TN={int(r['tn']):6d} | recomputed acc={m['acc']:.4f} P={m['prec']:.4f} R={m['rec']:.4f} F1={m['f1']:.4f} | file says acc={r['accuracy']:.4f} {'OK' if ok else 'MISMATCH'}")
f2 = RD / "main_comparison_eps_delta.csv"
if f2.exists():
    e = pd.read_csv(f2)
    say(f"\n{f2.name}: epsilon / delta per model label")
    for _, r in e.iterrows(): say(f"  {letter(r['Model'])}  {r['Model']:45s} accuracy={r['Accuracy']:.4f}  epsilon_RDP={r['Epsilon_RDP']}  delta={r['Delta']}")
    dp = [letter(r["Model"]) for _, r in e.iterrows() if str(r["Epsilon_RDP"]) not in ("N/A", "nan")]
    say(f"\nmodels that carry epsilon: {dp}  (must be only ['D'])")
say(f"\nresult: {'all rows consistent' if bad == 0 else str(bad) + ' MISMATCHING rows'}; A = centralized, D = the private model")
(OUT / "model_mapping.txt").write_text("\n".join(lines), encoding="utf-8")