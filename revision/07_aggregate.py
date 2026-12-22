r"""
07_aggregate.py - combines metrics_*.json of all seeds: mean, standard deviation and 95% confidence interval (t-distribution).
Run:  python revision\07_aggregate.py        Output: revision\results\summary_mean_ci.csv  (+ printed table)
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "revision" / "results"
rows = []
for f in sorted(R.glob("seed*/metrics_*.json")):
    j = json.load(open(f)); t = j["threshold_0.5"]
    rows.append({"model": j["tag"], "seed": j["seed"], **{k: t[k] for k in ("accuracy", "precision", "recall", "f1", "fpr")}, "roc_auc": j["roc_auc"], "pr_auc": j["pr_auc"],
                 "epsilon_rdp": j.get("epsilon_rdp"), "epsilon_pld": j.get("epsilon_pld")})
df = pd.DataFrame(rows)
if df.empty: raise SystemExit("no metrics found")
df.to_csv(R / "per_seed_metrics.csv", index=False)
out = []
for tag, g in df.groupby("model"):
    n = len(g); row = {"model": tag, "n_seeds": n}
    for k in ("accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc"):
        mu, sd = g[k].mean(), g[k].std(ddof=1) if n > 1 else float("nan")
        ci = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else float("nan")
        row[k] = f"{mu:.4f} ± {ci:.4f}"; row[k + "_mean"] = mu; row[k + "_ci95"] = ci
    if g["epsilon_rdp"].notna().any(): row["epsilon_rdp(max over seeds)"] = g["epsilon_rdp"].max(); row["epsilon_pld(max)"] = g["epsilon_pld"].max()
    out.append(row)
s = pd.DataFrame(out); s.to_csv(R / "summary_mean_ci.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("mean ± 95% CI over seeds (threshold 0.5)"); print(s[["model", "n_seeds", "accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc"]].to_string(index=False))