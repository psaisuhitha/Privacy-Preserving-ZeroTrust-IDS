r"""
08_test_variants.py - run AFTER the seed runs. Evaluates the SAME trained models (no retraining) on four views of the clean test set:
  full test (primary result) | without conflicting-label rows | repeated model inputs collapsed to one copy | both (strict).
Rows are only left out of this ANALYSIS; nothing is deleted from any file. Shows whether the conclusions depend on the duplicates.
Run:  python revision\08_test_variants.py     Output: revision\results\test_variants_per_seed.csv and test_variants_summary.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from lnn_model import SimpleLiquidLayer
R = ROOT / "revision" / "results"

df = pd.read_csv(ROOT / "revision" / "data" / "processed" / "test_scaled.csv")
X, y = df.drop(columns=["Label"]).to_numpy(np.float32), df["Label"].to_numpy(np.int64)
h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(np.uint64)
g = pd.DataFrame({"h": h, "y": y}).groupby("h").y.nunique()
conflict = np.isin(h, g.index[g > 1].to_numpy())
first = ~pd.Series(h).duplicated().to_numpy()
V = {"full test": np.ones(len(y), bool), "no conflicting-label rows": ~conflict, "repeats collapsed": first, "strict (unique, no conflicts)": first & ~conflict}
print({k: int(v.sum()) for k, v in V.items()}, "| conflicting rows:", int(conflict.sum()), "| repeated inputs:", int((~first).sum()))

def met(yy, p):
    pr = p >= 0.5; tp = int((pr & (yy == 1)).sum()); fp = int((pr & (yy == 0)).sum()); fn = int((~pr & (yy == 1)).sum()); tn = int((~pr & (yy == 0)).sum())
    return {"accuracy": (tp + tn) / len(yy), "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, "fpr": fp / (fp + tn)}

rows = []
for sd in sorted((ROOT / "revision" / "models").glob("seed*")):
    seed = int(sd.name[4:])
    files = {"A": sd / "A" / "lnn_final.keras", "B": sd / "fl_noniid_B.keras", "C": sd / "fl_noniid_C.keras", "D": sd / "fl_dp_noniid_D.keras"}
    for tag, f in files.items():
        if not f.exists():
            continue
        p = tf.keras.models.load_model(f, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer}).predict(X, batch_size=8192, verbose=0)[:, 1]
        for vn, m in V.items():
            rows.append({"seed": seed, "model": tag, "test_view": vn, "n_rows": int(m.sum()), **met(y[m], p[m])})
        print(f"seed {seed} model {tag} done")
d = pd.DataFrame(rows); d.to_csv(R / "test_variants_per_seed.csv", index=False)
out = []
for (mdl, vw), gg in d.groupby(["model", "test_view"]):
    n = len(gg); r = {"model": mdl, "test_view": vw, "n_seeds": n, "n_rows": int(gg.n_rows.iloc[0])}
    for k in ("accuracy", "precision", "recall", "f1", "fpr"):
        sd_ = gg[k].std(ddof=1) if n > 1 else np.nan; ci = stats.t.ppf(0.975, n - 1) * sd_ / np.sqrt(n) if n > 1 else np.nan
        r[k] = f"{gg[k].mean():.4f} ± {ci:.4f}"
    out.append(r)
s = pd.DataFrame(out); s.to_csv(R / "test_variants_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); print(s.to_string(index=False))