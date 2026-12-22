r"""
15_threshold_sweep.py - INFERENCE ONLY (no training, no model changes).
Loads the 20 saved models (A,B,C,D x seeds 1-5), predicts the clean test set, and writes recall / FPR at thresholds 0.1..0.9.
Run from C:\CAPSTONE_PROJECT:   python revision\15_threshold_sweep.py
Writes revision\results\threshold_sweep.csv  (original files untouched)
"""
import json, sys, csv
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from lnn_model import SimpleLiquidLayer
D = ROOT / "revision" / "data" / "processed"
df = pd.read_csv(D / "test_scaled.csv"); y = df["Label"].to_numpy(np.int64); X = df.drop(columns=["Label"]).to_numpy(np.float32)
ths = [round(0.1 * k, 1) for k in range(1, 10)]
rows = []
for seed in range(1, 6):
    for tag in "ABCD":
        mj = ROOT / "revision" / "results" / f"seed{seed}" / f"metrics_{tag}.json"
        mp = ROOT / json.load(open(mj))["model"].replace("\\", "/")
        model = tf.keras.models.load_model(mp, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
        p = model.predict(X, batch_size=8192, verbose=0)[:, 1]
        for t in ths:
            pr = p >= t; tp = int((pr & (y == 1)).sum()); fn = int((~pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); tn = int((~pr & (y == 0)).sum())
            rows.append([tag, seed, t, tp / (tp + fn), fp / (fp + tn), tp, fp, fn, tn])
        print("done", tag, seed, flush=True)
out = ROOT / "revision" / "results" / "threshold_sweep.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "seed", "threshold", "recall", "fpr", "TP", "FP", "FN", "TN"]); w.writerows(rows)
print("saved", out)