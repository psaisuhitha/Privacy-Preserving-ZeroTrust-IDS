r"""
evaluate_privacy_thresholds.py  -  put in  src/        READ-ONLY: no training, no model or result is modified.

TASK 1  Confirms epsilon AND delta of the DP model from the files written when it was trained
        (models\federated_lnn\fl_dp_noniid.json) and writes the main comparison table with both.
TASK 2  Evaluates the four saved models at thresholds 0.1 ... 0.9 on the same original test set.

Run (from C:\CAPSTONE_PROJECT, environment active):   python src\evaluate_privacy_thresholds.py

New files written (existing ones are never overwritten):
  outputs\dp_results\main_comparison_eps_delta.csv
  outputs\dp_results\threshold_comparison.csv          (long format, includes TP/FP/FN/TN)
  outputs\dp_results\threshold_comparison_wide.csv     (one row per threshold)
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score, roc_auc_score
from lnn_model import SimpleLiquidLayer
import federated_lnn as F

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT = [("A. Centralized LNN (original)", "models/lnn_phase2_best.keras"),
           ("B. Federated LNN (original)", "models/federated_lnn/fl_noniid_r20.keras"),
           ("C. Federated LNN, same arch as DP, no DP", "models/federated_lnn/fl_noniid_same_arch_r20.keras"),
           ("D. Federated LNN + DP-SGD", "models/federated_lnn/fl_dp_noniid.keras")]


def metrics(y, p, t):
    pred = p >= t                                  # predict "attack" when P(attack) >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return {"accuracy": (tp + tn) / len(y),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),   # undefined if nothing is flagged
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help='optional "Label=path" pairs (override the four defaults)')
    ap.add_argument("--synthetic", action="store_true", help="code test only")
    a = ap.parse_args()
    entries = [tuple(m.split("=", 1)) for m in a.models] if a.models else DEFAULT

    if a.synthetic:
        Xt, yt = F.synthetic(8000, 3)
    else:
        df = pd.read_csv(ROOT / "data" / "processed" / "test_scaled.csv")
        Xt, yt = df.drop(columns=["Label"]).to_numpy(np.float32), df["Label"].to_numpy(np.int32)
    print(f"TEST SET: {len(yt):,} records, attack share {yt.mean():.4f}, "
          f"sha256={hashlib.sha256(Xt.tobytes() + yt.tobytes()).hexdigest()[:16]} "
          f"(original data, read as is; identical for all models)\n")

    # ---------------------------------------------------------------- load + predict (no training)
    results, missing = [], []
    for label, path in entries:
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        if not p.exists():
            missing.append((label, str(p))); continue
        model = tf.keras.models.load_model(p, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
        prob = model.predict(Xt, batch_size=8192, verbose=0)[:, 1]
        info = json.load(open(p.with_suffix(".json"))) if p.with_suffix(".json").exists() else None
        results.append({"label": label, "path": p, "prob": prob, "info": info})
    if missing:
        print("MISSING MODELS (nothing was invented for them):")
        for l, p in missing: print(f"  {l}: {p}")
        print()

    # ---------------------------------------------------------------- TASK 1: epsilon and delta
    print("=" * 100); print("TASK 1: EPSILON AND DELTA"); print("=" * 100)
    priv = {}
    for r in results:
        info = r["info"]
        is_dp = (info is not None and "epsilon_rdp_max" in info) or ("DP-SGD" in r["label"])
        if not is_dp:
            priv[r["label"]] = ("N/A", "N/A", "N/A"); continue
        if info is None or "delta" not in info:
            print(f"{r['label']}: no .json file next to the model, so epsilon/delta CANNOT be confirmed.")
            priv[r["label"]] = ("NOT CONFIRMED",) * 3; continue
        d, s = info["delta"], info["sigma"]
        rec = max(F.epsilon_rdp(q, s, t, d) for q, t in zip(info["sampling_rate_per_client"], info["steps_per_client"]))
        sizes = info.get("client_sizes")
        print(f"{r['label']}  (read from {r['path'].with_suffix('.json').name}; nothing assumed)")
        print(f"  noise multiplier sigma = {s}   clip norm = {info.get('clip')}   steps per client = {sorted(set(info['steps_per_client']))}")
        print(f"  delta                  = {d}")
        print(f"  epsilon (RDP, reported)= {info['epsilon_rdp_max']:.4f}   | epsilon (PLD, tighter) = {info['epsilon_pld_max']}")
        print(f"  delta in file vs constant DELTA in federated_lnn.py: {d} vs {F.DELTA} -> {'MATCH' if d == F.DELTA else 'DIFFERENT'}")
        print(f"  epsilon recomputed from (sampling rates, steps, sigma, delta) = {rec:.4f} -> "
              f"{'MATCHES stored value' if abs(rec - info['epsilon_rdp_max']) < 1e-6 else 'DOES NOT MATCH'}")
        if sizes:
            print(f"  guideline delta < 1/n for every client: smallest 1/n = {1 / max(sizes):.2e}, largest 1/n = {1 / min(sizes):.2e}"
                  f" -> {'satisfied' if all(d < 1 / n for n in sizes) else 'NOT satisfied'}")
        priv[r["label"]] = (f"{info['epsilon_rdp_max']:.4f}",
                            f"{info['epsilon_pld_max']:.4f}" if info["epsilon_pld_max"] is not None else "N/A", f"{d:g}")
    print()

    rows = []
    for r in results:
        m = metrics(yt, r["prob"], 0.5)
        e_rdp, e_pld, dl = priv[r["label"]]
        rows.append({"Model": r["label"], "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
                     "F1": m["f1"], "FPR": m["fpr"], "PR_AUC": average_precision_score(yt, r["prob"]),
                     "ROC_AUC": roc_auc_score(yt, r["prob"]),
                     "Epsilon_RDP": e_rdp, "Epsilon_PLD": e_pld, "Delta": dl})
    main_df = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("MAIN COMPARISON TABLE (threshold 0.5) WITH EPSILON AND DELTA")
    print(main_df.round(4).to_string(index=False)); print()

    old = ROOT / "outputs" / "dp_results" / "comparison_noniid.csv"      # integrity check against saved results
    if old.exists() and not a.synthetic:
        o = pd.read_csv(old); o = o[o.threshold_type == "thr0.5"].reset_index(drop=True)
        if len(o) == len(main_df):
            diff = max(float(np.abs(o[c].to_numpy() - main_df[k].to_numpy()).max())
                       for c, k in (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")))
            print(f"Consistency with your existing comparison_noniid.csv (threshold 0.5): max difference {diff:.1e} -> "
                  f"{'IDENTICAL results reproduced' if diff < 1e-4 else 'DIFFERENT: investigate'}\n")

    # ---------------------------------------------------------------- TASK 2: thresholds
    print("=" * 100); print("TASK 2: FIXED THRESHOLDS 0.1 ... 0.9 (same test set, no retraining)"); print("=" * 100)
    long_rows = []
    for r in results:
        for t in THRESHOLDS:
            long_rows.append({"Model": r["label"], "Threshold": t, **metrics(yt, r["prob"], t)})
    long_df = pd.DataFrame(long_rows)
    for r in results:
        d = long_df[long_df.Model == r["label"]][["Threshold", "accuracy", "precision", "recall", "f1", "fpr", "TP", "FP", "FN", "TN"]]
        print(f"\n{r['label']}")
        print(d.rename(columns={"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "fpr": "FPR"})
               .round(4).to_string(index=False, na_rep="n/a"))
    print("\n(n/a = undefined: the model flagged no flow as an attack at that threshold)")

    wide = long_df.pivot(index="Threshold", columns="Model", values=["accuracy", "precision", "recall", "f1", "fpr"])
    wide.columns = [f"{m.split('.')[0]}_{k}" for k, m in wide.columns]
    wide = wide.reset_index()

    out = ROOT / "outputs" / "dp_results"; out.mkdir(parents=True, exist_ok=True)
    main_df.to_csv(out / "main_comparison_eps_delta.csv", index=False)
    long_df.to_csv(out / "threshold_comparison.csv", index=False)
    wide.to_csv(out / "threshold_comparison_wide.csv", index=False)
    print(f"\nsaved: {out / 'main_comparison_eps_delta.csv'}\n       {out / 'threshold_comparison.csv'}\n       {out / 'threshold_comparison_wide.csv'}")


if __name__ == "__main__":
    main()