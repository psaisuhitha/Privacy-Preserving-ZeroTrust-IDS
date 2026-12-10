"""
compare_models.py  -  put in  src/
 
Evaluates the centralized LNN, the federated LNN and the federated LNN with DP-SGD on the
SAME test set (data/processed/test_scaled.csv), with the SAME code and the SAME metrics.
Nothing is retrained and no number is typed in by hand: every value is computed here.
 
  python src\\compare_models.py --partition noniid
  python src\\compare_models.py --partition iid
Optional:  --models "Label=path\\to\\model.keras" "Label2=path2"   (overrides the defaults)
 
Epsilon is read from the .json file saved next to each DP model by federated_lnn.py.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score,
                             roc_auc_score, confusion_matrix)
from lnn_model import SimpleLiquidLayer
 
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
 
 
def load(name):
    df = pd.read_csv(DATA / name)
    return df.drop(columns=["Label"]).to_numpy(np.float32), df["Label"].to_numpy(np.int32)
 
 
def best_threshold(p, y):
    ts = np.concatenate([np.linspace(0.01, 0.05, 5), np.linspace(0.06, 0.95, 90)])
    return float(ts[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in ts]))])
 
 
def metrics(y, p, thr):
    pred = p >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": (tn + tp) / (tn + fp + fn + tp),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "fpr": fp / max(1, fp + tn), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="noniid", choices=["iid", "noniid"])
    ap.add_argument("--models", nargs="*", help='"Label=path" pairs (override defaults)')
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
 
    if a.models:
        entries = [tuple(m.split("=", 1)) for m in a.models]
    else:
        p = a.partition
        entries = [("Centralized LNN (original, train_lnn.py)", "models/lnn_phase2_best.keras"),
                   (f"Federated LNN (FedAvg, {p})", f"models/federated_lnn/fl_{p}.keras"),
                   (f"Federated LNN + DP-SGD ({p})", f"models/federated_lnn/fl_dp_{p}.keras")]
 
    if a.synthetic:
        import federated_lnn as F
        Xv, yv = F.synthetic(8000, 2); Xt, yt = F.synthetic(8000, 3)
    else:
        Xv, yv = load("validation_scaled.csv"); Xt, yt = load("test_scaled.csv")
    digest = hashlib.sha256(Xt.tobytes() + yt.tobytes()).hexdigest()[:16]
    print(f"TEST SET: {len(yt):,} records, attack share {yt.mean():.4f}, sha256={digest}  "
          f"(identical for every model below)\n")
 
    rows = []
    for label, path in entries:
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        model = tf.keras.models.load_model(path, compile=False,
                                           custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
        pv = model.predict(Xv, batch_size=8192, verbose=0)[:, 1]
        pt = model.predict(Xt, batch_size=8192, verbose=0)[:, 1]
        thr_v = best_threshold(pv, yv)
        eps_rdp = eps_pld = None
        js = path.with_suffix(".json")
        if js.exists():
            info = json.load(open(js))
            eps_rdp, eps_pld = info.get("epsilon_rdp_max"), info.get("epsilon_pld_max")
        base = {"model": label, "params": model.count_params(),
                "PR_AUC": average_precision_score(yt, pt), "ROC_AUC": roc_auc_score(yt, pt),
                "epsilon_RDP": eps_rdp, "epsilon_PLD": eps_pld}
        for tname, t in (("thr0.5", 0.5), ("thr_val_tuned", thr_v)):
            rows.append({**base, "threshold_type": tname, "threshold": round(t, 3), **metrics(yt, pt, t)})
 
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for tname, title in (("thr0.5", "THRESHOLD 0.5 (fixed, same for all models - primary)"),
                         ("thr_val_tuned", "THRESHOLD TUNED ON VALIDATION SET (secondary)")):
        d = df[df.threshold_type == tname]
        print(title)
        print(d[["model", "accuracy", "precision", "recall", "f1", "fpr", "PR_AUC", "ROC_AUC",
                 "epsilon_RDP"]].round(4).to_string(index=False), "\n")
    out_dir = ROOT / "outputs" / "dp_results"; out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"comparison_{a.partition}.csv"
    df.to_csv(out, index=False)
    print("saved", out)
 
 
if __name__ == "__main__":
    main()