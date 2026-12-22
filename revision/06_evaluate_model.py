r"""
06_evaluate_model.py - evaluates ONE saved model on the clean test set (same code for A, B, C, D) and writes a JSON.
Run:  python revision\06_evaluate_model.py --model <file.keras> --tag A --seed 1
Writes revision\results\seed<N>\metrics_<TAG>.json  (threshold 0.5 and the validation-tuned threshold; epsilon/delta from the model's .json if present)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import roc_auc_score, average_precision_score
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from lnn_model import SimpleLiquidLayer
D = ROOT / "revision" / "data" / "processed"

def load(n):
    df = pd.read_csv(D / f"{n}_scaled.csv"); return df.drop(columns=["Label"]).to_numpy(np.float32), df["Label"].to_numpy(np.int64)

def m(y, p, t):
    pr = p >= t; tp = int((pr & (y == 1)).sum()); fp = int((pr & (y == 0)).sum()); fn = int((~pr & (y == 1)).sum()); tn = int((~pr & (y == 0)).sum())
    return {"accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp) if tp + fp else float("nan"), "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, "fpr": fp / (fp + tn), "TP": tp, "FP": fp, "FN": fn, "TN": tn}

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()
model = tf.keras.models.load_model(a.model, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
Xv, yv = load("validation"); Xt, yt = load("test")
pv = model.predict(Xv, batch_size=8192, verbose=0)[:, 1]; pt = model.predict(Xt, batch_size=8192, verbose=0)[:, 1]
ts = np.concatenate([np.linspace(0.01, 0.05, 5), np.linspace(0.06, 0.95, 90)])
thr = float(ts[int(np.argmax([m(yv, pv, t)["f1"] for t in ts]))])
out = {"model": str(a.model), "tag": a.tag, "seed": a.seed, "test_rows": int(len(yt)), "threshold_0.5": m(yt, pt, 0.5), "val_tuned_threshold": thr,
       "val_tuned": m(yt, pt, thr), "roc_auc": float(roc_auc_score(yt, pt)), "pr_auc": float(average_precision_score(yt, pt)), "params": int(model.count_params())}
js = Path(a.model).with_suffix(".json")
if js.exists():
    info = json.load(open(js)); out["epsilon_rdp"] = info.get("epsilon_rdp_max"); out["epsilon_pld"] = info.get("epsilon_pld_max"); out["delta"] = info.get("delta")
R = ROOT / "revision" / "results" / f"seed{a.seed}"; R.mkdir(parents=True, exist_ok=True)
json.dump(out, open(R / f"metrics_{a.tag}.json", "w"), indent=2)
t = out["threshold_0.5"]; print(f"[{a.tag} seed {a.seed}] acc={t['accuracy']:.4f} P={t['precision']:.4f} R={t['recall']:.4f} F1={t['f1']:.4f} FPR={t['fpr']:.4f} ROC-AUC={out['roc_auc']:.4f} PR-AUC={out['pr_auc']:.4f}")