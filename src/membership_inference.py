"""
membership_inference.py  -  put in  src/  next to federated_lnn.py
 
Loss-threshold membership inference attack (Yeom et al.).
Question it answers: "can an attacker tell whether a specific record was in the
training data?"  Members = records from the TRAINING set, non-members = records
from the TEST set (never used for training).  Attack score = -loss of the model
on that record (lower loss -> more likely a member).
 
  attack AUC ~ 0.50  -> attacker is guessing  (no leakage)
  attack AUC  > 0.50 -> training records are distinguishable (leakage)
 
Run (models are saved by federated_lnn.py in models/federated_lnn/):
  python src/membership_inference.py --models fl_iid fl_dp_iid
  python src/membership_inference.py --models fl_noniid fl_dp_noniid
"""
import argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
import federated_lnn as F
 
 
def losses(model, X, y):
    p = model.predict(X, batch_size=8192, verbose=0)
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))
 
 
def attack(l_mem, l_non):
    score = np.concatenate([-l_mem, -l_non])
    lab = np.r_[np.ones(len(l_mem)), np.zeros(len(l_non))]
    auc = roc_auc_score(lab, score)
    ths = np.quantile(score, np.linspace(0.01, 0.99, 99))
    bal = max(0.5 * ((score[lab == 1] >= t).mean() + (score[lab == 0] < t).mean()) for t in ths)
    return auc, bal
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="file names (without .keras) inside models/federated_lnn/")
    ap.add_argument("--n", type=int, default=20000, help="members and non-members per test")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
 
    if a.synthetic:
        Xtr, ytr = F.synthetic(40000, 1); Xte, yte = F.synthetic(40000, 3)
    else:
        Xtr, ytr = F.load_csv("train_scaled.csv")
        Xte, yte = F.load_csv("test_scaled.csv")
 
    rng = np.random.default_rng(123)           # same samples for every model
    def pick(X, y, n, cls=None):
        pool = np.arange(len(y)) if cls is None else np.flatnonzero(y == cls)
        idx = rng.choice(pool, min(n, len(pool)), replace=False)
        return X[idx], y[idx]
    n = a.n
    n1 = min(n // 2, int((ytr == 1).sum()), int((yte == 1).sum()))
    Xm, ym = pick(Xtr, ytr, n);  Xn, yn = pick(Xte, yte, n)
    Xm1, ym1 = pick(Xtr, ytr, n1, 1);  Xn1, yn1 = pick(Xte, yte, n1, 1)
 
    for name in a.models:
        model = tf.keras.models.load_model(F.OUT / f"{name}.keras", compile=False,
                                           custom_objects={"SimpleLiquidLayer": F.SimpleLiquidLayer})
        lm, ln = losses(model, Xm, ym), losses(model, Xn, yn)
        lm1, ln1 = losses(model, Xm1, ym1), losses(model, Xn1, yn1)
        auc, bal = attack(lm, ln)
        auc1, bal1 = attack(lm1, ln1)
        print(f"[MIA] {name:28s} ALL: attackAUC={auc:.4f} bestAcc={bal:.4f} "
              f"| ATTACK-CLASS: attackAUC={auc1:.4f} bestAcc={bal1:.4f} "
              f"| mean loss member={lm.mean():.4f} non-member={ln.mean():.4f}")
 
 
if __name__ == "__main__":
    main()