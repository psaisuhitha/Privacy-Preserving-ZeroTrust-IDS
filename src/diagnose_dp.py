r"""
diagnose_dp.py  -  put in  src/   (READ-ONLY: trains nothing, changes nothing)
 
Question: in DP-SGD the L2 gradient is added to each record's gradient BEFORE clipping. How much does
clipping weaken the effective L2 strength compared with the nominal 0.001?  (This affects fidelity to
your original configuration, NOT privacy: privacy holds either way.)
  python src\diagnose_dp.py            (default model: models\federated_lnn\fl_dp_noniid.keras)
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from lnn_model import SimpleLiquidLayer
import federated_lnn as F
 
ROOT = Path(__file__).resolve().parent.parent
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/federated_lnn/fl_dp_noniid.keras")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    path = Path(a.model) if Path(a.model).is_absolute() else ROOT / a.model
    model = tf.keras.models.load_model(path, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
    if a.synthetic:
        X, y = F.synthetic(a.n, 7)
    else:
        df = pd.read_csv(ROOT / "data" / "processed" / "train_scaled.csv", nrows=300000)   # random-order rows
        df = df.sample(a.n, random_state=0)
        X, y = df.drop(columns=["Label"]).to_numpy(np.float32), df["Label"].to_numpy(np.int32)
    tv = model.trainable_variables
    print(f"model: {path.name} | regularisation terms found: {len(model.losses)} | records analysed: {len(y)}")
    if not model.losses:
        print("No L2 terms in this model: nothing to check."); return
    with tf.GradientTape() as t:
        l2 = tf.add_n(model.losses)
    r = [tf.zeros_like(v) if g is None else g for g, v in zip(t.gradient(l2, tv), tv)]
    r_norm = float(tf.sqrt(tf.add_n([tf.reduce_sum(g ** 2) for g in r])))
 
    def per_record(args):
        x, yy = args
        with tf.GradientTape() as tp:
            p = model(x[None, :], training=False)
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(yy[None], p))
        g = tp.gradient(loss, tv); g = [tf.zeros_like(v) if gi is None else gi for gi, v in zip(g, tv)]
        dn = tf.sqrt(tf.add_n([tf.reduce_sum(gi ** 2) for gi in g]))
        tn = tf.sqrt(tf.add_n([tf.reduce_sum((gi + ri) ** 2) for gi, ri in zip(g, r)]))
        return dn, tn
    dn, tn = [], []
    for s in range(0, len(y), 500):
        d_, t_ = tf.vectorized_map(per_record, (tf.constant(X[s:s + 500]), tf.constant(y[s:s + 500])))
        dn.append(d_.numpy()); tn.append(t_.numpy())
    dn, tn = np.concatenate(dn), np.concatenate(tn)
    f = np.minimum(1.0, a.clip / (tn + 1e-12))
    print(f"\nL2 gradient norm (same for every record)      : {r_norm:.4f}   (clip C = {a.clip})")
    print(f"per-record DATA gradient norm  median/90%/99% : {np.median(dn):.4f} / {np.quantile(dn, .9):.4f} / {np.quantile(dn, .99):.4f}")
    print(f"records clipped (||data+L2 grad|| > C)         : {100 * (tn > a.clip).mean():.2f}%")
    print(f"effective L2 strength vs nominal (mean clip factor): {f.mean():.3f}   (1.000 = exactly nominal)")
    verdict = ("effectively unchanged: no correction or rerun needed" if f.mean() >= 0.9 else
               "slightly weakened: document it; rerun optional" if f.mean() >= 0.5 else
               "substantially weakened: consider applying L2 outside clipping and rerunning")
    print(f"verdict (my judgement thresholds 0.9 / 0.5)    : {verdict}")
 
if __name__ == "__main__":
    main()