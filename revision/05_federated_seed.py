"""
05_federated_seed.py  (revision copy of federated_lnn.py: data from revision\data, output to revision\models\seed<N>, --seed N)
federated_lnn.py  -  put in  src/  (next to lnn_model.py, which must be the updated one)

Privacy preservation applied to YOUR base-paper LNN.  There is no second model:
every model here is created by  lnn_model.build_lnn_model(...).

  mode fl            FedAvg, ordinary local training.  Original LNN, BatchNorm kept.
  mode fl_dp         FedAvg + DP-SGD at every client.   Original LNN, BatchNorm -> LayerNorm
                     (the single change DP-SGD requires, see build_lnn_model docstring).
  mode centralized_dp  DP-SGD without federation (optional ablation).

Your centralized baseline is NOT retrained here: it is your own train_lnn.py model
(models/lnn_phase2_best.keras).  compare_models.py evaluates all models on the same test set.

No SMOTE, no oversampling, no resampling of the data.  Class weights are OFF by default
(your original training uses none); --class_weight sqrt is an optional, clearly-labelled ablation.

Examples (from C:\\CAPSTONE_PROJECT):
  python src\\federated_lnn.py --mode fl    --partition noniid
  python src\\federated_lnn.py --mode fl_dp --partition noniid --sigma 1.0
  add --synthetic to test the code on fake data in about a minute
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score,
                             roc_auc_score, confusion_matrix)
from dp_accounting import dp_event
from dp_accounting.rdp import rdp_privacy_accountant as rdp

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from lnn_model import build_lnn_model, SimpleLiquidLayer      # YOUR model definition

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "revision" / "data" / "processed"
OUT = ROOT / "models" / "federated_lnn"
N_FEAT, SEED, DELTA = 70, 42, 1e-6
MICRO = 512                                  # micro-batch for per-record gradients (memory only)


# ----------------------------------------------------------------- model
def make_model(norm, reg):
    """The ONE place a model is built: your build_lnn_model.  reg = (use_dropout, use_l2)."""
    return build_lnn_model(N_FEAT, norm=norm, use_dropout=reg[0], use_l2=reg[1])


# ----------------------------------------------------------------- privacy accounting
def epsilon_rdp(q, sigma, steps, delta=DELTA):
    """Rényi-DP accountant for the Poisson-subsampled Gaussian mechanism (Google dp_accounting)."""
    if sigma <= 0 or steps == 0:
        return float("inf")
    acc = rdp.RdpAccountant()
    acc.compose(dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(sigma)), steps)
    return acc.get_epsilon(delta)


def epsilon_pld(q, sigma, steps, delta=DELTA):
    """Independent second accountant (privacy-loss distributions) used as a cross-check."""
    try:
        from dp_accounting.pld import pld_privacy_accountant as pld
        acc = pld.PLDAccountant()
        acc.compose(dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(sigma)), steps)
        return acc.get_epsilon(delta)
    except Exception:
        return None


# ----------------------------------------------------------------- DP-SGD
def make_clipped_grad_fn(model, class_w, clip, training):
    """f(x, y) -> SUM over records of per-record gradients, each clipped to L2 norm <= clip."""
    tv = model.trainable_variables
    cw = tf.constant(class_w, tf.float32)

    @tf.function(input_signature=[tf.TensorSpec([None, N_FEAT], tf.float32),
                                  tf.TensorSpec([None], tf.int32)])
    def fn(xb, yb):
        def per_record(args):
            x, y = args
            with tf.GradientTape() as tape:
                p = model(x[None, :], training=training)
                loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y[None], p))
                loss = loss * tf.gather(cw, y)
                if model.losses:                         # L2 terms (original config keeps L2)
                    loss = loss + tf.add_n(model.losses)
            g = tape.gradient(loss, tv)
            g = [tf.zeros_like(v) if gi is None else gi for gi, v in zip(g, tv)]
            norm = tf.sqrt(tf.add_n([tf.reduce_sum(tf.square(gi)) for gi in g]))
            f = tf.minimum(1.0, clip / (norm + 1e-12))
            return [gi * f for gi in g]
        clipped = tf.vectorized_map(per_record, (xb, yb))
        return [tf.reduce_sum(c, axis=0) for c in clipped]
    return fn


def noisy_mean_gradient(summed, sigma, clip, expected_batch):
    """Gaussian mechanism: add N(0, (sigma*clip)^2) to the summed clipped gradients, then average."""
    return [(a + tf.random.normal(tf.shape(a), stddev=sigma * clip)) / expected_batch for a in summed]


class DPWorker:
    """One participant: own model, own Adam, Poisson-sampled DP-SGD."""
    def __init__(self, X, y, class_w, clip, sigma, lr, exp_batch, seed, norm, reg):
        self.X, self.y = X, y
        self.n = len(X)
        self.q = min(1.0, exp_batch / self.n)            # sampling rate
        self.exp_batch = self.q * self.n
        self.clip, self.sigma = clip, sigma
        self.model = make_model(norm, reg)
        self.opt = tf.keras.optimizers.Adam(lr)
        self.fn = make_clipped_grad_fn(self.model, class_w, clip, training=reg[0])   # dropout on/off
        self.rng = np.random.default_rng(seed)
        self.steps_done = 0

    def train_steps(self, steps):
        tv = self.model.trainable_variables
        for _ in range(steps):
            idx = np.flatnonzero(self.rng.random(self.n) < self.q)      # Poisson sampling
            if len(idx) == 0:
                continue
            acc = None
            for s in range(0, len(idx), MICRO):
                sl = idx[s:s + MICRO]
                part = self.fn(tf.constant(self.X[sl]), tf.constant(self.y[sl]))
                acc = part if acc is None else [a + b for a, b in zip(acc, part)]
            self.opt.apply_gradients(zip(noisy_mean_gradient(acc, self.sigma, self.clip,
                                                             self.exp_batch), tv))
            self.steps_done += 1

    def epsilon(self):
        return epsilon_rdp(self.q, self.sigma, self.steps_done)


class PlainWorker:
    """Federated participant with ordinary (non-private) local training."""
    def __init__(self, X, y, class_w, lr, batch, seed, norm, reg):
        self.X, self.y = X, y
        self.n = len(X)
        self.batch = min(batch, self.n)
        self.model = make_model(norm, reg)
        self.model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy")
        self.cw = None if class_w == [1.0, 1.0] else {0: class_w[0], 1: class_w[1]}
        self.rng = np.random.default_rng(seed)

    def train_steps(self, steps):
        for _ in range(steps):
            idx = self.rng.choice(self.n, self.batch, replace=False)
            self.model.train_on_batch(self.X[idx], self.y[idx], class_weight=self.cw)


# ----------------------------------------------------------------- data / evaluation
def load_csv_path(path):
    df = pd.read_csv(path)
    return (df.drop(columns=["Label"]).to_numpy(np.float32), df["Label"].to_numpy(np.int32))

def load_csv(name):
    return load_csv_path(DATA / name)

def synthetic(n, seed):
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.17).astype(np.int32)
    X = r.random((n, N_FEAT)).astype(np.float32) * 0.5
    X[y == 1, :10] += 0.25 + 0.1 * r.random(((y == 1).sum(), 10)).astype(np.float32)
    return np.clip(X, 0, 1), y

def best_threshold(p, y):
    ts = np.concatenate([np.linspace(0.01, 0.05, 5), np.linspace(0.06, 0.95, 90)])
    return float(ts[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in ts]))])

def evaluate(tag, model, Xv, yv, Xt, yt):
    pv = model.predict(Xv, batch_size=8192, verbose=0)[:, 1]
    pt = model.predict(Xt, batch_size=8192, verbose=0)[:, 1]
    th = best_threshold(pv, yv)
    out = []
    for name, t in (("thr=0.50", 0.5), (f"thr={th:.2f}(val-tuned)", th)):
        pred = pt >= t
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        out.append(f"{name}: ACC={(tn + tp) / (tn + fp + fn + tp):.4f} "
                   f"P={precision_score(yt, pred, zero_division=0):.4f} "
                   f"R={recall_score(yt, pred, zero_division=0):.4f} "
                   f"F1={f1_score(yt, pred, zero_division=0):.4f}")
    print(f"[{tag}] " + " | ".join(out) +
          f" | PR-AUC={average_precision_score(yt, pt):.4f} ROC-AUC={roc_auc_score(yt, pt):.4f}", flush=True)


# ----------------------------------------------------------------- main
def main():
    global SEED, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fl_dp", choices=["fl", "fl_dp", "centralized_dp"])
    ap.add_argument("--partition", default="noniid", choices=["iid", "noniid"])
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local_steps", type=int, default=50)
    ap.add_argument("--steps", type=int, default=1500)           # centralized_dp only
    ap.add_argument("--batch", type=int, default=2048)           # expected batch per step
    ap.add_argument("--sigma", type=float, default=1.0)          # DP noise multiplier
    ap.add_argument("--clip", type=float, default=1.0)           # DP clipping norm
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--norm", default=None, choices=["batch", "layer"])   # auto: batch for fl, layer for DP
    ap.add_argument("--no_dropout", action="store_true")         # ablation: remove dropout only (L2 kept)
    ap.add_argument("--no_l2", action="store_true")              # ablation: remove L2 only (dropout kept)
    ap.add_argument("--no_reg", action="store_true")             # ablation: remove dropout AND L2
    ap.add_argument("--class_weight", default="none", choices=["none", "sqrt"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=42)                         # appended to saved file names
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    dp = a.mode != "fl"
    norm = a.norm or ("layer" if dp else "batch")
    if dp and norm == "batch":
        raise SystemExit("BatchNorm cannot be used with DP-SGD (per-record gradients are invalid). Use --norm layer.")
    reg = (not (a.no_dropout or a.no_reg), not (a.no_l2 or a.no_reg))   # (use_dropout, use_l2)
    SEED = a.seed
    OUT = ROOT / "revision" / "models" / f"seed{SEED}"
    tf.keras.utils.set_random_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    if a.synthetic:
        Xtr, ytr = synthetic(40000, 1); Xv, yv = synthetic(8000, 2); Xt, yt = synthetic(8000, 3)
    else:
        Xtr, ytr = load_csv("train_scaled.csv")
        Xv, yv = load_csv("validation_scaled.csv")
        Xt, yt = load_csv("test_scaled.csv")
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    class_w = [1.0, 1.0] if a.class_weight == "none" else [1.0, float(np.sqrt(n0 / n1))]
    print(f"mode={a.mode} norm={norm} dropout={reg[0]} L2={reg[1]} class_weights={class_w} (NO SMOTE / oversampling)")
    print(f"train={len(ytr):,} benign={n0:,} attack={n1:,}")

    t0 = time.time()
    info = {"mode": a.mode, "partition": a.partition if a.mode != "centralized_dp" else None,
            "norm": norm, "dropout": reg[0], "l2": reg[1], "class_weights": class_w,
            "lr": a.lr, "batch": a.batch, "seed": SEED, "synthetic": a.synthetic}
    name = f"{a.mode}_{a.partition}" if a.mode != "centralized_dp" else "centralized_dp"
    name += a.tag

    if a.mode == "centralized_dp":
        w = DPWorker(Xtr, ytr, class_w, a.clip, a.sigma, a.lr, a.batch, SEED, norm, reg)
        chunk = max(1, a.steps // 6)
        while w.steps_done < a.steps:
            w.train_steps(min(chunk, a.steps - w.steps_done))
            evaluate(f"DP steps={w.steps_done} eps={w.epsilon():.2f}", w.model, Xv, yv, Xt, yt)
        final, privacy = w.model, [(w.q, w.steps_done)]
    else:
        if a.partition == "noniid" and not a.synthetic:
            cdir = ROOT / "revision" / "data" / "federated_clients_noniid"
            data = [load_csv_path(cdir / f"client_{i}.csv") for i in range(1, a.clients + 1)]
        else:
            perm = np.random.default_rng(SEED).permutation(len(Xtr))
            data = [(Xtr[p], ytr[p]) for p in np.array_split(perm, a.clients)]
        if dp:
            workers = [DPWorker(Xc, yc, class_w, a.clip, a.sigma, a.lr, a.batch, SEED + i, norm, reg)
                       for i, (Xc, yc) in enumerate(data)]
        else:
            workers = [PlainWorker(Xc, yc, class_w, a.lr, a.batch, SEED + i, norm, reg)
                       for i, (Xc, yc) in enumerate(data)]
        for i, (Xc, yc) in enumerate(data):
            print(f"client {i + 1}: {len(yc):,} records, attack share {yc.mean():.3f}")
        final = make_model(norm, reg)
        sizes = np.array([len(d[1]) for d in data], dtype=np.float64)
        wts = sizes / sizes.sum()
        for r in range(a.rounds):
            gw = final.get_weights()
            new = [np.zeros_like(x) for x in gw]
            for wk, f in zip(workers, wts):
                wk.model.set_weights(gw)
                wk.train_steps(a.local_steps)
                for j, x in enumerate(wk.model.get_weights()):       # FedAvg (incl. BatchNorm statistics)
                    new[j] += f * x
            final.set_weights(new)
            if r % 5 == 4 or r == a.rounds - 1:
                tag = (f"FL+DP round={r + 1} eps={max(w.epsilon() for w in workers):.2f}" if dp
                       else f"FL round={r + 1}")
                evaluate(tag, final, Xv, yv, Xt, yt)
        privacy = [(w.q, w.steps_done) for w in workers] if dp else []
        info.update({"rounds": a.rounds, "local_steps": a.local_steps,
                     "client_sizes": [int(s) for s in sizes]})

    if dp:   # final privacy accounting with two independent accountants
        r_eps = [epsilon_rdp(q, a.sigma, s) for q, s in privacy]
        p_eps = [epsilon_pld(q, a.sigma, s) for q, s in privacy]
        info.update({"sigma": a.sigma, "clip": a.clip, "delta": DELTA,
                     "sampling_rate_per_client": [q for q, _ in privacy],
                     "steps_per_client": [s for _, s in privacy],
                     "epsilon_rdp_per_client": r_eps, "epsilon_rdp_max": max(r_eps),
                     "epsilon_pld_per_client": p_eps,
                     "epsilon_pld_max": (max(p for p in p_eps if p is not None)
                                         if any(p is not None for p in p_eps) else None)})
        print(f"PRIVACY: delta={DELTA}  eps(RDP, reported)={max(r_eps):.3f}  "
              f"eps(PLD, cross-check)={info['epsilon_pld_max']}")
    final.save(OUT / f"{name}.keras")
    json.dump(info, open(OUT / f"{name}.json", "w"), indent=2)
    print(f"saved {OUT / (name + '.keras')} and .json | done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()