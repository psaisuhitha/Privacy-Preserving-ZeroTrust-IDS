r"""
12_lira_shadows.py  -  step 1 of the membership-inference audit: ONLINE LiRA (Carlini et al. 2022), IN and OUT distributions.

WHAT IT DOES
  1. Builds the CHALLENGE SET once (revision\mia\challenge.npz):
       members     = 20,000 random rows of the training set whose model input occurs exactly once in train
       non-members = 20,000 random rows of the validation set whose model input occurs exactly once in validation
     (rows whose model input is repeated are skipped so that no identical twin of a member sits in the shadow data)
  2. Trains N SHADOW models with EXACTLY the recipe of the target model (C or D):
       same LNN (lnn_model.build_lnn_model, LayerNorm, no dropout, L2 kept), same FedAvg (5 non-IID clients, 20 rounds x 50 steps,
       batch 2048, Adam 1e-3), for D the same DP-SGD (sigma 1.0, clip 1.0, Poisson sampling).  Worker classes are IMPORTED from
       05_federated_seed.py (not copied), only the 12-line FedAvg loop is mirrored.
     Shadow training data = the training set WITHOUT the 20,000 member challenge rows  PLUS  a random half of the 40,000 challenge
     points (the IN points of that shadow), re-partitioned over 5 clients with the same class-dependent probabilities as
     03_make_clients.py (new random seed per shadow).  Shadows come in COMPLEMENTARY PAIRS (shadow 2k+1 uses mask m, shadow 2k+2
     uses NOT m), so every challenge point is IN for exactly N/2 shadows and OUT for exactly N/2 shadows.  The training-set size of a
     shadow is therefore the same as the target's (about 1.78M rows), which keeps the DP sampling rates and epsilon comparable.
  3. Stores, for every shadow, the confidence margin  s = z_true - z_other  (logit scale) of the 40,000 challenge points and the IN mask.

Nothing existing is touched: only revision\mia\ is written.  Finished shadows are skipped, so it can be stopped and restarted.

Usage (from C:\CAPSTONE_PROJECT, venv active):
  python revision\12_lira_shadows.py --model C --n_shadows 8
  python revision\12_lira_shadows.py --model D --n_shadows 8
  python revision\12_lira_shadows.py --model D --n_shadows 8 --synthetic     (1-2 minute self-test on fake data)
"""
import argparse, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import roc_auc_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("fed05", ROOT / "revision" / "05_federated_seed.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)     # DPWorker, PlainWorker, make_model, load_csv, synthetic

NORMAL_PROBS = np.array([0.30, 0.25, 0.20, 0.15, 0.10]); ATTACK_PROBS = np.array([0.05, 0.10, 0.17, 0.25, 0.43])   # same as 03_make_clients.py
NORM, REG, CLASS_W = "layer", (False, True), [1.0, 1.0]       # C and D recipe: LayerNorm, no dropout, L2 kept, no class weights


def margin(model, X, y):
    """Confidence margin on the logit scale, z_true - z_other, computed from the layer before the softmax (float64)."""
    feat = tf.keras.Model(model.input, model.get_layer("classifier_dense_64").output)
    h = feat.predict(X, batch_size=8192, verbose=0).astype(np.float64)
    W, b = [w.astype(np.float64) for w in model.get_layer("classification_output").get_weights()]
    z = h @ W + b
    i = np.arange(len(y))
    p = model.predict(X[:200], verbose=0)                                  # self-check against the model's own softmax
    zz = z[:200] - z[:200].max(1, keepdims=True); sm = np.exp(zz) / np.exp(zz).sum(1, keepdims=True)
    assert np.abs(sm - p).max() < 1e-4, "logit reconstruction does not match the model output"
    return z[i, y] - z[i, 1 - y]


def unique_rows(X):
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False)
    return np.flatnonzero(~h.duplicated(keep=False).to_numpy())


def clients_from(X, y, seed):
    rng = np.random.default_rng(seed); a = np.empty(len(y), np.int8)
    for cls, p in ((0, NORMAL_PROBS), (1, ATTACK_PROBS)):
        pos = np.flatnonzero(y == cls); a[pos] = rng.choice(5, size=len(pos), p=p)
    return [(X[a == k], y[a == k]) for k in range(5)]


def train_shadow(kind, data, seed, rounds, local_steps, batch):
    tf.keras.utils.set_random_seed(seed)
    if kind == "D":
        workers = [F.DPWorker(Xc, yc, CLASS_W, 1.0, 1.0, 1e-3, batch, seed + i, NORM, REG) for i, (Xc, yc) in enumerate(data)]
    else:
        workers = [F.PlainWorker(Xc, yc, CLASS_W, 1e-3, batch, seed + i, NORM, REG) for i, (Xc, yc) in enumerate(data)]
    final = F.make_model(NORM, REG)
    sizes = np.array([len(d[1]) for d in data], dtype=np.float64); wts = sizes / sizes.sum()
    for r in range(rounds):                                                  # mirrors 05_federated_seed.py lines 266-274
        gw = final.get_weights(); new = [np.zeros_like(x) for x in gw]
        for wk, f in zip(workers, wts):
            wk.model.set_weights(gw); wk.train_steps(local_steps)
            for j, x in enumerate(wk.model.get_weights()):
                new[j] += f * x
        final.set_weights(new)
        print(f"   round {r + 1}/{rounds}", flush=True)
    eps = [w.epsilon() for w in workers] if kind == "D" else None
    return final, sizes, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["C", "D"])
    ap.add_argument("--n_shadows", type=int, default=8, help="must be even (complementary pairs)")
    ap.add_argument("--n_challenge", type=int, default=20000, help="members and non-members each")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    if a.n_shadows % 2:
        raise SystemExit("--n_shadows must be even (complementary IN/OUT pairs)")
    rounds, local_steps, batch = (2, 5, 512) if a.synthetic else (20, 50, 2048)
    n_ch = 500 if a.synthetic else a.n_challenge
    MIA = ROOT / "revision" / ("mia_synthetic" if a.synthetic else "mia"); SH = MIA / f"shadows_{a.model}"
    SH.mkdir(parents=True, exist_ok=True)

    if a.synthetic:
        Xtr, ytr = F.synthetic(40000, 1); Xva, yva = F.synthetic(8000, 2); Xte, yte = F.synthetic(8000, 3)
    else:
        Xtr, ytr = F.load_csv("train_scaled.csv"); Xva, yva = F.load_csv("validation_scaled.csv"); Xte, yte = F.load_csv("test_scaled.csv")
    print(f"train {len(ytr):,}  validation {len(yva):,}  test {len(yte):,}")

    cf = MIA / "challenge.npz"
    if cf.exists():
        c = np.load(cf); mem_idx = c["member_idx"]
        assert len(mem_idx) == n_ch, "challenge.npz exists with a different size - not overwriting"
        print("challenge set loaded from", cf)
    else:
        rng = np.random.default_rng(2024)
        ut, uv = unique_rows(Xtr), unique_rows(Xva)
        mem_idx = np.sort(rng.choice(ut, n_ch, replace=False)); non_idx = np.sort(rng.choice(uv, n_ch, replace=False))
        np.savez(cf, member_idx=mem_idx, nonmember_idx=non_idx,
                 X=np.vstack([Xtr[mem_idx], Xva[non_idx]]), y=np.r_[ytr[mem_idx], yva[non_idx]].astype(np.int32),
                 is_member=np.r_[np.ones(n_ch, bool), np.zeros(n_ch, bool)],
                 train_rows_with_unique_input=len(ut), validation_rows_with_unique_input=len(uv))
        print(f"challenge set saved: {n_ch:,} members + {n_ch:,} non-members "
              f"(eligible: train {len(ut):,}/{len(ytr):,}, validation {len(uv):,}/{len(yva):,})")
    c = np.load(cf); Xc_ch, yc_ch = c["X"], c["y"]
    keep = np.ones(len(ytr), bool); keep[mem_idx] = False
    Xs, ys = Xtr[keep], ytr[keep]; del Xtr, ytr
    print(f"shadow base pool = train without member challenge rows: {len(ys):,} rows, attack share {ys.mean():.4f}")

    for j in range(a.n_shadows):
        out = SH / f"shadow_{j + 1}.npz"
        if out.exists():
            print(f"shadow {j + 1}: already done, skipped"); continue
        seed = 1001 + j
        print(f"\n=== shadow {j + 1}/{a.n_shadows} (model {a.model}, seed {seed}) ===", flush=True)
        mrng = np.random.default_rng(3000 + j // 2); half = mrng.random(len(yc_ch)) < 0.5
        in_mask = half if j % 2 == 0 else ~half                              # complementary pair: IN for exactly one of the two
        t0 = time.time()
        data = clients_from(np.vstack([Xs, Xc_ch[in_mask]]), np.r_[ys, yc_ch[in_mask]].astype(np.int32), 2001 + j)
        print("   clients:", [len(d[1]) for d in data], "attack share:", [round(float(d[1].mean()), 3) for d in data])
        final, sizes, eps = train_shadow(a.model, data, seed, rounds, local_steps, batch); del data
        s = margin(final, Xc_ch, yc_ch)
        pt = final.predict(Xte, batch_size=8192, verbose=0)[:, 1]
        meta = {"model": a.model, "shadow": j + 1, "seed": seed, "client_sizes": [int(x) for x in sizes],
                "test_acc": float(((pt >= .5) == yte).mean()), "test_f1": float(f1_score(yte, pt >= .5)), "test_roc_auc": float(roc_auc_score(yte, pt)),
                "epsilon_rdp_max": (max(eps) if eps else None), "seconds": round(time.time() - t0)}
        tmp = SH / f"shadow_{j + 1}.tmp.npz"; np.savez(tmp, s=s, in_mask=in_mask, meta=json.dumps(meta)); os.replace(tmp, out)
        final.save(SH / f"shadow_{j + 1}.keras")
        print(f"   shadow {j + 1} done in {meta['seconds']}s | test acc {meta['test_acc']:.4f} F1 {meta['test_f1']:.4f} ROC-AUC {meta['test_roc_auc']:.4f} | eps(RDP)={meta['epsilon_rdp_max']}", flush=True)
    print("\nall requested shadows finished")


if __name__ == "__main__":
    main()