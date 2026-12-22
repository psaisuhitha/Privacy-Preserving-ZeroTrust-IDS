r"""
13_lira_attack.py  -  step 2: ONLINE LiRA (Carlini et al. 2022) with a per-class global variance.  READ-ONLY with respect to every
existing file; it writes only revision\mia\lira_*.csv / .json.

Distributions (from the shadow models of 12_lira_shadows.py; every challenge point is IN for N/2 shadows and OUT for N/2 shadows):
   mu_in(x)  = mean confidence margin of x over the shadows that TRAINED on x
   mu_out(x) = mean confidence margin of x over the shadows that did NOT train on x
   sigma_c   = pooled std per class (within-group spread of the shadow margins, IN and OUT pooled)
Score of a target model with margin s on point x:   Lambda = log N(s; mu_in, sigma_c^2) - log N(s; mu_out, sigma_c^2)    (larger = member)
Also reported: the OFFLINE score (s - mu_out)/sigma_c (uses only the OUT shadows) and the simple loss-threshold baseline (score = s).
members = 20,000 training rows; non-members = 20,000 validation rows.  Targets: seeds 1-5 of models C and D.
NOTE: with few shadows the per-point IN/OUT means are noisy, so the ONLINE score can be weaker than the OFFLINE one (planted-signal self-test:
online AUC 0.57 vs offline 0.62 at shift 0.5).  All three attacks are reported; for a privacy AUDIT the strongest measured attack is the relevant lower bound.
Reported: AUC, TPR at FPR 0.1% / 1% / 10%, best balanced accuracy, 95% bootstrap CIs, for ALL points and ATTACK-class points only.
Checks: (a) non-members are OUT for target and shadows -> offline score should have mean ~0 and std ~sqrt(1+2/N) (1.12 for N=8, because mu_out is estimated from N/2 shadows);
        (b) LEAVE-ONE-SHADOW-OUT: each shadow is attacked as if it were the target using the other shadows (ground truth known).
For D the DP bound  TPR <= exp(eps)*FPR + delta  is printed next to the measured TPR.

Usage:  python revision\13_lira_attack.py                 (models C and D, seeds 1-5)
        python revision\13_lira_attack.py --synthetic --seeds 1     (self-test on fake data)
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf
from scipy import stats
from sklearn.metrics import roc_curve, auc as _auc

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from lnn_model import SimpleLiquidLayer

FPRS = (0.001, 0.01, 0.1)
FILES = {"C": "fl_noniid_C", "D": "fl_dp_noniid_D"}


def margin(model, X, y):                                                     # identical to 12_lira_shadows.py
    feat = tf.keras.Model(model.input, model.get_layer("classifier_dense_64").output)
    h = feat.predict(X, batch_size=8192, verbose=0).astype(np.float64)
    W, b = [w.astype(np.float64) for w in model.get_layer("classification_output").get_weights()]
    z = h @ W + b; i = np.arange(len(y))
    zz = z[:200] - z[:200].max(1, keepdims=True); sm = np.exp(zz) / np.exp(zz).sum(1, keepdims=True)
    assert np.abs(sm - model.predict(X[:200], verbose=0)).max() < 1e-4, "logit reconstruction mismatch"
    return z[i, y] - z[i, 1 - y]


def fit_shadows(S, M, y, excl=None):
    """IN/OUT means per point and per-class pooled sigma; excl = index of a shadow to leave out."""
    keep = [i for i in range(len(S)) if i != excl]; S, M = S[keep], M[keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        i_ = np.where(M, S, np.nan); o_ = np.where(~M, S, np.nan)
        mu_in, mu_out = np.nanmean(i_, 0), np.nanmean(o_, 0)
        v_in, v_out = np.nanvar(i_, 0, ddof=1), np.nanvar(o_, 0, ddof=1)
    sig = {k: float(np.sqrt(0.5 * (np.nanmean(v_in[y == k]) + np.nanmean(v_out[y == k])))) for k in (0, 1)}
    sg = np.where(y == 1, sig[1], sig[0])
    return mu_in, mu_out, sg, sig


def scores(s, mu_in, mu_out, sg):
    lam = ((s - mu_out) ** 2 - (s - mu_in) ** 2) / (2 * sg ** 2)               # log-likelihood ratio, equal variances
    return lam, (s - mu_out) / sg


def curve_stats(lab, score):
    fpr, tpr, _ = roc_curve(lab, score)
    return {"auc": float(_auc(fpr, tpr)), **{f"tpr@{f:g}": float(tpr[fpr <= f].max()) for f in FPRS},
            "bal_acc": float(((tpr + 1 - fpr) / 2).max())}


def with_ci(lab, score, rng, boot):
    base = curve_stats(lab, score); mem = np.flatnonzero(lab == 1); non = np.flatnonzero(lab == 0)
    reps = []
    for _ in range(boot):
        idx = np.r_[rng.choice(mem, len(mem)), rng.choice(non, len(non))]
        reps.append(curve_stats(lab[idx], score[idx]))
    out = {}
    for k, v in base.items():
        r = np.array([x[k] for x in reps]); out[k] = v; out[k + "_lo"] = float(np.percentile(r, 2.5)); out[k + "_hi"] = float(np.percentile(r, 97.5))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["C", "D"], choices=["C", "D"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    MIA = ROOT / "revision" / ("mia_synthetic" if a.synthetic else "mia")
    c = np.load(MIA / "challenge.npz"); X, y, mem = c["X"], c["y"].astype(np.int64), c["is_member"]
    lab = mem.astype(int); rng = np.random.default_rng(7)
    rows, diag = [], {}
    for m in a.models:
        fs = [f for f in sorted((MIA / f"shadows_{m}").glob("shadow_*.npz")) if ".tmp" not in f.name]
        sh = [np.load(f) for f in fs]
        if len(sh) < 4 or len(sh) % 2:
            print(f"model {m}: {len(sh)} shadows found - need an even number >= 4, skipped"); continue
        S = np.stack([s["s"] for s in sh]); M = np.stack([s["in_mask"] for s in sh]).astype(bool); metas = [json.loads(str(s["meta"])) for s in sh]
        assert (M.sum(0) == len(sh) // 2).all(), "IN/OUT design is not balanced"
        mu_in, mu_out, sg, sig = fit_shadows(S, M, y)
        sep = (mu_in - mu_out) / sg
        diag[m] = {"n_shadows": len(sh), "sigma_benign": sig[0], "sigma_attack": sig[1], "shadow_median_separation_in_sigma": float(np.median(sep)),
                   "shadow_test_acc": [d["test_acc"] for d in metas], "shadow_test_f1": [d["test_f1"] for d in metas],
                   "shadow_test_roc_auc": [d["test_roc_auc"] for d in metas], "shadow_eps_rdp": [d["epsilon_rdp_max"] for d in metas]}
        print(f"\n===== model {m}: {len(sh)} shadows ({len(sh) // 2} IN + {len(sh) // 2} OUT per point), sigma benign {sig[0]:.3f}, attack {sig[1]:.3f} =====")
        print(f"  shadows on the clean test set: acc {np.mean(diag[m]['shadow_test_acc']):.4f}, F1 {np.mean(diag[m]['shadow_test_f1']):.4f}")
        print(f"  median (mu_in - mu_out)/sigma over challenge points: {np.median(sep):+.3f}")
        if len(sh) >= 6:                                                          # leave-one-shadow-out check
            loo = []
            for j in range(len(sh)):
                a_, b_, g_, _ = fit_shadows(S, M, y, excl=j)
                lam, _ = scores(S[j], a_, b_, g_); r = curve_stats(M[j].astype(int), lam); loo.append(r)
            diag[m]["leave_one_shadow_out"] = {k: float(np.mean([r[k] for r in loo])) for k in loo[0]}
            print("  leave-one-shadow-out (shadows attacked as targets): AUC %.4f | TPR@0.1%% %.4f @1%% %.4f @10%% %.4f"
                  % (diag[m]["leave_one_shadow_out"]["auc"], diag[m]["leave_one_shadow_out"]["tpr@0.001"], diag[m]["leave_one_shadow_out"]["tpr@0.01"], diag[m]["leave_one_shadow_out"]["tpr@0.1"]))
        for sd_ in a.seeds:
            f = ROOT / "revision" / "models" / f"seed{sd_}" / (FILES[m] + ".keras")
            if not f.exists():
                print(f"  seed {sd_}: {f.name} missing, skipped"); continue
            model = tf.keras.models.load_model(f, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
            st = margin(model, X, y); lam, zoff = scores(st, mu_in, mu_out, sg); nm = ~mem
            diag[m][f"seed{sd_}_nonmember_offline_z_mean"] = float(zoff[nm].mean()); diag[m][f"seed{sd_}_nonmember_offline_z_std"] = float(zoff[nm].std())
            info = json.load(open(f.with_suffix(".json"))); eps = info.get("epsilon_rdp_max"); epp = info.get("epsilon_pld_max"); dl = info.get("delta")
            for view, sel in (("all", np.ones(len(y), bool)), ("attack-class", y == 1)):
                for name, sc in (("LiRA-online", lam), ("LiRA-offline", zoff), ("loss-threshold", st)):
                    r = with_ci(lab[sel], sc[sel], rng, a.boot)
                    rows.append({"model": m, "seed": sd_, "view": view, "attack": name, "n_members": int(mem[sel].sum()), "n_nonmembers": int((~mem[sel]).sum()), **r,
                                 "eps_rdp": eps, "eps_pld": epp, "delta": dl})
            r = [x for x in rows if x["model"] == m and x["seed"] == sd_ and x["view"] == "all" and x["attack"] == "LiRA-online"][0]
            print(f"  seed {sd_}: online LiRA AUC {r['auc']:.4f} [{r['auc_lo']:.4f},{r['auc_hi']:.4f}] | TPR@0.1% {r['tpr@0.001']:.4f} @1% {r['tpr@0.01']:.4f} @10% {r['tpr@0.1']:.4f} | non-member offline z mean {zoff[nm].mean():+.3f} std {zoff[nm].std():.3f}")
    if not rows:
        raise SystemExit("nothing to report")
    d = pd.DataFrame(rows); d.to_csv(MIA / "lira_per_target.csv", index=False)
    json.dump(diag, open(MIA / "lira_diagnostics.json", "w"), indent=2)
    keys = ["auc", "tpr@0.001", "tpr@0.01", "tpr@0.1", "bal_acc"]; out = []
    for (m, v, at), g in d.groupby(["model", "view", "attack"]):
        n = len(g); r = {"model": m, "view": v, "attack": at, "n_target_seeds": n}
        for k in keys:
            sdv = g[k].std(ddof=1) if n > 1 else np.nan; ci = stats.t.ppf(.975, n - 1) * sdv / np.sqrt(n) if n > 1 else np.nan
            r[k] = f"{g[k].mean():.4f} ± {ci:.4f}"
        if m == "D" and g["eps_rdp"].notna().any():
            e, dl = g["eps_rdp"].max(), g["delta"].iloc[0]; ep = g["eps_pld"].max()
            for f_ in FPRS:
                r[f"DP bound TPR@{f_:g} (RDP eps)"] = f"{min(1.0, np.exp(e) * f_ + dl):.4f}"
                r[f"DP bound TPR@{f_:g} (PLD eps)"] = f"{min(1.0, np.exp(ep) * f_ + dl):.4f}"
        out.append(r)
    s = pd.DataFrame(out); s.to_csv(MIA / "lira_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nSUMMARY (mean ± 95% t-CI over target seeds; bootstrap CIs per target are in lira_per_target.csv)")
    print(s[["model", "view", "attack", "n_target_seeds"] + keys].to_string(index=False))
    print("\nDP upper bounds (any attack must satisfy TPR <= e^eps * FPR + delta), worst-case client:")
    print(s[s.model == "D"].drop_duplicates("model")[[c for c in s.columns if c.startswith("DP bound")]].T.to_string(header=False) if (s.model == "D").any() else "n/a")


if __name__ == "__main__":
    main()