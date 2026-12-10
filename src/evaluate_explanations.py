r"""
evaluate_explanations.py  -  put in  src/        Limitation 2, step 2.   READ-ONLY for your models/data.

Measures whether the SHAP explanations made by explain_shap.py can be trusted and compared:
  1. FAITHFULNESS (deletion test). For every explained flow, the k features that SHAP ranks as most
     supportive of the model's decision are replaced by their training mean. If the explanation is
     faithful, the confidence in the decision must fall clearly more than when k RANDOM features are
     replaced. Also compared with one global ranking applied to all flows.
  2. STABILITY. Global importance from two independent runs (different seed => different flows,
     background and SHAP sampling) is compared with Spearman rank correlation and top-10 overlap.
  3. AGREEMENT between models. Do the private model D and the baseline A rely on the same features?
     Global rank correlation, top-k overlap, and the per-flow correlation of the two explanations.
  4. CONCENTRATION. How many features carry 80% of the total importance.

Run (from C:\CAPSTONE_PROJECT, environment active) after explain_shap.py:
   python src\evaluate_explanations.py
   python src\evaluate_explanations.py --replicate xai_v2_seed43     (adds the stability test; create it with
                                      python src\explain_shap.py --seed 43 --out xai_v2_seed43)
Output: outputs\xai_v2\explanation_metrics.json, faithfulness_deletion.csv, fig_xai_faithfulness.png, fig_xai_agreement.png
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lnn_model import SimpleLiquidLayer

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
PATHS = {"A": "models/lnn_phase2_best.keras", "D": "models/federated_lnn/fl_dp_noniid.keras"}
KS = [1, 2, 3, 5, 10, 20]
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "savefig.dpi": 300, "pdf.fonttype": 42})


def top_overlap(a, b, k):
    sa, sb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(sa & sb) / len(sa | sb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="xai_v2")
    ap.add_argument("--replicate", default=None, help="second explain_shap run (other seed) for the stability test")
    ap.add_argument("--random_draws", type=int, default=20)
    a = ap.parse_args()
    out = ROOT / "outputs" / a.dir
    rng = np.random.default_rng(0)

    Z = {t: np.load(out / f"{t}_shap.npz", allow_pickle=True) for t in ("A", "D") if (out / f"{t}_shap.npz").exists()}
    if not Z:
        raise SystemExit(f"no *_shap.npz found in {out}: run explain_shap.py first")
    feats = list(next(iter(Z.values()))["features"])
    train = pd.read_csv(DATA / "train_scaled.csv", nrows=200000)
    mean_train = train[feats].to_numpy(np.float32).mean(0)
    test = pd.read_csv(DATA / "test_scaled.csv")
    Xall = test[feats].to_numpy(np.float32)
    metrics = {}

    # ------------------------------------------------------------------ 1. faithfulness
    rows = []
    for t, z in Z.items():
        V, prob, idx = z["values"], z["prob_attack"], z["test_index"]
        X = Xall[idx]
        model = tf.keras.models.load_model(ROOT / PATHS[t], compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
        predict = lambda M: model.predict(M, batch_size=16384, verbose=0)[:, 1]
        att = prob >= 0.5
        for group, mask in (("attack-predicted", att), ("benign-predicted", ~att)):
            if mask.sum() == 0:
                continue
            Xi, Vi, pi = X[mask], V[mask], prob[mask]
            sign = 1.0 if group == "attack-predicted" else -1.0
            conf = pi if group == "attack-predicted" else 1 - pi                         # confidence in the decision
            glob = np.argsort(-(sign * Vi).mean(0))                                      # one global ranking for the group
            for k in KS:
                def drop(order_fn):
                    M = Xi.copy()
                    for r in range(len(M)):
                        cols = order_fn(r); M[r, cols] = mean_train[cols]
                    p2 = predict(M)
                    return float((conf - (p2 if group == "attack-predicted" else 1 - p2)).mean())
                d_shap = drop(lambda r: np.argsort(-(sign * Vi[r]))[:k])
                d_glob = drop(lambda r: glob[:k])
                d_rand = float(np.mean([drop(lambda r: rng.choice(len(feats), k, replace=False)) for _ in range(a.random_draws)]))
                rows.append({"model": t, "group": group, "n_flows": int(mask.sum()), "k_features_removed": k,
                             "drop_SHAP_ranking": d_shap, "drop_global_ranking": d_glob, "drop_random": d_rand})
            print(f"[{t}] {group}: done ({int(mask.sum())} flows)")
    fd = pd.DataFrame(rows); fd.to_csv(out / "faithfulness_deletion.csv", index=False)
    metrics["faithfulness_deletion"] = fd.round(4).to_dict("records")
    print("\nFAITHFULNESS: mean drop in the confidence of the decision when k features are replaced by the training mean")
    print(fd.round(3).to_string(index=False))

    # ------------------------------------------------------------------ 2. stability, 3. agreement, 4. concentration
    imp = {t: pd.read_csv(out / f"{t}_importance.csv").set_index("feature").reindex(feats) for t in Z}
    metrics["concentration"] = {}
    for t in Z:
        v = np.sort(imp[t].mean_abs_attack.to_numpy())[::-1]; cum = np.cumsum(v) / v.sum()
        metrics["concentration"][t] = {"features_for_50pct": int(np.searchsorted(cum, 0.5) + 1), "features_for_80pct": int(np.searchsorted(cum, 0.8) + 1),
                                       "top1_share": float(v[0] / v.sum()), "top5_share": float(cum[4]), "top10_share": float(cum[9])}
    print("\nCONCENTRATION (attack flows):", json.dumps(metrics["concentration"]))

    if a.replicate:
        rep = ROOT / "outputs" / a.replicate; metrics["stability"] = {}
        for t in Z:
            f = rep / f"{t}_importance.csv"
            if not f.exists():
                print(f"(replicate for {t} missing)"); continue
            r2 = pd.read_csv(f).set_index("feature").reindex(feats)
            x1, x2 = imp[t].mean_abs_attack.to_numpy(), r2.mean_abs_attack.to_numpy()
            metrics["stability"][t] = {"spearman_all_70": float(spearmanr(x1, x2)[0]), "top10_jaccard": top_overlap(x1, x2, 10), "top20_jaccard": top_overlap(x1, x2, 20)}
        print("\nSTABILITY (two independent runs):", json.dumps(metrics["stability"]))

    if "A" in Z and "D" in Z:
        xa, xd = imp["A"].mean_abs_attack.to_numpy(), imp["D"].mean_abs_attack.to_numpy()
        pa, pd_ = Z["A"]["prob_attack"] >= 0.5, Z["D"]["prob_attack"] >= 0.5
        same = np.flatnonzero((pa == pd_) & (Z["A"]["test_index"] == Z["D"]["test_index"]))
        per_flow = [spearmanr(Z["A"]["values"][i], Z["D"]["values"][i])[0] for i in same]
        metrics["agreement_A_vs_D"] = {"spearman_global_all_70": float(spearmanr(xa, xd)[0]), "top5_jaccard": top_overlap(xa, xd, 5),
                                       "top10_jaccard": top_overlap(xa, xd, 10), "top20_jaccard": top_overlap(xa, xd, 20),
                                       "per_flow_spearman_mean": float(np.nanmean(per_flow)), "per_flow_spearman_median": float(np.nanmedian(per_flow)),
                                       "flows_with_same_decision": int(len(same))}
        print("\nAGREEMENT A vs D:", json.dumps(metrics["agreement_A_vs_D"]))
        fig, ax = plt.subplots(figsize=(3.45, 3.2))
        ax.scatter(xa, xd, s=14, facecolor="white", edgecolor="black", linewidth=0.7)
        lim = [min(xa[xa > 0].min(), xd[xd > 0].min()) * 0.7, max(xa.max(), xd.max()) * 1.4]
        ax.plot(lim, lim, color="gray", ls="--", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        for j in np.argsort(-(xa + xd))[:5]:
            ax.annotate(feats[j], (xa[j], xd[j]), textcoords="offset points", xytext=(3, 3), fontsize=5.8)
        ax.set_xlabel("Mean |SHAP| of A: centralized"); ax.set_ylabel("Mean |SHAP| of D: federated + DP-SGD")
        ax.set_title(f"Spearman ρ = {metrics['agreement_A_vs_D']['spearman_global_all_70']:.2f}", fontsize=7.5); ax.grid(alpha=0.25)
        fig.tight_layout(); fig.savefig(out / "fig_xai_agreement.png", bbox_inches="tight"); fig.savefig(out / "fig_xai_agreement.pdf", bbox_inches="tight"); plt.close(fig)

    # ------------------------------------------------------------------ faithfulness figure
    groups = ["attack-predicted", "benign-predicted"]
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.7), squeeze=False)
    for ax, g in zip(axs[0], groups):
        for t, mk, mf in (("A", "o", "black"), ("D", "D", "white")):
            d = fd[(fd.model == t) & (fd.group == g)]
            if d.empty: continue
            ax.plot(d.k_features_removed, d.drop_SHAP_ranking, color="black", ls="-", marker=mk, mfc=mf, ms=4, lw=1.2, label=f"{t}: SHAP ranking")
            ax.plot(d.k_features_removed, d.drop_global_ranking, color="#555555", ls="--", marker=mk, mfc=mf, ms=3.5, lw=1.0, label=f"{t}: global ranking")
            ax.plot(d.k_features_removed, d.drop_random, color="#999999", ls=":", marker=mk, mfc=mf, ms=3.5, lw=1.2, label=f"{t}: random features")
        ax.set_title(g.replace("-", " ") + " flows", fontsize=8); ax.set_xlabel("Number of features replaced by the training mean (k)")
        ax.set_ylabel("Drop in confidence of the decision"); ax.grid(alpha=0.25)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(out / "fig_xai_faithfulness.png", bbox_inches="tight"); fig.savefig(out / "fig_xai_faithfulness.pdf", bbox_inches="tight"); plt.close(fig)

    json.dump(metrics, open(out / "explanation_metrics.json", "w"), indent=2)
    print("\nsaved to", out)


if __name__ == "__main__":
    main()