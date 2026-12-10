r"""
explain_shap.py  -  put in  src/        Limitation 2 (explainability), step 1.   READ-ONLY for your models/data.

Explains WHY the centralized baseline (A) and the private federated model (D) flag a flow, with SHAP.
Compared with the earlier explain_lnn_shap.py it fixes:
  * explains a balanced sample of ATTACK and BENIGN test flows (the old random sample was ~83% benign,
    so "top features for attack prediction" were averaged mostly over benign flows),
  * far more Kernel-SHAP samples per flow (old: 100 for 70 features, which is very noisy; default now 1000),
  * a background taken from the TRAINING data (k-means summary), not from the explained sample,
  * explains BOTH models, so the explanations can be compared (step 2),
  * local explanations of single flows with RAW feature values (via your minmax_scaler.pkl) and the
    Zero Trust decision (Allow / Monitor / Deny) of zat_policy.py,
  * saves the raw SHAP values (.npz) so the explanations can be evaluated for faithfulness and stability.

Run (from C:\CAPSTONE_PROJECT, environment active; first install:  pip install shap):
   python src\explain_shap.py                               full run (balanced 300 + 300 flows per model)
   python src\explain_shap.py --n_attack 20 --n_benign 20   quick trial first (recommended)
   python src\explain_shap.py --seed 43 --out xai_v2_seed43 repeat with other seed (used for the stability test)
Output folder: outputs\<out>\   (default outputs\xai_v2\)
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lnn_model import SimpleLiquidLayer

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MODELS = [("A", "A: Centralized LNN", "models/lnn_phase2_best.keras"),
          ("D", "D: Federated + DP-SGD", "models/federated_lnn/fl_dp_noniid.keras")]
THETA_ALLOW, THETA_DENY = 0.85, 0.50          # worked example of the base paper (zat_policy.py defaults)

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.6, "savefig.dpi": 300, "pdf.fonttype": 42})


def decide(p_benign):
    try:
        from zat_policy import ZATPolicy
        return ZATPolicy().decide_access(p_benign)
    except Exception:                                       # same rule as Eq. (9) of the base paper
        return "Allow" if p_benign > THETA_ALLOW else ("Monitor" if p_benign > THETA_DENY else "Deny")


def load_scaler():
    for name in ("minmax_scaler.pkl",):
        p = ROOT / "models" / name
        if p.exists():
            try:
                import joblib
                return joblib.load(p)
            except Exception:
                import pickle
                return pickle.load(open(p, "rb"))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_attack", type=int, default=300)
    ap.add_argument("--n_benign", type=int, default=300)
    ap.add_argument("--background", type=int, default=40, help="k-means centroids of the training background")
    ap.add_argument("--nsamples", type=int, default=1000, help="Kernel SHAP coalition samples per flow")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="xai_v2")
    ap.add_argument("--models", nargs="*", help='optional "Tag=path" pairs, e.g. A=models/lnn_phase2_best.keras')
    a = ap.parse_args()
    out = ROOT / "outputs" / a.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    models = MODELS if not a.models else [(t.split("=")[0], t.split("=")[0], t.split("=", 1)[1]) for t in a.models]

    # ------------------------------------------------------------------ data
    test = pd.read_csv(DATA / "test_scaled.csv")
    feats = [c for c in test.columns if c != "Label"]
    Xte, yte = test[feats].to_numpy(np.float32), test["Label"].to_numpy(np.int64)
    ia = rng.choice(np.flatnonzero(yte == 1), min(a.n_attack, int((yte == 1).sum())), replace=False)
    ib = rng.choice(np.flatnonzero(yte == 0), min(a.n_benign, int((yte == 0).sum())), replace=False)
    idx = np.concatenate([ia, ib]); X, y = Xte[idx], yte[idx]
    train = pd.read_csv(DATA / "train_scaled.csv", nrows=200000)          # file is in random order
    bg_raw = train[feats].to_numpy(np.float32)[rng.choice(min(len(train), 200000), 2000, replace=False)]
    background = shap.kmeans(bg_raw, a.background)
    scaler = load_scaler()
    print(f"explaining {len(y)} test flows ({int((y == 1).sum())} attack, {int((y == 0).sum())} benign), "
          f"background = {a.background} k-means centroids of 2,000 training rows, nsamples = {a.nsamples}")

    summary = {"settings": vars(a), "features": feats, "models": {}}
    tops = {}
    local_rows = []
    for tag, title, path in models:
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        if not p.exists():
            print(f"MISSING MODEL (nothing invented): {tag}: {p}"); continue
        model = tf.keras.models.load_model(p, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
        f = lambda Z: model.predict(np.asarray(Z, np.float32), batch_size=16384, verbose=0)[:, 1]
        prob = f(X)
        explainer = shap.KernelExplainer(f, background)
        np.random.seed(a.seed)
        vals, t0, chunk = [], time.time(), 25
        for s in range(0, len(X), chunk):
            v = np.asarray(explainer.shap_values(X[s:s + chunk], nsamples=a.nsamples, silent=True))
            vals.append(v.reshape(len(X[s:s + chunk]), -1))
            done = min(s + chunk, len(X)); el = time.time() - t0
            print(f"  [{tag}] {done}/{len(X)} flows  elapsed {el / 60:.1f} min  ETA {el / done * (len(X) - done) / 60:.1f} min", flush=True)
        V = np.concatenate(vals)
        base = float(np.ravel(explainer.expected_value)[0])
        np.savez_compressed(out / f"{tag}_shap.npz", values=V, expected_value=base, prob_attack=prob, y=y, test_index=idx, features=np.array(feats))

        att, ben = y == 1, y == 0
        imp = pd.DataFrame({"feature": feats, "mean_abs_all": np.abs(V).mean(0),
                            "mean_abs_attack": np.abs(V[att]).mean(0), "mean_abs_benign": np.abs(V[ben]).mean(0)})
        imp["rank_attack"] = imp.mean_abs_attack.rank(ascending=False).astype(int)
        imp = imp.sort_values("mean_abs_attack", ascending=False)
        imp.to_csv(out / f"{tag}_importance.csv", index=False)
        tops[tag] = (title, imp.head(12))
        gap = np.abs(V.sum(1) + base - prob)
        summary["models"][tag] = {"path": str(path), "expected_value": base, "minutes": round((time.time() - t0) / 60, 2),
                                  "additivity_gap_mean": float(gap.mean()), "additivity_gap_max": float(gap.max()),
                                  "top10_attack": imp.head(10)[["feature", "mean_abs_attack"]].to_dict("records")}
        print(f"  [{tag}] done in {(time.time() - t0) / 60:.1f} min | top-5 (attack flows): {', '.join(imp.feature.head(5))}")

        # ---------------------------------------------------------- local examples with raw values and the ZT decision
        pred = prob >= 0.5
        cats = {"TP": np.flatnonzero((y == 1) & pred), "FN": np.flatnonzero((y == 1) & ~pred),
                "FP": np.flatnonzero((y == 0) & pred), "TN": np.flatnonzero((y == 0) & ~pred)}
        for cat, ids in cats.items():
            if len(ids) == 0:
                continue
            order = ids[np.argsort(-prob[ids])] if cat in ("TP", "FP") else ids[np.argsort(prob[ids])]
            for i in order[:2]:
                raw = scaler.inverse_transform(X[i:i + 1])[0] if scaler is not None else X[i]
                top = np.argsort(-np.abs(V[i]))[:5]
                local_rows.append({"model": tag, "category": cat, "test_row": int(idx[i]), "true_label": int(y[i]),
                                   "P_attack": round(float(prob[i]), 4), "ZT_decision": decide(1 - float(prob[i])),
                                   "risk_score": round(float(prob[i]), 4),
                                   **{f"top{k + 1}": f"{feats[j]} = {raw[j]:.4g} ({V[i, j]:+.3f})" for k, j in enumerate(top)}})
                local_rows[-1]["_i"] = int(i); local_rows[-1]["_V"] = V[i]; local_rows[-1]["_raw"] = raw

    # ------------------------------------------------------------------ outputs
    if local_rows:
        pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in local_rows]).to_csv(out / "local_examples.csv", index=False)
    json.dump(summary, open(out / "xai_summary.json", "w"), indent=2)

    if tops:                                                              # global importance figure (grey, paper style)
        fig, axs = plt.subplots(1, len(tops), figsize=(7.1, 3.1), squeeze=False)
        for ax, (tag, (title, df)) in zip(axs[0], tops.items()):
            d = df.iloc[::-1]
            ax.barh(d.feature, d.mean_abs_attack, color="#555555" if tag == "D" else "#bdbdbd", edgecolor="black", linewidth=0.5,
                    hatch="" if tag == "D" else "//")
            ax.set_title(title, fontsize=8); ax.set_xlabel("Mean |SHAP| on attack flows (effect on P(attack))", fontsize=7)
            ax.tick_params(labelsize=6.5); ax.grid(axis="x", alpha=0.25)
        fig.tight_layout(); fig.savefig(out / "fig_xai_global.png", bbox_inches="tight"); fig.savefig(out / "fig_xai_global.pdf", bbox_inches="tight"); plt.close(fig)

    shown = [r for r in local_rows if r["model"] == ("D" if any(t == "D" for t, _, _ in models) else local_rows[0]["model"]) and r["category"] in ("TP", "FN")]
    shown = [next((r for r in shown if r["category"] == c), None) for c in ("TP", "FN")]
    shown = [r for r in shown if r is not None]
    if shown:
        fig, axs = plt.subplots(1, len(shown), figsize=(7.1, 2.8), squeeze=False)
        for ax, r in zip(axs[0], shown):
            v, raw = r["_V"], r["_raw"]; top = np.argsort(-np.abs(v))[:8][::-1]
            ax.barh([f"{feats[j]} = {raw[j]:.3g}" for j in top], v[top], color=["#444444" if v[j] > 0 else "white" for j in top],
                    edgecolor="black", linewidth=0.6, hatch=None)
            ax.axvline(0, color="black", lw=0.6)
            kind = {"TP": "attack detected", "FN": "attack missed"}[r["category"]]
            ax.set_title(f"Model {r['model']}: {kind}\nP(attack) = {r['P_attack']:.3f}, decision: {r['ZT_decision']}", fontsize=7.5)
            ax.set_xlabel("SHAP value (dark: towards attack, white: towards benign)", fontsize=6.5); ax.tick_params(labelsize=6.2)
        fig.tight_layout(); fig.savefig(out / "fig_xai_local.png", bbox_inches="tight"); fig.savefig(out / "fig_xai_local.pdf", bbox_inches="tight"); plt.close(fig)
    print("\nsaved to", out)
    for fn in sorted(out.iterdir()): print("  ", fn.name)


if __name__ == "__main__":
    main()