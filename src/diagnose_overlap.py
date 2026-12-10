r"""
diagnose_overlap.py  -  put in  src/        READ-ONLY: changes no file, trains nothing.

Follow-up to check_split_overlap.py (which found duplicated rows inside the splits and rows shared
between train and test). This script answers:
  1. WHERE do the duplicates come from?  (compares the RAW files train/validation/test.csv with the
     SCALED files; and shows whether the duplicated rows are attacks or benign)
  2. HOW MANY copies do records have?  (matters for the DP guarantee: a record with k copies is protected
     by at most k x epsilon, group privacy)
  3. HOW MUCH do they change the results?  (evaluates the four saved models on the full test set and on a
     'de-overlapped' test set = test rows that do not occur in train, each remaining row once.
     Sensitivity analysis only: nothing is retrained, the main results stay as they are.)

Run (from C:\CAPSTONE_PROJECT, environment active):
   python src\diagnose_overlap.py > outputs\dp_results\diagnose_overlap.txt 2>&1
   type outputs\dp_results\diagnose_overlap.txt
Options: --skip_raw (skip the raw files), --skip_eval (skip the model evaluation)
"""
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
DEFAULT = [("A. Centralized LNN (original)", "models/lnn_phase2_best.keras"),
           ("B. Federated LNN (original)", "models/federated_lnn/fl_noniid_r20.keras"),
           ("C. Federated LNN, same arch as DP, no DP", "models/federated_lnn/fl_noniid_same_arch_r20.keras"),
           ("D. Federated LNN + DP-SGD", "models/federated_lnn/fl_dp_noniid.keras")]
EPS_DP, DELTA = 1.9074, 1e-6


def load(path, dtype):
    df = pd.read_csv(path)
    y = df["Label"].to_numpy(np.int64)
    X = df.drop(columns=["Label"]).to_numpy(dtype)
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(np.uint64)
    with np.errstate(over="ignore"):
        hf = h * np.uint64(1000003) + (y + 1).astype(np.uint64)
    return X, y, hf


def dup_stats(name, files, dtype):
    H = {}
    for split in ("train", "validation", "test"):
        _, y, h = load(files[split], dtype)
        H[split] = (h, y)
    print(f"\n--- {name} files ---")
    print(f"{'':22s}{'rows':>12s}{'duplicated rows':>18s}")
    for s in H:
        h = H[s][0]; print(f"{s:22s}{len(h):>12,}{len(h) - len(np.unique(h)):>18,}")
    for a, b in (("train", "test"), ("train", "validation"), ("validation", "test")):
        print(f"rows of {b} that also occur in {a}: {int(np.isin(H[b][0], H[a][0]).sum()):,}")
    return H


def metrics(y, p, t=0.5):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return {"acc": (tp + tn) / len(y), "prec": tp / (tp + fp) if tp + fp else float("nan"),
            "rec": tp / (tp + fn) if tp + fn else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, "fpr": fp / (fp + tn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_raw", action="store_true")
    ap.add_argument("--skip_eval", action="store_true")
    a = ap.parse_args()

    print("=" * 90); print("1. WHERE DO THE DUPLICATES COME FROM?"); print("=" * 90)
    Hs = dup_stats("SCALED (float32, used for training)", {s: DATA / f"{s}_scaled.csv" for s in ("train", "validation", "test")}, np.float32)
    if not a.skip_raw:
        Hr = dup_stats("RAW (unscaled, binary label, written by preprocess.py)", {s: DATA / f"{s}.csv" for s in ("train", "validation", "test")}, np.float64)
        raw_dup = sum(len(Hr[s][0]) - len(np.unique(Hr[s][0])) for s in Hr)
        sc_dup = sum(len(Hs[s][0]) - len(np.unique(Hs[s][0])) for s in Hs)
        print("\nReading:")
        if raw_dup >= 0.9 * sc_dup:
            print("  The duplicates are already in the RAW files, so scaling/float32 did not create them.")
            print("  Consistent with preprocess.py: duplicates are removed (step 3) BEFORE the labels become binary (step 4),")
            print("  so rows identical in all 70 features but with different attack names are kept, then become identical.")
        elif raw_dup == 0:
            print("  The raw files contain NO duplicates, so the duplicates are created by scaling / float32 rounding")
            print("  (distinct raw rows that become identical after MinMax scaling and rounding).")
        else:
            print(f"  Raw files hold {raw_dup:,} duplicated rows against {sc_dup:,} in the scaled files: both causes play a role.")

    htr, ytr = Hs["train"]
    u, idx, cnt = np.unique(htr, return_inverse=True, return_counts=True)
    ytr_by_hash = pd.Series(ytr).groupby(htr).first()
    multi = cnt >= 2
    dup_extra_rows = int((cnt[multi] - 1).sum())
    print("\n" + "=" * 90); print("2. HOW MANY COPIES DO TRAIN RECORDS HAVE?"); print("=" * 90)
    print(f"distinct training records: {len(u):,}   records with 2 or more copies: {int(multi.sum()):,}   extra copies: {dup_extra_rows:,}")
    for k in (2, 3, 4):
        print(f"  records with exactly {k} copies: {int((cnt == k).sum()):,}")
    print(f"  records with 5 or more copies: {int((cnt >= 5).sum()):,}   (maximum copies of one record: {int(cnt.max()):,})")
    lab = ytr_by_hash.reindex(u).to_numpy()
    print(f"  share of duplicated records that are attacks (label 1): {100 * float((lab[multi] == 1).mean()):.1f}%")
    kmax = int(cnt.max())
    eps_k = kmax * EPS_DP
    d_k = DELTA * (math.exp(kmax * EPS_DP) - 1) / (math.exp(EPS_DP) - 1) if eps_k < 700 else float("inf")
    print(f"\n  DP note: the guarantee epsilon={EPS_DP}, delta={DELTA:g} is per training row. A record present k times is protected by at")
    print(f"  most k x epsilon (group privacy). For the record with the most copies (k={kmax:,}) that bound is epsilon <= {eps_k:,.1f}")
    print(f"  (delta <= {d_k:.2e}); for a record with 2 copies it is epsilon <= {2 * EPS_DP:.2f}. Most training records have a single copy.")

    if a.skip_eval:
        return
    print("\n" + "=" * 90); print("3. HOW MUCH DO THEY CHANGE THE RESULTS? (sensitivity analysis, threshold 0.5, no retraining)"); print("=" * 90)
    import tensorflow as tf
    from lnn_model import SimpleLiquidLayer
    Xte, yte, hte = load(DATA / "test_scaled.csv", np.float32)
    in_train = np.isin(hte, htr)
    first = np.zeros(len(hte), bool); first[np.unique(hte, return_index=True)[1]] = True
    clean = (~in_train) & first
    print(f"full test set: {len(yte):,} rows | test rows also in train: {int(in_train.sum()):,} | repeated inside test: {int((~first).sum()):,}"
          f" | de-overlapped test set: {int(clean.sum()):,} rows ({100 * clean.mean():.2f}% kept)")
    print(f"removed rows by label: benign {int(((yte == 0) & ~clean).sum()):,}, attack {int(((yte == 1) & ~clean).sum()):,}\n")
    rows = []
    for label, path in DEFAULT:
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        if not p.exists():
            print(f"MISSING MODEL (nothing invented): {label}: {p}"); continue
        model = tf.keras.models.load_model(p, compile=False, custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer})
        prob = model.predict(Xte, batch_size=8192, verbose=0)[:, 1]
        mf, mc = metrics(yte, prob), metrics(yte[clean], prob[clean])
        rows.append({"Model": label, **{f"{k}_full": v for k, v in mf.items()}, **{f"{k}_deoverlapped": v for k, v in mc.items()}})
        print(label)
        print(f"   {'':16s}{'Accuracy':>10s}{'Precision':>10s}{'Recall':>9s}{'F1':>9s}{'FPR':>9s}")
        print(f"   {'full test':16s}{mf['acc']:10.4f}{mf['prec']:10.4f}{mf['rec']:9.4f}{mf['f1']:9.4f}{mf['fpr']:9.4f}")
        print(f"   {'de-overlapped':16s}{mc['acc']:10.4f}{mc['prec']:10.4f}{mc['rec']:9.4f}{mc['f1']:9.4f}{mc['fpr']:9.4f}")
        print(f"   {'difference':16s}{mc['acc'] - mf['acc']:+10.4f}{mc['prec'] - mf['prec']:+10.4f}{mc['rec'] - mf['rec']:+9.4f}{mc['f1'] - mf['f1']:+9.4f}{mc['fpr'] - mf['fpr']:+9.4f}\n")
    out = ROOT / "outputs" / "dp_results"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "overlap_sensitivity.csv", index=False)
    print("saved", out / "overlap_sensitivity.csv")
    print("\nNote: the de-overlapped set is for analysis only. The main results (full test set) are unchanged.")


if __name__ == "__main__":
    main()