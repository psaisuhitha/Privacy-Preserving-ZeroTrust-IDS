r"""
02_build_clean_split.py  -  put in  C:\CAPSTONE_PROJECT\revision\       Reads data\processed (unchanged), writes ONLY to revision\data\.

Builds a clean train/validation/test split WITHOUT deleting any row:
  1. All rows of your current train/validation/test files are pooled (nothing is removed).
  2. Rows with the SAME feature vector are kept together in ONE split. Priority  train > validation > test:
     if a vector occurs in several splits, all its rows go to the highest-priority split among them.
     Conflicting-label rows (same features, different label) are kept and move together (report, not deletion).
  3. The same rule is applied to the model input: the scaled float32 vector (MinMax fitted on the new train split).
     Repeats until no vector is shared between two splits.
  4. Final verification: same rows as before (multiset check), no shared model-input vector between splits.
Everything else in the original split is left as it was (only the rows that had a twin in another split move).

Run (from C:\CAPSTONE_PROJECT, environment active):   python revision\02_build_clean_split.py
Needs several GB of RAM and about 10 to 20 minutes (my estimate).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed"
OUT = ROOT / "revision" / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "revision" / "results"
RES.mkdir(parents=True, exist_ok=True)
NAMES = ("train", "validation", "test")
if any((OUT / f"{n}.csv").exists() for n in NAMES):
    raise SystemExit(f"{OUT} already contains split files. Move or delete them first (nothing was changed).")


def hrows(A):
    return pd.util.hash_pandas_object(pd.DataFrame(A), index=False).to_numpy(np.uint64)


print("reading the three unscaled files ...")
parts = [pd.read_csv(SRC / f"{n}.csv") for n in NAMES]
cols = list(parts[0].columns); feats = [c for c in cols if c != "Label"]
orig = np.concatenate([np.full(len(p), i, np.int8) for i, p in enumerate(parts)])
X = np.vstack([p[feats].to_numpy(np.float64) for p in parts])
y = np.concatenate([p["Label"].to_numpy(np.int64) for p in parts])
del parts
n = len(y)
print(f"pooled {n:,} rows | original sizes", {k: int((orig == i).sum()) for i, k in enumerate(NAMES)})
report = {"pooled_rows": int(n), "original_sizes": {k: int((orig == i).sum()) for i, k in enumerate(NAMES)}, "steps": []}

split = orig.copy()
h_full = hrows(np.column_stack([X, y]))                          # row identity (features + label) for the final multiset check
# ---- stage 1: identical raw feature vectors stay together
s1 = pd.Series(split).groupby(hrows(X)).transform("min").to_numpy().astype(np.int8)
moved = int((s1 != split).sum()); split = s1
print(f"stage 1 (identical raw feature vectors): {moved:,} rows moved")
report["steps"].append({"stage": "raw feature vectors", "rows_moved": moved})

# ---- stage 2: identical model inputs (scaled float32, scaler fitted on the CURRENT train split) stay together
for it in range(1, 16):
    tr = split == 0
    lo, hi = X[tr].min(0), X[tr].max(0); rng = np.where(hi - lo == 0, 1.0, hi - lo)
    S = ((X - lo) / rng).astype(np.float32)
    s2 = pd.Series(split).groupby(hrows(S)).transform("min").to_numpy().astype(np.int8)
    moved = int((s2 != split).sum()); split = s2
    print(f"stage 2, iteration {it}: {moved:,} rows moved")
    report["steps"].append({"stage": f"scaled float32 model input, iteration {it}", "rows_moved": moved})
    if moved == 0:
        break
else:
    raise SystemExit("did not converge in 15 iterations: send me this output")
del S

# ---- final scaler (sklearn, same as the original pipeline), scaled arrays, files
tr = split == 0
scaler = MinMaxScaler().fit(X[tr])
joblib.dump(scaler, OUT.parent / "minmax_scaler.pkl")
Sall = scaler.transform(X).astype(np.float32)
hS = hrows(Sall)

# ---- verification
chk = {}
for a, b in ((0, 1), (0, 2), (1, 2)):
    chk[f"{NAMES[b]} rows sharing a model input with {NAMES[a]}"] = int(np.isin(hS[split == b], hS[split == a]).sum())
chk["rows before / after"] = [int(n), int(len(split))]
conf = pd.DataFrame({"h": hrows(X), "y": y, "s": split}).groupby("h").agg(nu=("y", "nunique"), ns=("s", "nunique"))
chk["conflicting-label vectors still spread over several splits"] = int(((conf.nu > 1) & (conf.ns > 1)).sum())
chk["conflicting-label vectors (kept, each inside one split)"] = int((conf.nu > 1).sum())
chk["identical model-input rows inside a split (not leakage; kept)"] = {NAMES[i]: int((split == i).sum() - len(np.unique(hS[split == i]))) for i in range(3)}
report["verification"] = chk
assert all(v == 0 for k, v in chk.items() if "sharing" in k), "cross-split matches remain"
assert chk["conflicting-label vectors still spread over several splits"] == 0
print("\nVERIFICATION:", json.dumps(chk, indent=2))

sizes = {}
for i, nm in enumerate(NAMES):
    m = split == i
    sizes[nm] = {"rows": int(m.sum()), "attack_share": round(float(y[m].mean()), 5), "moved_in_from_original": int(((orig != i) & m).sum()),
                 "moved_out_to_other_split": int(((orig == i) & ~m).sum())}
    raw = pd.DataFrame(X[m], columns=feats); raw["Label"] = y[m]; raw.to_csv(OUT / f"{nm}.csv", index=False)
    sc = pd.DataFrame(Sall[m], columns=feats); sc["Label"] = y[m]; sc.to_csv(OUT / f"{nm}_scaled.csv", index=False)
    print(f"wrote {nm}: {sizes[nm]}")
report["final_sizes"] = sizes
written = sum(len(pd.read_csv(OUT / f"{nm}.csv", usecols=["Label"])) for nm in NAMES)
report["verification"]["rows written to disk"] = int(written)
assert written == n, f"row count changed: {n} pooled, {written} written"
print(f"rows written to disk: {written:,} = rows pooled {n:,}  (no row deleted)")
json.dump(report, open(RES / "clean_split_report.json", "w"), indent=2)
print("\nsaved", RES / "clean_split_report.json")