"""
check_split_overlap.py  -  put in  src/        READ-ONLY: changes no file.
 
Checks, on the ACTUAL data files, that
  1. no record is duplicated inside train, validation or test,
  2. no record appears in two different splits (train / validation / test),
  3. the 5 federated client files contain every training record exactly once
     (nothing duplicated, nothing lost) and none of them appears in validation or test.
Rows are compared on all 70 scaled features + Label (as float32, the precision used for training).
 
Run (from C:\CAPSTONE_PROJECT, environment active):   python src\check_split_overlap.py
Takes about 2 to 4 minutes (reads the three CSV files and the client files; estimate).
"""
from pathlib import Path
import numpy as np
import pandas as pd
 
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
CLIENTS = ROOT / "data" / "federated_clients_noniid"
results = []
 
def check(name, ok, detail=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
 
def load(path):
    df = pd.read_csv(path)
    y = df["Label"].to_numpy(np.int64)
    X = df.drop(columns=["Label"]).to_numpy(np.float32)
    h_feat = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(np.uint64)
    with np.errstate(over="ignore"):
        h_full = h_feat * np.uint64(1000003) + (y + 1).astype(np.uint64)      # features + label
    return h_feat, h_full, y
 
def dups(h):
    return len(h) - len(np.unique(h))
 
print("reading splits ...")
tr_f, tr, ytr = load(DATA / "train_scaled.csv")
va_f, va, yva = load(DATA / "validation_scaled.csv")
te_f, te, yte = load(DATA / "test_scaled.csv")
print(f"train={len(tr):,}  validation={len(va):,}  test={len(te):,}\n")
 
for name, h in (("train", tr), ("validation", va), ("test", te)):
    d = dups(h)
    check(f"No duplicated record inside {name}", d == 0, f"{d:,} duplicated rows")
for (n1, h1), (n2, h2) in ((("train", tr), ("test", te)), (("train", tr), ("validation", va)), (("validation", va), ("test", te))):
    c = int(np.isin(h2, h1).sum())
    check(f"No record shared between {n1} and {n2}", c == 0, f"{c:,} shared rows")
 
# same feature vector (label ignored) in train and test: informative, not an error by itself
tr_pairs = pd.DataFrame({"h": tr_f, "y": ytr}).drop_duplicates()
te_pairs = pd.DataFrame({"h": te_f, "y": yte})
m = te_pairs.merge(tr_pairs, on="h", suffixes=("_test", "_train"))
print(f"INFO  test rows whose feature vector (label ignored) also occurs in train: {len(m):,} "
      f"({100 * len(m) / len(te):.3f}% of test); of these, {int((m.y_test != m.y_train).sum()):,} have a different label")
 
if CLIENTS.exists():
    parts = []
    for i in range(1, 6):
        p = CLIENTS / f"client_{i}.csv"
        if not p.exists():
            check(f"client_{i}.csv exists", False, str(p)); continue
        parts.append(load(p)[1])
    allc = np.concatenate(parts)
    print(f"\nclient files: {[len(p) for p in parts]} rows, total {len(allc):,}")
    check("Client rows add up to the training set size", len(allc) == len(tr), f"{len(allc):,} vs {len(tr):,}")
    check("Clients hold exactly the training records, each exactly once (nothing duplicated or lost)",
          np.array_equal(np.sort(allc), np.sort(tr)))
    check("No client record appears in validation or test", int(np.isin(allc, np.concatenate([va, te])).sum()) == 0)
else:
    print(f"\n(client folder not found: {CLIENTS}; client checks skipped)")
 
print(f"\n{sum(results)}/{len(results)} checks passed")
 