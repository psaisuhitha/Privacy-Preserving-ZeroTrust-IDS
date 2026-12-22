r"""
11_trace_conflicts_to_raw.py - LOW-MEMORY, READ-ONLY. Run at low priority:   start "" /low /b /wait python revision\11_trace_conflicts_to_raw.py
Where do the conflicting-label vectors come from? Finds every conflicting vector (same 70 features, labels 0 and 1) in the processed files,
then searches the ORIGINAL CICIDS2017 CSV files (data\CICIDS2017) for those rows and reports, per conflict:
   source file, row number, ORIGINAL multi-class label, and whether any of the 70 feature cells was inf/NaN in the raw file
   (cleaning replaces inf/NaN by 0 BEFORE duplicates are checked, so such a conflict would be created by the cleaning, not by the dataset).
Writes revision\diagnostics\conflict_origin.csv and conflict_origin_summary.json. Takes a few minutes.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "revision" / "data" / "processed"; RAW = ROOT / "data" / "CICIDS2017"; OUT = ROOT / "revision" / "diagnostics"; OUT.mkdir(parents=True, exist_ok=True)
CH = 200_000; K1 = "0123456789abcdef"; K2 = "fedcba9876543210"
def key(A):
    df = pd.DataFrame(A)
    return np.column_stack([pd.util.hash_pandas_object(df, index=False, hash_key=K1).to_numpy(np.uint64), pd.util.hash_pandas_object(df, index=False, hash_key=K2).to_numpy(np.uint64)])
feats = [c for c in pd.read_csv(P / "train.csv", nrows=0).columns if c != "Label"]
ks, ys = [], []
for s in ("train", "validation", "test"):
    for ch in pd.read_csv(P / f"{s}.csv", chunksize=CH):
        ks.append(key(ch[feats].to_numpy(np.float64))); ys.append(ch["Label"].to_numpy(np.int64))
k = np.vstack(ks); y = np.concatenate(ys)
g = pd.DataFrame({"a": k[:, 0], "b": k[:, 1], "y": y}).groupby(["a", "b"]).y.nunique()
conf = g[g > 1].index
print(f"conflicting-label vectors in the processed data: {len(conf)}")
confidx = pd.MultiIndex.from_tuples(list(conf)) if len(conf) else None
found = []
files = sorted(RAW.glob("*.csv"))
for f in files:
    try: it = pd.read_csv(f, low_memory=False, chunksize=CH)
    except UnicodeDecodeError: it = pd.read_csv(f, low_memory=False, chunksize=CH, encoding="latin-1")
    base = 0
    for ch in it:
        ch.columns = ch.columns.str.strip()
        orig = ch[feats].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
        flag = ~np.isfinite(orig).all(axis=1)                       # inf or NaN anywhere in the 70 features of the raw row
        cl = np.where(np.isfinite(orig), orig, 0.0)                 # same cleaning as preprocess.py (inf -> NaN -> 0)
        kk = key(cl)
        if confidx is not None:
            hit = pd.MultiIndex.from_arrays([kk[:, 0], kk[:, 1]]).isin(confidx)
            for i in np.flatnonzero(hit):
                found.append({"file": f.name, "row_in_file": base + int(i), "orig_label": str(ch["Label"].iloc[i]).strip(), "raw_had_inf_or_nan": bool(flag[i]),
                              "ka": int(kk[i, 0]), "kb": int(kk[i, 1])})
        base += len(ch)
    print("scanned", f.name)
d = pd.DataFrame(found)
if d.empty: raise SystemExit("no conflicting rows were found in the raw files: check the paths")
d["group"] = d.groupby(["ka", "kb"]).ngroup(); d["is_benign"] = d.orig_label.str.upper().eq("BENIGN")
sumry = d.groupby("group").agg(n_raw_rows=("file", "size"), has_benign=("is_benign", "any"), has_attack=("is_benign", lambda v: (~v).any()), any_inf_or_nan=("raw_had_inf_or_nan", "any"),
                               labels=("orig_label", lambda v: "|".join(sorted(set(v)))), files=("file", lambda v: "|".join(sorted(set(v)))))
d.drop(columns=["ka", "kb"]).to_csv(OUT / "conflict_origin.csv", index=False)
res = {"conflicting_vectors_processed": int(len(conf)), "found_in_raw_files": int(len(sumry)),
       "raw_files_contain_BOTH_a_benign_and_an_attack_row_with_identical_cleaned_features": int((sumry.has_benign & sumry.has_attack).sum()),
       "of_these_without_any_inf_or_NaN_in_the_raw_rows (genuine dataset conflict)": int(((sumry.has_benign & sumry.has_attack) & ~sumry.any_inf_or_nan).sum()),
       "of_these_with_inf_or_NaN (created by cleaning)": int(((sumry.has_benign & sumry.has_attack) & sumry.any_inf_or_nan).sum()),
       "attack_types_in_conflicts": d[~d.is_benign].orig_label.value_counts().to_dict(), "source_files": d.file.value_counts().to_dict()}
json.dump(res, open(OUT / "conflict_origin_summary.json", "w"), indent=2); print(json.dumps(res, indent=2)); print("saved", OUT)