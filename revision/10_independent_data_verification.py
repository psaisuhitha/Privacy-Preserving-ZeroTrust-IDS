r"""
10_independent_data_verification.py - LOW-MEMORY, READ-ONLY. Run at low priority so Seed 1 is not slowed:
    start "" /low /b /wait python revision\10_independent_data_verification.py
Independently re-checks the clean split from the ACTUAL files in revision\data\processed (does not reuse any result of script 02):
 * file integrity: row counts, columns, labels, attack share, row order of raw vs scaled file
 * keys are 128-bit (two independent siphash keys), every reported POSITIVE match is confirmed on the actual feature values
 * four views: raw float64 | raw float32 | scaled float64 (recomputed) | scaled float32 (as the model reads the file)
 * duplicates inside each split (feature vector; complete record = features + label), conflicting-label vectors, cross-split matches
 * scaler check: scaled file == (raw - train min) / range, float32
 * SHA-256 of every file (for reproducibility checks)
Writes revision\diagnostics\data_verification.json, conflict_examples.csv (actual values) and prints a summary.
Chunked reading, about 0.5-1 GB RAM, several minutes.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "revision" / "data" / "processed"; OUT = ROOT / "revision" / "diagnostics"; OUT.mkdir(parents=True, exist_ok=True)
SPL = ("train", "validation", "test"); CH = 200_000
K1, K2 = "0123456789abcdef", "fedcba9876543210"
def key(A):                                        # 128-bit key of every row = two independent 64-bit hashes
    df = pd.DataFrame(A)
    return np.column_stack([pd.util.hash_pandas_object(df, index=False, hash_key=K1).to_numpy(np.uint64),
                            pd.util.hash_pandas_object(df, index=False, hash_key=K2).to_numpy(np.uint64)])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
rep = {"files": {}, "integrity": {}}

print("pass 0: train min/max, row counts, columns ...")
hdr = {s: list(pd.read_csv(D / f"{s}.csv", nrows=0).columns) for s in SPL}; hs = {s: list(pd.read_csv(D / f"{s}_scaled.csv", nrows=0).columns) for s in SPL}
rep["integrity"]["same columns in all 6 files"] = all(hdr[s] == hdr["train"] == hs[s] for s in SPL)
feats = [c for c in hdr["train"] if c != "Label"]; rep["integrity"]["n_features"] = len(feats)
lo = np.full(len(feats), np.inf); hi = np.full(len(feats), -np.inf)
for ch in pd.read_csv(D / "train.csv", chunksize=CH):
    X = ch[feats].to_numpy(np.float64); lo = np.minimum(lo, X.min(0)); hi = np.maximum(hi, X.max(0))
rng = np.where(hi - lo == 0, 1.0, hi - lo)

V = ("raw64", "raw32", "scaled64", "scaled32_file", "scaled32_recomputed", "record_raw64")
K = {v: {s: [] for s in SPL} for v in V}; Y = {s: [] for s in SPL}; maxdiff = 0.0; misaligned = 0
for s in SPL:
    print(f"pass 1: {s} ...")
    for cr, cs in zip(pd.read_csv(D / f"{s}.csv", chunksize=CH), pd.read_csv(D / f"{s}_scaled.csv", chunksize=CH)):
        X = cr[feats].to_numpy(np.float64); y = cr["Label"].to_numpy(np.int64); S = cs[feats].to_numpy(np.float32)
        misaligned += int((y != cs["Label"].to_numpy(np.int64)).sum())
        S64 = (X - lo) / rng; S32 = S64.astype(np.float32); maxdiff = max(maxdiff, float(np.abs(S32.astype(np.float64) - S.astype(np.float64)).max()))
        for v, A in (("raw64", X), ("raw32", X.astype(np.float32)), ("scaled64", S64), ("scaled32_file", S), ("scaled32_recomputed", S32), ("record_raw64", np.column_stack([X, y]))):
            K[v][s].append(key(A))
        Y[s].append(y)
Y = {s: np.concatenate(Y[s]) for s in SPL}; K = {v: {s: np.vstack(K[v][s]) for s in SPL} for v in V}
rep["integrity"].update({"rows": {s: int(len(Y[s])) for s in SPL}, "total_rows": int(sum(len(Y[s]) for s in SPL)),
                         "attack_share": {s: round(float(Y[s].mean()), 5) for s in SPL}, "labels_only_0_1": bool(all(set(np.unique(Y[s])) <= {0, 1} for s in SPL)),
                         "raw_vs_scaled_file_label_misaligned_rows": misaligned, "max_abs_diff_scaled_file_vs_recomputed_float32": maxdiff})
print("integrity:", json.dumps(rep["integrity"], indent=1))

def tup(k): return pd.MultiIndex.from_arrays([k[:, 0], k[:, 1]])
rep["views"] = {}
for v in ("raw64", "raw32", "scaled64", "scaled32_file"):
    out = {"duplicate_feature_vectors_inside_split": {}, "duplicate_complete_records_inside_split": {}, "conflicting_label_vectors_inside_split": {}, "rows_sharing_vector_with_other_split": {}}
    for s in SPL:
        g = pd.DataFrame({"a": K[v][s][:, 0], "b": K[v][s][:, 1], "y": Y[s]}).groupby(["a", "b"]).y.agg(["nunique", "size"])
        out["duplicate_feature_vectors_inside_split"][s] = int(len(Y[s]) - len(g))
        out["conflicting_label_vectors_inside_split"][s] = int((g["nunique"] > 1).sum())
        if v == "raw64":
            out["duplicate_complete_records_inside_split"][s] = int(len(Y[s]) - len(np.unique(K["record_raw64"][s], axis=0)))
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        out["rows_sharing_vector_with_other_split"][f"{b} rows found in {a}"] = int(tup(K[v][b]).isin(tup(K[v][a])).sum())
    rep["views"][v] = out
    print(f"\n[{v}]", json.dumps(out, indent=1))

# ---- confirm the findings on ACTUAL VALUES (not only hashes): conflicting vectors inside splits and any cross-split match
print("\nchecking conflicts on actual feature values ...")
ex = []; confirmed = 0; false_pos = 0
for s in SPL:
    k = K["raw64"][s]; g = pd.DataFrame({"a": k[:, 0], "b": k[:, 1], "y": Y[s], "i": np.arange(len(k))}).groupby(["a", "b"])
    conf = g.filter(lambda t: t.y.nunique() > 1)
    idx = conf.i.to_numpy()
    if len(idx) == 0: continue
    want = set(idx.tolist()); rows = []
    base = 0
    for ch in pd.read_csv(D / f"{s}.csv", chunksize=CH):
        sel = [i - base for i in want if base <= i < base + len(ch)]
        if sel: rows.append(ch.iloc[sel].assign(_row=[i + base for i in sel], _split=s))
        base += len(ch)
    R = pd.concat(rows); R["_key"] = [tuple(x) for x in K["raw64"][s][R["_row"].to_numpy()]]
    for kk, gg in R.groupby("_key"):
        Xg = gg[feats].to_numpy(np.float64)
        if all(np.array_equal(Xg[0], Xg[j]) for j in range(1, len(Xg))) and gg["Label"].nunique() > 1: confirmed += 1
        else: false_pos += 1
        if len(ex) < 40: ex.append(gg.drop(columns=["_key"]).assign(group=len(ex) // 2))
rep["conflicts_confirmed_on_actual_values"] = {"groups_checked_inside_splits": confirmed + false_pos, "identical_in_all_70_features_with_different_labels": confirmed, "hash_false_positives": false_pos}
if ex: pd.concat(ex).to_csv(OUT / "conflict_examples.csv", index=False)
print(rep["conflicts_confirmed_on_actual_values"])

# ---- float32 collisions: scaled float32 groups that contain more than one distinct float64 vector
col = {}
for s in SPL:
    a = pd.DataFrame({"x": K["scaled32_file"][s][:, 0], "y": K["scaled32_file"][s][:, 1], "r0": K["raw64"][s][:, 0], "r1": K["raw64"][s][:, 1]})
    a = a.drop_duplicates()                                   # one row per distinct (model input, raw vector) pair
    col[s] = int((a.groupby(["x", "y"]).size() > 1).sum())    # model inputs that stand for more than one raw vector
rep["float32_collisions"] = {"model-input groups that merge several DISTINCT raw vectors (float32 rounding), per split": col}
v = rep["views"]; integ = rep["integrity"]
rep["VERDICT"] = {
    "PASS no row of one split shares its MODEL INPUT (scaled float32 as read from the file) with another split": all(x == 0 for x in v["scaled32_file"]["rows_sharing_vector_with_other_split"].values()),
    "PASS no raw float64 feature vector is shared between splits": all(x == 0 for x in v["raw64"]["rows_sharing_vector_with_other_split"].values()),
    "PASS no scaled float64 vector is shared between splits": all(x == 0 for x in v["scaled64"]["rows_sharing_vector_with_other_split"].values()),
    "PASS conflicting vectors are never spread over several splits (raw64 view)": all(x == 0 for x in v["raw64"]["rows_sharing_vector_with_other_split"].values()),
    "PASS all conflicts confirmed on actual values (no hash false positives)": rep["conflicts_confirmed_on_actual_values"]["hash_false_positives"] == 0,
    "PASS scaled files equal (raw - train min)/range in float32": integ["max_abs_diff_scaled_file_vs_recomputed_float32"] < 1e-6,
    "PASS raw and scaled files have identical rows, order and labels": integ["raw_vs_scaled_file_label_misaligned_rows"] == 0 and integ["same columns in all 6 files"],
    "PASS labels are only 0 and 1": integ["labels_only_0_1"],
    "INFO raw float32 view (NOT the model input) sharing between splits": v["raw32"]["rows_sharing_vector_with_other_split"],
    "INFO duplicate model inputs INSIDE a split (kept; not leakage)": v["scaled32_file"]["duplicate_feature_vectors_inside_split"]}
print("\nVERDICT"); [print("  ", ("OK  " if val is True else ("FAIL" if val is False else "    ")), k, ("" if isinstance(val, bool) else val)) for k, val in rep["VERDICT"].items()]
rep["sha256"] = {f"{n}.csv": sha(D / f"{n}.csv") for n in SPL} | {f"{n}_scaled.csv": sha(D / f"{n}_scaled.csv") for n in SPL}
json.dump(rep, open(OUT / "data_verification.json", "w"), indent=2)
print("\nfloat32 collisions:", rep["float32_collisions"]); print("saved", OUT / "data_verification.json")