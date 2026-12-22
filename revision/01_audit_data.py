r"""
01_audit_data.py  -  put in  C:\CAPSTONE_PROJECT\revision\        READ-ONLY for your data.

Audits data\processed\train.csv / validation.csv / test.csv (UNSCALED, binary Label) for
  (a) exact feature vectors that carry CONFLICTING labels (benign and attack), inside and across splits,
  (b) feature vectors shared between splits, at raw float64, raw float32 and scaled float32/float64 level.
Nothing is deleted or changed. Results go to  revision\results\ .

Run (from C:\CAPSTONE_PROJECT, environment active):   python revision\01_audit_data.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "revision" / "results"
RES.mkdir(parents=True, exist_ok=True)
SPLITS = ("train", "validation", "test")


def hrows(X):
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(np.uint64)


def load(name):
    df = pd.read_csv(DATA / f"{name}.csv")
    return df.drop(columns=["Label"]).to_numpy(np.float64), df["Label"].to_numpy(np.int64)


print("reading splits ...")
raw = {s: load(s) for s in SPLITS}
report = {"rows": {s: int(len(raw[s][1])) for s in SPLITS}}

# MinMax scaler fitted on TRAIN only (same as the original pipeline)
lo, hi = raw["train"][0].min(0), raw["train"][0].max(0)
rng = np.where(hi - lo == 0, 1.0, hi - lo)
views = {
    "raw float64": {s: raw[s][0] for s in SPLITS},
    "raw float32": {s: raw[s][0].astype(np.float32) for s in SPLITS},
    "scaled float64": {s: (raw[s][0] - lo) / rng for s in SPLITS},
    "scaled float32 (model input)": {s: ((raw[s][0] - lo) / rng).astype(np.float32) for s in SPLITS},
}

for vname, V in views.items():
    H = {s: hrows(V[s]) for s in SPLITS}
    Y = {s: raw[s][1] for s in SPLITS}
    out = {"within_split_duplicate_rows": {}, "within_split_conflicting_groups": {}, "within_split_conflicting_rows": {},
           "cross_split_rows_with_match": {}, "cross_split_conflicting_rows": {}}
    for s in SPLITS:
        g = pd.DataFrame({"h": H[s], "y": Y[s]}).groupby("h").y.agg(["nunique", "size"])
        out["within_split_duplicate_rows"][s] = int(len(H[s]) - len(g))
        conf = g[g["nunique"] > 1]
        out["within_split_conflicting_groups"][s] = int(len(conf))
        out["within_split_conflicting_rows"][s] = int(conf["size"].sum())
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        m = np.isin(H[b], H[a])
        out["cross_split_rows_with_match"][f"{b} rows matching {a}"] = int(m.sum())
        # matching vector but different label
        la = pd.DataFrame({"h": H[a], "y": Y[a]}).groupby("h").y.agg(lambda v: set(v))
        sub = pd.DataFrame({"h": H[b][m], "y": Y[b][m]})
        out["cross_split_conflicting_rows"][f"{b} vs {a}"] = int(sum(1 for h, y in zip(sub.h, sub.y) if y not in la[h]))
    report[vname] = out
    print(f"\n=== {vname}")
    print("  duplicate rows inside split      :", out["within_split_duplicate_rows"])
    print("  conflicting-label groups inside  :", out["within_split_conflicting_groups"], "(rows:", out["within_split_conflicting_rows"], ")")
    print("  rows matching another split      :", out["cross_split_rows_with_match"])
    print("  ... of which with a different label:", out["cross_split_conflicting_rows"])

# list the conflicting groups of the raw float64 level (for the report; nothing is removed)
allX = np.vstack([raw[s][0] for s in SPLITS]); ally = np.concatenate([raw[s][1] for s in SPLITS])
alls = np.concatenate([[s] * len(raw[s][1]) for s in SPLITS])
d = pd.DataFrame({"h": hrows(allX), "y": ally, "split": alls})
g = d.groupby("h").agg(n_rows=("y", "size"), n_benign=("y", lambda v: int((v == 0).sum())), n_attack=("y", lambda v: int((v == 1).sum())),
                       splits=("split", lambda v: "+".join(sorted(set(v)))))
conf = g[(g.n_benign > 0) & (g.n_attack > 0)].reset_index(drop=True)
conf.to_csv(RES / "conflicting_label_groups.csv", index=False)
report["conflicting_groups_all_splits_raw"] = {"groups": int(len(conf)), "rows": int(conf.n_rows.sum()),
                                               "groups_spanning_several_splits": int(conf.splits.str.contains(r"\+").sum())}
print("\nconflicting-label feature vectors over all splits (raw):", report["conflicting_groups_all_splits_raw"])
json.dump(report, open(RES / "data_audit.json", "w"), indent=2)
print("\nsaved", RES / "data_audit.json", "and conflicting_label_groups.csv")