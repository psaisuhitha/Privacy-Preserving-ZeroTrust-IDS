
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from lnn_model import SimpleLiquidLayer

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    ROOT / "outputs" / "federated_lnn"
    / "run_20261027_232128" / "round_1" / "global_lnn.keras"
)
VAL_PATH = ROOT / "data" / "processed" / "validation_scaled.csv"

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer},
)

df = pd.read_csv(VAL_PATH)
y = pd.to_numeric(df.pop("Label"), errors="raise").to_numpy(dtype=int)
X = df.to_numpy(dtype=np.float32)

probs = model.predict(X, batch_size=512, verbose=1)[:, 1]

print("\nProbability summary:")
print(pd.Series(probs).describe(percentiles=[0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]))

print("\nMean probability by true class:")
print("Normal:", float(probs[y == 0].mean()))
print("Attack:", float(probs[y == 1].mean()))

print("\nThreshold analysis (validation set only):")
for threshold in [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    print({
        "threshold": threshold,
        "predicted_attacks": int(pred.sum()),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "FPR": float(fp / (fp + tn)) if fp + tn else 0.0,
    })

print("\nROC-AUC:", roc_auc_score(y, probs))
print("PR-AUC (average precision):", average_precision_score(y, probs))
