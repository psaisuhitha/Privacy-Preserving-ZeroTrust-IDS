
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lnn_model import SimpleLiquidLayer

MODEL_PATH = ROOT / "models" / "lnn_final.keras"
TEST_PATH = ROOT / "data" / "processed" / "test_scaled.csv"
OUT_DIR = ROOT / "outputs" / "xai"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 300
BACKGROUND_SIZE = 50
SEED = 42


def main():
    print("Loading test data...")
    df = pd.read_csv(TEST_PATH)

    if "Label" not in df.columns:
        raise ValueError("Expected a 'Label' column in the test CSV.")

    feature_cols = [c for c in df.columns if c != "Label"]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0).astype(np.float32)

    rng = np.random.default_rng(SEED)
    n = min(len(X), SAMPLE_SIZE + BACKGROUND_SIZE)
    chosen = rng.choice(len(X), size=n, replace=False)
    sample = X.iloc[chosen].reset_index(drop=True)

    background = sample.iloc[:min(BACKGROUND_SIZE, len(sample))]
    explain_data = sample.iloc[min(BACKGROUND_SIZE, len(sample)):]

    if explain_data.empty:
        raise ValueError("Not enough rows for SHAP explanations.")

    print("Loading LNN model...")
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer},
        compile=False,
    )

    def predict_attack(data):
        probs = model.predict(
            np.asarray(data, dtype=np.float32),
            verbose=0,
        )
        # Output column 1 represents ATTACK (label 1).
        return probs[:, 1]

    print("Calculating SHAP values (this may take a while)...")
    explainer = shap.KernelExplainer(predict_attack, background)
    shap_values = explainer.shap_values(
        explain_data,
        nsamples=100,
    )

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[-1])
    else:
        values = np.asarray(shap_values)

    if values.ndim == 3:
        values = values[:, :, -1]

    values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP output shape: {values.shape}")

    importance = np.mean(np.abs(values), axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": importance,
    }).sort_values("mean_abs_shap", ascending=False)

    importance_df.to_csv(OUT_DIR / "lnn_shap_feature_importance.csv", index=False)

    top = importance_df.head(20).sort_values("mean_abs_shap")
    plt.figure(figsize=(10, 8))
    plt.barh(top["feature"], top["mean_abs_shap"])
    plt.xlabel("Mean absolute SHAP value")
    plt.title("LNN: Top 20 Features for Attack Prediction")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "lnn_shap_summary.png", dpi=200)
    plt.close()

    summary = {
        "model": str(MODEL_PATH.relative_to(ROOT)),
        "explained_class": "ATTACK (label 1)",
        "background_rows": int(len(background)),
        "explained_rows": int(len(explain_data)),
        "top_10_features": importance_df.head(10).to_dict(orient="records"),
        "note": "Kernel SHAP approximations on a sampled test set; feature importance does not establish causality.",
    }
    with open(OUT_DIR / "lnn_shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTop 10 features:")
    print(importance_df.head(10).to_string(index=False))
    print("\nSaved outputs to:", OUT_DIR)
    print(" - lnn_shap_feature_importance.csv")
    print(" - lnn_shap_summary.png")
    print(" - lnn_shap_summary.json")


if __name__ == "__main__":
    main()
