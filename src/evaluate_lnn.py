
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from lnn_model import SimpleLiquidLayer

MODEL_PATH = PROJECT_DIR / "models" / "lnn_phase2_best.keras"
TEST_PATH = PROJECT_DIR / "data" / "processed" / "test_scaled.csv"

CHUNK_SIZE = 50_000
BATCH_SIZE = 512


def main():
    print("Loading best Phase 2 model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer},
        compile=False,
    )

    print("Model loaded successfully.")
    print("Evaluating original-distribution test data...")
    print("Timing includes model prediction, not CSV reading.")

    all_true = []
    all_pred = []
    all_attack_probs = []

    total_prediction_seconds = 0.0
    total_records = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(TEST_PATH, chunksize=CHUNK_SIZE),
        start=1,
    ):
        if "Label" not in chunk.columns:
            raise ValueError("Expected a 'Label' column.")

        y_true = chunk["Label"].to_numpy(dtype=np.int32)
        X = chunk.drop(columns=["Label"]).to_numpy(dtype=np.float32)

        if X.shape[1] != 70:
            raise ValueError(f"Expected 70 features, got {X.shape[1]}.")

        # Warm-up call avoids counting first-call initialization in timing.
        if chunk_number == 1:
            model.predict(X[:min(32, len(X))], batch_size=BATCH_SIZE, verbose=0)

        start = time.perf_counter()
        probabilities = model.predict(
            X,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        total_prediction_seconds += time.perf_counter() - start

        y_pred = np.argmax(probabilities, axis=1)

        all_true.append(y_true)
        all_pred.append(y_pred)
        all_attack_probs.append(probabilities[:, 1])

        total_records += len(chunk)

        print(f"Processed chunk {chunk_number}: {len(chunk):,} records")

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    attack_probs = np.concatenate(all_attack_probs)

    print("\n========== LNN TEST RESULTS ==========")
    print(f"Test records: {total_records:,}")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.6f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.6f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.6f}")
    print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.6f}")
    print(f"AUC-ROC:   {roc_auc_score(y_true, attack_probs):.6f}")

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["BENIGN", "ATTACK"],
            zero_division=0,
        )
    )

    avg_ms_per_record = (
        total_prediction_seconds / total_records
    ) * 1000
    throughput = total_records / total_prediction_seconds

    print("\n========== INFERENCE PERFORMANCE ==========")
    print(f"Total prediction time: {total_prediction_seconds:.3f} seconds")
    print(f"Average inference time: {avg_ms_per_record:.6f} ms/record")
    print(f"Throughput: {throughput:.2f} records/second")
    print("Timing excludes CSV reading and includes batch prediction overhead.")


if __name__ == "__main__":
    main()
