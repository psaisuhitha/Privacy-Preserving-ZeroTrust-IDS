
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from lnn_model import SimpleLiquidLayer
from zat_policy import ZATPolicy


MODEL_PATH = PROJECT_DIR / "models" / "lnn_phase2_best.keras"
TEST_PATH = PROJECT_DIR / "data" / "processed" / "test_scaled.csv"
CHUNK_SIZE = 50_000


def main():
    print("Loading trained LNN...")
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"SimpleLiquidLayer": SimpleLiquidLayer},
        compile=False,
    )

    policy = ZATPolicy(
        allow_threshold=0.85,
        deny_threshold=0.50,
    )

    # Counts indexed by actual class: 0=BENIGN, 1=ATTACK.
    decisions = {
        "Allow": np.zeros(2, dtype=np.int64),
        "Monitor": np.zeros(2, dtype=np.int64),
        "Deny": np.zeros(2, dtype=np.int64),
    }

    total = 0

    for chunk_no, chunk in enumerate(
        pd.read_csv(TEST_PATH, chunksize=CHUNK_SIZE), start=1
    ):
        y_true = chunk["Label"].to_numpy(dtype=np.int32)
        X = chunk.drop(columns=["Label"]).to_numpy(dtype=np.float32)

        probabilities = model.predict(X, batch_size=512, verbose=0)
        benign_prob = probabilities[:, 0]

        allow = benign_prob > policy.allow_threshold
        deny = benign_prob <= policy.deny_threshold
        monitor = ~(allow | deny)

        for name, mask in (
            ("Allow", allow),
            ("Monitor", monitor),
            ("Deny", deny),
        ):
            for actual_class in (0, 1):
                decisions[name][actual_class] += np.count_nonzero(
                    mask & (y_true == actual_class)
                )

        total += len(chunk)
        print(f"Processed chunk {chunk_no}: {total:,} records")

    print("\n========== ZAT POLICY RESULTS ==========")
    print(f"Total requests evaluated: {total:,}")
    print("Thresholds: Allow if P(benign) > 0.85")
    print("            Monitor if 0.50 < P(benign) <= 0.85")
    print("            Deny if P(benign) <= 0.50")

    print("\nDecision distribution:")
    for name in ("Allow", "Monitor", "Deny"):
        count = int(decisions[name].sum())
        print(f"{name:8s}: {count:>9,} ({count / total:.2%})")

    print("\nDecisions by actual class:")
    print(f"{'Decision':<10}{'BENIGN':>12}{'ATTACK':>12}")
    for name in ("Allow", "Monitor", "Deny"):
        print(
            f"{name:<10}"
            f"{decisions[name][0]:>12,}"
            f"{decisions[name][1]:>12,}"
        )

    print("\nNote: These are simulated policy decisions,")
    print("not actual firewall enforcement or access grants.")


if __name__ == "__main__":
    main()
