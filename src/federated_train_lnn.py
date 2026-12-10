from pathlib import Path
from datetime import datetime
import argparse
import json
import gc

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# This script is run as: python src\federated_train_lnn.py
from lnn_model import build_lnn_model


ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "data" / "federated_clients_noniid"
VAL_FILE = ROOT / "data" / "processed" / "validation_scaled.csv"
TEST_FILE = ROOT / "data" / "processed" / "test_scaled.csv"
OUTPUT_ROOT = ROOT / "outputs" / "federated_lnn_weighted"

NUM_CLIENTS = 5
INPUT_FEATURES = 70
LABEL_COLUMN = "Label"
CHUNK_ROWS = 20_000
BATCH_SIZE = 512
LEARNING_RATE = 0.001
SEED = 42
MAX_VALIDATION_FPR = 0.05


def build_compiled_lnn():
    model = build_lnn_model(input_features=INPUT_FEATURES)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def read_header(path):
    return list(pd.read_csv(path, nrows=0).columns)


def validate_schema():
    first = CLIENT_DIR / "client_1.csv"
    if not first.exists():
        raise FileNotFoundError(f"Missing client CSV: {first}")
    columns = read_header(first)
    if LABEL_COLUMN not in columns:
        raise ValueError(f"{LABEL_COLUMN} missing from {first}")
    features = [c for c in columns if c != LABEL_COLUMN]
    if len(features) != INPUT_FEATURES:
        raise ValueError(f"Expected {INPUT_FEATURES} features; found {len(features)}")

    for client_id in range(1, NUM_CLIENTS + 1):
        path = CLIENT_DIR / f"client_{client_id}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing client CSV: {path}")
        if read_header(path) != columns:
            raise ValueError(f"Schema/column-order mismatch: {path}")

    for path in (VAL_FILE, TEST_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Missing evaluation file: {path}")
        if read_header(path) != columns:
            raise ValueError(f"Schema/column-order mismatch: {path}")

    return features


def parse_chunk(df, feature_columns, path):
    labels = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
    if labels.isna().any():
        raise ValueError(f"Missing/non-numeric labels in {path}")
    y = labels.to_numpy(dtype=np.int32)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"Labels outside 0/1 found in {path}")

    numeric = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    X = numeric.to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError(
            f"NaN/Inf features found in {path}; fix preprocessing before training."
        )
    return X, y


def count_training_labels(feature_columns):
    counts = np.zeros(2, dtype=np.int64)
    client_rows = {}
    print("Scanning client labels to calculate global class weights...")
    for client_id in range(1, NUM_CLIENTS + 1):
        path = CLIENT_DIR / f"client_{client_id}.csv"
        rows = 0
        for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS):
            labels = pd.to_numeric(chunk[LABEL_COLUMN], errors="coerce")
            if labels.isna().any():
                raise ValueError(f"Invalid labels in {path}")
            y = labels.to_numpy(dtype=np.int32)
            if not np.isin(y, [0, 1]).all():
                raise ValueError(f"Labels outside 0/1 in {path}")
            counts += np.bincount(y, minlength=2)
            rows += len(y)
        client_rows[str(client_id)] = rows
        print(f"Client {client_id}: {rows:,} rows found")

    total = int(counts.sum())
    if total == 0 or np.any(counts == 0):
        raise ValueError(f"Cannot calculate class weights from counts {counts.tolist()}")

    # Balanced weights: N / (number_of_classes * class_count).
    class_weights = {
        0: float(total / (2 * counts[0])),
        1: float(total / (2 * counts[1])),
    }
    print(f"Verified total client rows: {total:,}")
    print(f"Training class counts: normal={counts[0]:,}, attack={counts[1]:,}")
    print(f"Global class weights: {class_weights}")
    return class_weights, counts.tolist(), client_rows


def train_one_client(client_id, initial_weights, feature_columns, class_weights):
    path = CLIENT_DIR / f"client_{client_id}.csv"
    model = build_compiled_lnn()
    model.set_weights(initial_weights)

    rows_consumed = 0
    label_counts = {0: 0, 1: 0}
    loss_weighted_sum = 0.0

    for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS):
        X, y = parse_chunk(chunk, feature_columns, path)
        if len(y) == 0:
            continue

        # A single pass over every chunk = one local epoch over the client CSV.
        hist = model.fit(
            X,
            y,
            epochs=1,
            batch_size=BATCH_SIZE,
            shuffle=True,
            class_weight=class_weights,
            verbose=0,
        )

        rows_consumed += len(y)
        for label, count in zip(*np.unique(y, return_counts=True)):
            label_counts[int(label)] += int(count)
        if hist.history.get("loss"):
            loss_weighted_sum += float(hist.history["loss"][-1]) * len(y)

        del X, y, chunk

    if rows_consumed == 0:
        raise ValueError(f"No rows consumed from {path}")

    result = {
        "client_id": client_id,
        "rows_consumed": int(rows_consumed),
        "normal_rows_consumed": int(label_counts[0]),
        "attack_rows_consumed": int(label_counts[1]),
        "approx_chunk_loss_mean": float(loss_weighted_sum / rows_consumed),
    }
    print(
        f"Client {client_id}: consumed {rows_consumed:,}; "
        f"normal={label_counts[0]:,}; attack={label_counts[1]:,}"
    )
    local_weights = model.get_weights()
    del model
    gc.collect()
    return local_weights, result


def weighted_fedavg(client_weights, row_counts):
    counts = np.asarray(row_counts, dtype=np.float64)
    if np.any(counts <= 0):
        raise ValueError("All clients must contribute positive row counts.")
    proportions = counts / counts.sum()
    aggregated = []
    for tensor_idx in range(len(client_weights[0])):
        tensors = [np.asarray(w[tensor_idx]) for w in client_weights]
        averaged = np.average(np.stack(tensors, axis=0), axis=0, weights=proportions)
        aggregated.append(averaged.astype(tensors[0].dtype, copy=False))
    return aggregated


def get_probabilities(model, path, feature_columns):
    y_parts, p_parts = [], []
    rows = 0
    for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS):
        X, y = parse_chunk(chunk, feature_columns, path)
        probs = model.predict(X, batch_size=BATCH_SIZE, verbose=0)[:, 1]
        y_parts.append(y)
        p_parts.append(probs.astype(np.float32))
        rows += len(y)
        del X, y, probs, chunk
    if rows == 0:
        raise ValueError(f"No evaluation rows read from {path}")
    return np.concatenate(y_parts), np.concatenate(p_parts), rows


def metrics_at_threshold(y_true, probs, threshold):
    pred = (probs >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "rows_evaluated": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "attack_precision": float(precision_score(y_true, pred, zero_division=0)),
        "attack_recall": float(recall_score(y_true, pred, zero_division=0)),
        "attack_f1": float(f1_score(y_true, pred, zero_division=0)),
        "attack_roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None,
        "attack_pr_auc_average_precision": float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def choose_threshold(y_val, p_val):
    # Pick highest F1 among thresholds meeting the validation FPR target.
    # This is threshold selection on validation data, not final test evaluation.
    candidates = np.unique(np.concatenate([
        np.linspace(0.01, 0.99, 99),
        np.quantile(p_val, np.linspace(0.01, 0.99, 99)),
    ]))
    eligible = []
    for threshold in candidates:
        metrics = metrics_at_threshold(y_val, p_val, float(threshold))
        if metrics["false_positive_rate"] <= MAX_VALIDATION_FPR:
            eligible.append(metrics)

    if not eligible:
        # Fallback: lowest observed FPR among candidates; disclose this in output.
        eligible = [
            metrics_at_threshold(y_val, p_val, float(t))
            for t in candidates
        ]
        eligible.sort(key=lambda m: (m["false_positive_rate"], -m["attack_f1"]))
        return eligible[0], "fallback_no_threshold_met_fpr_target"

    eligible.sort(
        key=lambda m: (
            m["attack_f1"],
            m["attack_recall"],
            -m["false_positive_rate"],
        ),
        reverse=True,
    )
    return eligible[0], "max_f1_subject_to_validation_fpr_target"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Optional test only; uses up to 20,000 rows per client.",
    )
    args = parser.parse_args()
    if args.rounds < 1:
        raise ValueError("--rounds must be >= 1")

    tf.keras.utils.set_random_seed(SEED)
    np.random.seed(SEED)
    features = validate_schema()

    output_dir = OUTPUT_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)

    class_weights, train_class_counts, expected_client_rows = count_training_labels(features)
    if args.smoke:
        raise SystemExit(
            "This corrected script is intended for full-data training. "
            "The earlier smoke test already checked the basic pipeline. "
            "Remove --smoke to train on every row."
        )

    global_model = build_compiled_lnn()
    print(f"\nModel: {global_model.name}; parameters={global_model.count_params()}")
    print(f"Input features: {len(features)}")
    print(f"Rounds: {args.rounds}")
    print("Privacy: NON-PRIVATE baseline; differential privacy is not implemented in this script.")
    global_weights = global_model.get_weights()
    round_results = []

    for round_number in range(1, args.rounds + 1):
        print(f"\n========== FEDERATED ROUND {round_number} ==========")
        client_weights, client_results = [], []
        for client_id in range(1, NUM_CLIENTS + 1):
            local_weights, result = train_one_client(
                client_id, global_weights, features, class_weights
            )
            client_weights.append(local_weights)
            client_results.append(result)

        consumed_counts = [r["rows_consumed"] for r in client_results]
        total_consumed = int(sum(consumed_counts))
        expected_total = int(sum(expected_client_rows.values()))
        if total_consumed != expected_total:
            raise RuntimeError(
                f"Row count mismatch: consumed {total_consumed:,}, expected {expected_total:,}"
            )

        global_weights = weighted_fedavg(client_weights, consumed_counts)
        global_model.set_weights(global_weights)

        print(f"Verified training rows consumed this round: {total_consumed:,}")

        y_val, p_val, val_rows = get_probabilities(global_model, VAL_FILE, features)
        val_at_050 = metrics_at_threshold(y_val, p_val, 0.5)
        selected_threshold_metrics, selection_rule = choose_threshold(y_val, p_val)
        selected_threshold = selected_threshold_metrics["threshold"]

        # Test set is evaluated once with threshold selected from validation data.
        y_test, p_test, test_rows = get_probabilities(global_model, TEST_FILE, features)
        test_metrics = metrics_at_threshold(y_test, p_test, selected_threshold)

        result = {
            "round": round_number,
            "model": "CICIDS_LNN",
            "aggregation": "sample-weighted FedAvg",
            "privacy_status": "non-private baseline; no DP guarantee",
            "smoke_test": False,
            "train_class_counts": {"normal": train_class_counts[0], "attack": train_class_counts[1]},
            "class_weights": {str(k): v for k, v in class_weights.items()},
            "expected_client_rows": expected_client_rows,
            "client_results": client_results,
            "total_training_rows_consumed_this_round": total_consumed,
            "validation_metrics_at_0.5": val_at_050,
            "validation_threshold_selection_rule": selection_rule,
            "selected_validation_threshold_metrics": selected_threshold_metrics,
            "test_metrics_at_validation_selected_threshold": test_metrics,
            "validation_rows_evaluated": int(val_rows),
            "test_rows_evaluated": int(test_rows),
            "threshold_selection_note": (
                "Threshold selected on validation data under the configured FPR target; "
                "test metrics use that threshold. Do not tune on the test set."
            ),
        }

        round_dir = output_dir / f"round_{round_number}"
        round_dir.mkdir(parents=True, exist_ok=True)
        global_model.save(round_dir / "global_lnn.keras")
        with open(round_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        round_results.append(result)

        print("\nValidation metrics at threshold 0.5:")
        print(json.dumps(val_at_050, indent=2))
        print("\nThreshold selected on validation data:")
        print(json.dumps(selected_threshold_metrics, indent=2))
        print("\nUntouched test metrics at selected threshold:")
        print(json.dumps(test_metrics, indent=2))

        del client_weights, client_results, y_val, p_val, y_test, p_test
        gc.collect()

    with open(output_dir / "all_rounds.json", "w", encoding="utf-8") as f:
        json.dump(round_results, f, indent=2)

    print("\nTRAINING COMPLETED")
    print(f"Saved outputs: {output_dir}")
    print("Reminder: this is a non-private baseline, not the DP-protected final model.")


if __name__ == "__main__":
    main()
