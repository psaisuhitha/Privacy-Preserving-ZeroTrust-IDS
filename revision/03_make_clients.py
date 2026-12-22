from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "revision" / "data" / "processed" / "train_scaled.csv"
OUTPUT_DIR = ROOT / "revision" / "data" / "federated_clients_noniid"

NUM_CLIENTS = 5
CHUNK_SIZE = 100_000
SEED = 42

# Probability of assigning each class to each client.
# Different distributions create non-IID client datasets.
#
# Rows are assigned exactly once. Client sizes and class counts
# are allowed to differ; the actual counts are verified below.

NORMAL_PROBS = np.array(
    [0.30, 0.25, 0.20, 0.15, 0.10], dtype=float
)

ATTACK_PROBS = np.array(
    [0.05, 0.10, 0.17, 0.25, 0.43], dtype=float
)


def validate_probabilities(probs, name):
    if len(probs) != NUM_CLIENTS:
        raise ValueError(f"{name} must have {NUM_CLIENTS} values.")

    if np.any(probs < 0) or not np.isclose(probs.sum(), 1.0):
        raise ValueError(f"{name} must be nonnegative and sum to 1.")


def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Training dataset not found: {DATA_FILE}")

    validate_probabilities(NORMAL_PROBS, "NORMAL_PROBS")
    validate_probabilities(ATTACK_PROBS, "ATTACK_PROBS")

    # Do not silently overwrite earlier experiment results.
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}\n"
            "Choose a new output directory before running again."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    # Counts are indexed by client, then label:
    # label 0 = normal, label 1 = attack.
    client_label_counts = np.zeros(
        (NUM_CLIENTS, 2), dtype=np.int64
    )

    total_records = 0
    expected_columns = None

    print("Input:", DATA_FILE)
    print("Clients:", NUM_CLIENTS)
    print("Chunk size:", CHUNK_SIZE)
    print("Random seed:", SEED)
    print("\nStarting chunked partitioning...")

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE),
        start=1,
    ):
        if "Label" not in chunk.columns:
            raise ValueError("The training dataset has no Label column.")

        if expected_columns is None:
            expected_columns = list(chunk.columns)
        elif list(chunk.columns) != expected_columns:
            raise ValueError("Column schema changed between chunks.")

        labels = pd.to_numeric(
            chunk["Label"], errors="raise"
        ).to_numpy()

        if pd.isna(labels).any() or not np.isin(labels, [0, 1]).all():
            raise ValueError("Labels must contain only 0 and 1.")

        # Assign every row to exactly one client.
        assignments = np.empty(len(chunk), dtype=np.int8)

        normal_positions = np.flatnonzero(labels == 0)
        attack_positions = np.flatnonzero(labels == 1)

        assignments[normal_positions] = rng.choice(
            NUM_CLIENTS,
            size=len(normal_positions),
            p=NORMAL_PROBS,
        )

        assignments[attack_positions] = rng.choice(
            NUM_CLIENTS,
            size=len(attack_positions),
            p=ATTACK_PROBS,
        )

        # Each input row is written to exactly one client file.
        for client_id in range(NUM_CLIENTS):
            mask = assignments == client_id

            if not np.any(mask):
                continue

            client_chunk = chunk.loc[mask]
            output_file = OUTPUT_DIR / f"client_{client_id + 1}.csv"

            client_chunk.to_csv(
                output_file,
                mode="a",
                header=not output_file.exists(),
                index=False,
            )

            client_labels = labels[mask].astype(np.int64)
            client_label_counts[client_id] += np.bincount(
                client_labels, minlength=2
            )

        total_records += len(chunk)

        print(
            f"Chunk {chunk_number}: "
            f"{total_records:,} records processed"
        )

    # --------------------------------------------------------
    # VERIFY GENERATED CLIENT FILES
    # --------------------------------------------------------

    print("\nVerifying client files...")

    verified_counts = np.zeros(
        (NUM_CLIENTS, 2), dtype=np.int64
    )

    for client_id in range(NUM_CLIENTS):
        client_file = OUTPUT_DIR / f"client_{client_id + 1}.csv"

        if not client_file.is_file():
            raise RuntimeError(f"Missing client file: {client_file}")

        rows = 0

        for part in pd.read_csv(
            client_file,
            usecols=["Label"],
            chunksize=CHUNK_SIZE,
        ):
            labels = pd.to_numeric(
                part["Label"], errors="raise"
            ).to_numpy()

            if pd.isna(labels).any() or not np.isin(
                labels, [0, 1]
            ).all():
                raise RuntimeError(
                    f"Invalid label in {client_file.name}"
                )

            verified_counts[client_id] += np.bincount(
                labels.astype(np.int64), minlength=2
            )
            rows += len(part)

        print(
            f"Client {client_id + 1}: {rows:,} records | "
            f"normal={verified_counts[client_id, 0]:,} | "
            f"attacks={verified_counts[client_id, 1]:,}"
        )

    # Confirm that written counts match the allocation counts.
    if not np.array_equal(verified_counts, client_label_counts):
        raise RuntimeError(
            "Verification failed: written counts differ from "
            "the allocation counts."
        )

    if int(verified_counts.sum()) != total_records:
        raise RuntimeError(
            "Verification failed: total client rows do not match "
            "the number of input rows."
        )

    summary = {
        "input_file": str(DATA_FILE),
        "seed": SEED,
        "num_clients": NUM_CLIENTS,
        "chunk_size": CHUNK_SIZE,
        "total_input_records": int(total_records),
        "total_client_records": int(verified_counts.sum()),
        "client_label_counts": [
            {
                "client": client_id + 1,
                "normal": int(verified_counts[client_id, 0]),
                "attack": int(verified_counts[client_id, 1]),
                "total": int(verified_counts[client_id].sum()),
                "attack_ratio": float(
                    verified_counts[client_id, 1]
                    / verified_counts[client_id].sum()
                ),
            }
            for client_id in range(NUM_CLIENTS)
        ],
        "normal_assignment_probabilities": NORMAL_PROBS.tolist(),
        "attack_assignment_probabilities": ATTACK_PROBS.tolist(),
        "verification_passed": True,
    }

    summary_file = OUTPUT_DIR / "partition_summary.json"

    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nSUCCESS: All input records were assigned and verified.")
    print("Input records:", f"{total_records:,}")
    print("Client records:", f"{int(verified_counts.sum()):,}")
    print("Output folder:", OUTPUT_DIR)
    print("Summary file:", summary_file)


if __name__ == "__main__":
    main()