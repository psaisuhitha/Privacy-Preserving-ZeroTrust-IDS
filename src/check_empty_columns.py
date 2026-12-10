import os
import pandas as pd
import numpy as np

DATASET_PATH = r"C:\CAPSTONE_PROJECT\data\CICIDS2017"

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv"
]

# Read column names
first_file = os.path.join(DATASET_PATH, files[0])

columns = pd.read_csv(first_file, nrows=0).columns.str.strip().tolist()

# Exclude target column
feature_columns = [
    column for column in columns
    if column != "Label"
]

# Track whether each feature contains at least one non-zero value
has_nonzero = {
    column: False
    for column in feature_columns
}

print("=" * 70)
print("CHECKING FOR ZERO / NaN-ONLY COLUMNS")
print("=" * 70)

for file in files:

    path = os.path.join(DATASET_PATH, file)

    print(f"\nProcessing: {file}")

    for chunk in pd.read_csv(path, chunksize=100_000):

        # Remove whitespace from column names
        chunk.columns = chunk.columns.str.strip()

        for column in feature_columns:

            # Already found a non-zero value
            if has_nonzero[column]:
                continue

            values = pd.to_numeric(
                chunk[column],
                errors="coerce"
            )

            # Paper: missing and infinite values → 0
            values = values.replace(
                [np.inf, -np.inf],
                0
            )

            values = values.fillna(0)

            if (values != 0).any():
                has_nonzero[column] = True

print("\n" + "=" * 70)
print("RESULT")
print("=" * 70)

empty_columns = [
    column
    for column, contains_nonzero in has_nonzero.items()
    if not contains_nonzero
]

print("\nColumns containing only zero / NaN:")

for column in empty_columns:
    print("-", column)

print("\nNumber of zero / NaN-only columns:", len(empty_columns))

print("=" * 70)