import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
DATASET_PATH = r"C:\CAPSTONE_PROJECT\data\CICIDS2017"
OUTPUT_PATH = r"C:\CAPSTONE_PROJECT\data\processed"
FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv"
]
EMPTY_COLUMNS = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate"
]
def load_and_clean_file(file_name):
    path = os.path.join(DATASET_PATH, file_name)
    print(f"\nLoading: {file_name}")
    df = pd.read_csv(path, low_memory=False)
    # Remove whitespace from column names
    df.columns = df.columns.str.strip()
    # Replace infinity with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Replace missing values with zero
    df.fillna(0, inplace=True)

    # Remove the eight zero/NaN-only columns
    df.drop(columns=EMPTY_COLUMNS, inplace=True)

    return df


def main():

    print("=" * 70)
    print("CICIDS2017 PREPROCESSING")
    print("=" * 70)

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    dataframes = []

    # ---------------------------------------------------------
    # STEP 1: Load and clean all files
    # ---------------------------------------------------------

    for file_name in FILES:

        df = load_and_clean_file(file_name)

        dataframes.append(df)

        print("Rows:", len(df))
        print("Columns:", len(df.columns))

    # ---------------------------------------------------------
    # STEP 2: Combine files
    # ---------------------------------------------------------

    print("\nCombining all files...")

    combined = pd.concat(
        dataframes,
        ignore_index=True
    )

    # Release individual DataFrames
    del dataframes

    print("\nCombined shape before duplicate removal:")
    print(combined.shape)

    # ---------------------------------------------------------
    # STEP 3: Remove duplicate rows
    # ---------------------------------------------------------

    duplicate_count = combined.duplicated().sum()

    print("\nDuplicate rows found:", duplicate_count)

    combined.drop_duplicates(
        inplace=True,
        ignore_index=True
    )

    print("\nShape after duplicate removal:")
    print(combined.shape)

    # ---------------------------------------------------------
    # STEP 4: Convert labels to binary
    # ---------------------------------------------------------

    combined["Label"] = combined["Label"].apply(
        lambda x: 0 if str(x).strip() == "BENIGN" else 1
    )

    print("\nClass distribution:")

    print(
        combined["Label"].value_counts()
    )

    # ---------------------------------------------------------
    # STEP 5: Stratified 70/15/15 split
    # ---------------------------------------------------------

    print("\nCreating stratified train/validation/test split...")

    # First split:
    # 70% train
    # 30% temporary
    train_df, temp_df = train_test_split(
        combined,
        test_size=0.30,
        stratify=combined["Label"],
        random_state=42
    )

    # Second split:
    # Half of the remaining 30% = 15% validation
    # Half of the remaining 30% = 15% test

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["Label"],
        random_state=42
    )

    # ---------------------------------------------------------
    # STEP 6: Print split information
    # ---------------------------------------------------------

    print("\nTrain shape:")
    print(train_df.shape)

    print("\nValidation shape:")
    print(validation_df.shape)

    print("\nTest shape:")
    print(test_df.shape)

    print("\nTrain class distribution:")
    print(train_df["Label"].value_counts(normalize=True))

    print("\nValidation class distribution:")
    print(validation_df["Label"].value_counts(normalize=True))

    print("\nTest class distribution:")
    print(test_df["Label"].value_counts(normalize=True))

    # ---------------------------------------------------------
    # STEP 7: Save splits
    # ---------------------------------------------------------

    print("\nSaving datasets...")

    train_df.to_csv(
        os.path.join(OUTPUT_PATH, "train.csv"),
        index=False
    )

    validation_df.to_csv(
        os.path.join(OUTPUT_PATH, "validation.csv"),
        index=False
    )

    test_df.to_csv(
        os.path.join(OUTPUT_PATH, "test.csv"),
        index=False
    )

    print("\nDatasets saved successfully.")

    print("=" * 70)
    print("P3.2 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()