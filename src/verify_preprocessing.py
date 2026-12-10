import os
import numpy as np
import pandas as pd

DATA_PATH = r"C:\CAPSTONE_PROJECT\data\processed"

FILES = [
    "train_scaled.csv",
    "validation_scaled.csv",
    "test_scaled.csv"
]


def verify_file(file_name):

    path = os.path.join(DATA_PATH, file_name)

    print("\n" + "=" * 70)
    print(f"VERIFYING: {file_name}")
    print("=" * 70)

    df = pd.read_csv(path)

    X = df.drop(columns=["Label"])
    y = df["Label"]

    print("Shape:", df.shape)
    print("Number of features:", X.shape[1])

    # 1. Check missing values
    nan_count = X.isna().sum().sum()
    print("NaN values:", nan_count)

    # 2. Check infinite values
    inf_count = np.isinf(X.to_numpy()).sum()
    print("Infinite values:", inf_count)

    # 3. Check feature range
    print("Minimum feature value:", X.min().min())
    print("Maximum feature value:", X.max().max())

    # 4. Check labels
    print("Unique labels:", sorted(y.unique().tolist()))

    # 5. Check dtypes
    print("\nFeature dtype counts:")
    print(X.dtypes.value_counts())

    print("\nLabel dtype:", y.dtype)


def main():

    print("=" * 70)
    print("FINAL PREPROCESSING VERIFICATION")
    print("=" * 70)

    for file_name in FILES:
        verify_file(file_name)

    print("\n" + "=" * 70)
    print("VERIFICATION FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()