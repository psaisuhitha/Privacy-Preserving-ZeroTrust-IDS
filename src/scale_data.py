import os
import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
PROCESSED_PATH = r"C:\CAPSTONE_PROJECT\data\processed"
SCALER_PATH = r"C:\CAPSTONE_PROJECT\models\minmax_scaler.pkl"
def main():
    print("=" * 70)
    print("MINMAX SCALING")
    print("=" * 70)
    print("\nLoading datasets...")
    train = pd.read_csv(
        os.path.join(PROCESSED_PATH, "train.csv")
    )
    validation = pd.read_csv(
        os.path.join(PROCESSED_PATH, "validation.csv")
    )
    test = pd.read_csv(
        os.path.join(PROCESSED_PATH, "test.csv")
    )
    print("Train:", train.shape)
    print("Validation:", validation.shape)
    print("Test:", test.shape)
    # Separate features and labels
    X_train = train.drop(columns=["Label"])
    y_train = train["Label"]
    X_validation = validation.drop(columns=["Label"])
    y_validation = validation["Label"]
    X_test = test.drop(columns=["Label"])
    y_test = test["Label"]
    # ---------------------------------------------------------
    # Fit scaler ONLY on training data
    # ---------------------------------------------------------
    print("\nFitting MinMaxScaler on training data...")
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    # Use the SAME scaler for validation and test
    X_validation_scaled = scaler.transform(X_validation)
    X_test_scaled = scaler.transform(X_test)
    print("Scaling completed.")
    # ---------------------------------------------------------
    # Convert to float32 to reduce memory usage
    # ---------------------------------------------------------
    X_train_scaled = X_train_scaled.astype("float32")
    X_validation_scaled = X_validation_scaled.astype("float32")
    X_test_scaled = X_test_scaled.astype("float32")
    # Labels → int8
    y_train = y_train.astype("int8")
    y_validation = y_validation.astype("int8")
    y_test = y_test.astype("int8")
    # ---------------------------------------------------------
    # Convert back to DataFrames
    # ---------------------------------------------------------
    train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns
    )
    train_scaled["Label"] = y_train.to_numpy()
    validation_scaled = pd.DataFrame(
        X_validation_scaled,
        columns=X_validation.columns
    )
    validation_scaled["Label"] = y_validation.to_numpy()
    test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=X_test.columns
    )
    test_scaled["Label"] = y_test.to_numpy()
    # ---------------------------------------------------------
    # Save scaled datasets
    # ---------------------------------------------------------
    train_scaled.to_csv(
        os.path.join(PROCESSED_PATH, "train_scaled.csv"),
        index=False
    )
    validation_scaled.to_csv(
        os.path.join(PROCESSED_PATH, "validation_scaled.csv"),
        index=False
    )
    test_scaled.to_csv(
        os.path.join(PROCESSED_PATH, "test_scaled.csv"),
        index=False
    )
    # Save scaler
    os.makedirs(
        os.path.dirname(SCALER_PATH),
        exist_ok=True
    )
    joblib.dump(
        scaler,
        SCALER_PATH
    )
    # ---------------------------------------------------------
    # Verification
    # ---------------------------------------------------------
    print("\nScaled data shapes:")
    print("Train:", train_scaled.shape)
    print("Validation:", validation_scaled.shape)
    print("Test:", test_scaled.shape)
    print("\nData types:")
    print(train_scaled.dtypes.tail())
    print("\nScaler saved to:")
    print(SCALER_PATH)
    print("\n" + "=" * 70)
    print("P3.3 COMPLETE")
    print("=" * 70)
if __name__ == "__main__":
    main()