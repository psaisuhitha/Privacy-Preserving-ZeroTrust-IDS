import pandas as pd

TRAIN_PATH = "data/processed/train_scaled.csv"

print("Loading training dataset...")

df = pd.read_csv(TRAIN_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nClass distribution:")
print(df["Label"].value_counts().sort_index())

print("\nClass percentages:")
print((df["Label"].value_counts(normalize=True).sort_index() * 100).round(2))