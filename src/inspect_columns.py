import pandas as pd

file_path = r"C:\CAPSTONE_PROJECT\data\CICIDS2017\Monday-WorkingHours.pcap_ISCX.csv"

df = pd.read_csv(file_path, nrows=5)

print("=" * 70)
print("COLUMNS IN CICIDS2017")
print("=" * 70)

for i, column in enumerate(df.columns, start=1):
    print(f"{i:2}. {column}")

print("=" * 70)
print("Total columns:", len(df.columns))