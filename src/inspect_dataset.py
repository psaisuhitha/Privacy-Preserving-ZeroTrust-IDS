import os
import pandas as pd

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

print("=" * 70)
print("CICIDS2017 DATASET INSPECTION")
print("=" * 70)

for file in files:
    path = os.path.join(DATASET_PATH, file)

    print(f"\nFile: {file}")

    if not os.path.exists(path):
        print("ERROR: File not found!")
        continue

    # Read only the header first
    header = pd.read_csv(path, nrows=0)

    print("Number of columns:", len(header.columns))

    # Read the file
    df = pd.read_csv(path)

    print("Number of rows:", len(df))

    print("Label distribution:")
    print(df.iloc[:, -1].value_counts())

    print("-" * 70)