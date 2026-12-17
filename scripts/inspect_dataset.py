
import pandas as pd
import os

file_path = "data/raw/electronics_reviews_sample.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"Dataset not found: {file_path}")

df = pd.read_csv(file_path, nrows=1000)

print("\n========== DATASET INSPECTION ==========")

print("\nDATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST FIVE RECORDS:")
print(df.head().to_string())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDATA TYPES:")
print(df.dtypes)

print("\n========== INSPECTION COMPLETED ==========")
