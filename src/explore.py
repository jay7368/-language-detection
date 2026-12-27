from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "Language_Detection.csv"


def load_data(file_path):
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: {file_path} not found.")
        return None


def get_data_head(df, n=10):
    return df.head(n)


def check_missing_values(df):
    return df.isnull().sum()


def check_for_empty_strings(df):
    return int(df["Text"].dropna().astype(str).str.strip().eq("").sum())


def get_language_distribution(df):
    return df["Language"].value_counts()


if __name__ == "__main__":
    data = load_data(DATA_FILE)
    if data is not None:
        print("--- First 10 Rows ---")
        print(get_data_head(data))
        print("\n--- Missing Values ---")
        print(check_missing_values(data))
        print(f"\nEmpty text rows: {check_for_empty_strings(data)}")
        dist = get_language_distribution(data)
        print("\n--- Language Distribution ---")
        print(dist)
        print(f"\nTotal unique languages: {len(dist)}")
