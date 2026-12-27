from pathlib import Path

import pandas as pd

from preprocess import clean_text

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUT_FILE = DATA_DIR / "Language_Detection.csv"
OUTPUT_FILE = DATA_DIR / "Language_Detection_Cleaned.csv"

# The dataset spells two language names wrongly
LABEL_FIXES = {"Portugeese": "Portuguese", "Sweedish": "Swedish"}

if __name__ == "__main__":
    data = pd.read_csv(INPUT_FILE).dropna(subset=["Text", "Language"])
    data["Language"] = data["Language"].str.strip().replace(LABEL_FIXES)
    data["Text"] = data["Text"].apply(clean_text)
    data = data[data["Text"] != ""].drop_duplicates(subset=["Text"])
    data.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(data)} rows to {OUTPUT_FILE}")
