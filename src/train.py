from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "Language_Detection_Cleaned.csv"
MODEL_FILE = ROOT / "models" / "language_detection_model.joblib"


def train_and_save_model(data_path, model_path):
    data = pd.read_csv(data_path).dropna()
    X_train, X_test, y_train, y_test = train_test_split(
        data["Text"], data["Language"],
        test_size=0.2, random_state=42, stratify=data["Language"],
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                                  max_features=50000, sublinear_tf=True)),
        ("nb", MultinomialNB(alpha=0.1)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(classification_report(y_test, predictions))
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    return accuracy_score(y_test, predictions)


if __name__ == "__main__":
    accuracy = train_and_save_model(DATA_FILE, MODEL_FILE)
    print(f"Model saved to: {MODEL_FILE}")
    print(f"Test accuracy: {accuracy:.4f}")
