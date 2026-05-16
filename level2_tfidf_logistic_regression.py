"""
基础增强版 Level 2：TF-IDF + Logistic Regression

比 Naive Bayes 更常用、更强一些的传统 baseline。
"""

import re
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


DATA_PATH = "data.csv"
TEXT_COLUMNS = ["Title", "Description"]
LABEL_COLUMN = "Class"

TEST_SIZE = 0.2
RANDOM_STATE = 42

MAX_FEATURES = 20000
NGRAM_RANGE = (1, 2)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    df = pd.read_csv(DATA_PATH)

    df["text"] = df[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df.dropna(subset=[LABEL_COLUMN])

    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df[LABEL_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        stop_words="english",
        min_df=2
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(model, MODEL_DIR / "logistic_regression_model.joblib")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")


if __name__ == "__main__":
    main()
