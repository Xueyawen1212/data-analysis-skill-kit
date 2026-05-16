"""
基础版 Level 1：TF-IDF + Naive Bayes

使用方法：
1. 修改 CONFIG 区域
2. 准备 CSV 数据
3. 运行：python level1_tfidf_naive_bayes.py
"""

import re
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =====================
# CONFIG：每次换项目主要改这里
# =====================

DATA_PATH = "data.csv"
TEXT_COLUMNS = ["Title", "Description"]
LABEL_COLUMN = "Class"

TEST_SIZE = 0.2
RANDOM_STATE = 42

MAX_FEATURES = 10000
NGRAM_RANGE = (1, 2)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def load_data(path):
    df = pd.read_csv(path)
    print("Data shape:", df.shape)
    print("Columns:", df.columns.tolist())
    return df


def check_data(df):
    print("\nMissing values:")
    print(df.isna().sum())

    print("\nLabel distribution:")
    print(df[LABEL_COLUMN].value_counts())


def combine_text(df):
    return df[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def prepare_data(df):
    df = df.copy()
    df["text"] = combine_text(df)
    df["clean_text"] = df["text"].apply(clean_text)

    df = df.dropna(subset=[LABEL_COLUMN])
    df = df[df["clean_text"].str.len() > 0]

    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df[LABEL_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    return X_train, X_test, y_train, y_test, label_encoder


def build_features(X_train, X_test):
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        stop_words="english"
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, vectorizer


def train_model(X_train_tfidf, y_train):
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    return model


def evaluate(model, X_test_tfidf, y_test, label_encoder):
    y_pred = model.predict(X_test_tfidf)

    print("\nAccuracy:")
    print(accuracy_score(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))


def save_artifacts(model, vectorizer, label_encoder):
    joblib.dump(model, MODEL_DIR / "naive_bayes_model.joblib")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")
    print("\nSaved model files to models/")


def predict_text(text, model, vectorizer, label_encoder):
    clean = clean_text(text)
    features = vectorizer.transform([clean])
    prediction_number = model.predict(features)[0]
    prediction_label = label_encoder.inverse_transform([prediction_number])[0]
    return prediction_label


def main():
    df = load_data(DATA_PATH)
    check_data(df)

    X_train, X_test, y_train, y_test, label_encoder = prepare_data(df)
    X_train_tfidf, X_test_tfidf, vectorizer = build_features(X_train, X_test)

    model = train_model(X_train_tfidf, y_train)
    evaluate(model, X_test_tfidf, y_test, label_encoder)
    save_artifacts(model, vectorizer, label_encoder)

    example = "The stock market rose after the company announced strong profits."
    print("\nExample prediction:")
    print(example, "=>", predict_text(example, model, vectorizer, label_encoder))


if __name__ == "__main__":
    main()
