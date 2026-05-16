"""
升级版 Level 4：BERT / DistilBERT 文本分类模板

注意：
- 这是高级模板，建议你先理解基础版再学。
- 最好有 GPU。
- 如果电脑配置一般，先用小样本测试。
"""

import re
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer


DATA_PATH = "data.csv"
TEXT_COLUMNS = ["Title", "Description"]
LABEL_COLUMN = "Class"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
TEST_SIZE = 0.2
RANDOM_STATE = 42
OUTPUT_DIR = "./bert_output"


def clean_text_light(text):
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro")
    }


def main():
    df = pd.read_csv(DATA_PATH)

    df["text"] = df[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1)
    df["text"] = df["text"].apply(clean_text_light)
    df = df.dropna(subset=[LABEL_COLUMN])

    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df[LABEL_COLUMN])

    train_df, test_df = train_test_split(
        df[["text", "label"]],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

    def tokenize_function(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH
        )

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_encoder.classes_)
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.evaluate()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("Saved BERT model to:", OUTPUT_DIR)
    print("Label classes:", label_encoder.classes_)


if __name__ == "__main__":
    main()
