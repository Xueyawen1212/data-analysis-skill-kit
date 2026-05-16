"""
大数据分块处理模板

当数据太大，不能一次性 pd.read_csv 全部读入时使用。
"""

import re
from pathlib import Path
import pandas as pd


DATA_PATH = "huge_data.csv"
TEXT_COLUMNS = ["Title", "Description"]
OUTPUT_PATH = "processed_text_output.csv"
CHUNK_SIZE = 10000


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def process_chunk(chunk):
    chunk = chunk.copy()
    chunk["combined_text"] = chunk[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1)
    chunk["clean_text"] = chunk["combined_text"].apply(clean_text)
    return chunk


def main():
    output_file = Path(OUTPUT_PATH)
    if output_file.exists():
        output_file.unlink()

    first_chunk = True

    for i, chunk in enumerate(pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE)):
        print(f"Processing chunk {i + 1}, shape = {chunk.shape}")

        processed = process_chunk(chunk)

        processed.to_csv(
            OUTPUT_PATH,
            mode="w" if first_chunk else "a",
            index=False,
            header=first_chunk
        )

        first_chunk = False

    print("Finished. Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
