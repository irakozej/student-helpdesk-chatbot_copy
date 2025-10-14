# src/preprocessing.py
from transformers import T5Tokenizer
import pandas as pd

def preprocess_dataset(csv_path, tokenizer_name="t5-small", max_input_len=64, max_output_len=64):
    """
    Load and tokenize the dataset for T5 generative QA
    """
    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)

    tokenizer = T5Tokenizer.from_pretrained(tokenizer_name)

    inputs = tokenizer(
        list(df["user_input"]),
        max_length=max_input_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    targets = tokenizer(
        list(df["bot_response"]),
        max_length=max_output_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    return inputs, targets, tokenizer
