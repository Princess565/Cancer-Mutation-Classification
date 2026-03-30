import re
import pandas as pd


def clean_text(text: str) -> str:
    """
    Clean raw text by:
    - converting to lowercase
    - removing special characters
    - removing extra spaces
    """
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_dataframe(df: pd.DataFrame, text_column: str = "TEXT") -> pd.DataFrame:
    """
    Create a cleaned text column and handle missing values.
    """
    df = df.copy()

    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in dataframe.")

    df[text_column] = df[text_column].fillna("")
    df["Gene"] = df["Gene"].fillna("Unknown")
    df["Variation"] = df["Variation"].fillna("Unknown")

    df["clean_text"] = df[text_column].apply(clean_text)

    return df