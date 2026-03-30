import pandas as pd


def load_variants_data(filepath: str) -> pd.DataFrame:
    """
    Load variants CSV file.
    """
    return pd.read_csv(filepath)


def load_text_data(filepath: str) -> pd.DataFrame:
    """
    Load text file where columns are separated by ||.
    Expected output columns: ID, TEXT
    """
    return pd.read_csv(
        filepath,
        sep=r"\|\|",
        engine="python",
        names=["ID", "TEXT"],
        skiprows=1
    )


def merge_variant_and_text_data(variants_df: pd.DataFrame, text_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge variants and text data on ID.
    """
    merged_df = pd.merge(variants_df, text_df, on="ID", how="left")
    return merged_df


def load_and_merge_data(variants_path: str, text_path: str) -> pd.DataFrame:
    """
    Load variants and text files, then merge them.
    """
    variants_df = load_variants_data(variants_path)
    text_df = load_text_data(text_path)
    merged_df = merge_variant_and_text_data(variants_df, text_df)
    return merged_df