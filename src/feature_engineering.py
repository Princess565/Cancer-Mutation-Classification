import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer


def build_gene_features(X_train_df, X_val_df, X_test_df):
    train_gene = pd.get_dummies(X_train_df["Gene"], drop_first=False)
    val_gene = pd.get_dummies(X_val_df["Gene"], drop_first=False)
    test_gene = pd.get_dummies(X_test_df["Gene"], drop_first=False)

    val_gene = val_gene.reindex(columns=train_gene.columns, fill_value=0)
    test_gene = test_gene.reindex(columns=train_gene.columns, fill_value=0)

    return train_gene, val_gene, test_gene


def build_variation_features(X_train_df, X_val_df, X_test_df):
    train_var = pd.get_dummies(X_train_df["Variation"], drop_first=False)
    val_var = pd.get_dummies(X_val_df["Variation"], drop_first=False)
    test_var = pd.get_dummies(X_test_df["Variation"], drop_first=False)

    val_var = val_var.reindex(columns=train_var.columns, fill_value=0)
    test_var = test_var.reindex(columns=train_var.columns, fill_value=0)

    return train_var, val_var, test_var


def build_gene_variation_features(X_train_df, X_val_df, X_test_df):
    train_gene, val_gene, test_gene = build_gene_features(X_train_df, X_val_df, X_test_df)
    train_var, val_var, test_var = build_variation_features(X_train_df, X_val_df, X_test_df)

    X_train_gene_var = pd.concat([train_gene, train_var], axis=1).astype("float64")
    X_val_gene_var = pd.concat([val_gene, val_var], axis=1).astype("float64")
    X_test_gene_var = pd.concat([test_gene, test_var], axis=1).astype("float64")

    X_val_gene_var = X_val_gene_var.reindex(columns=X_train_gene_var.columns, fill_value=0)
    X_test_gene_var = X_test_gene_var.reindex(columns=X_train_gene_var.columns, fill_value=0)

    return X_train_gene_var, X_val_gene_var, X_test_gene_var


def build_text_features(
    X_train_df,
    X_val_df,
    X_test_df,
    text_column="clean_text",
    min_df=10,
    max_df=0.9,
    max_features=5000,
    ngram_range=(1, 1)
):
    tfidf = TfidfVectorizer(
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english"
    )

    X_train_text = tfidf.fit_transform(X_train_df[text_column])
    X_val_text = tfidf.transform(X_val_df[text_column])
    X_test_text = tfidf.transform(X_test_df[text_column])

    return X_train_text, X_val_text, X_test_text, tfidf


def merge_features(
    X_train_gene_var,
    X_val_gene_var,
    X_test_gene_var,
    X_train_text,
    X_val_text,
    X_test_text
):
    X_train_gene_var_sparse = csr_matrix(X_train_gene_var.to_numpy(dtype="float64"))
    X_val_gene_var_sparse = csr_matrix(X_val_gene_var.to_numpy(dtype="float64"))
    X_test_gene_var_sparse = csr_matrix(X_test_gene_var.to_numpy(dtype="float64"))

    X_train_final = hstack([X_train_gene_var_sparse, X_train_text]).tocsr()
    X_val_final = hstack([X_val_gene_var_sparse, X_val_text]).tocsr()
    X_test_final = hstack([X_test_gene_var_sparse, X_test_text]).tocsr()

    return X_train_final, X_val_final, X_test_final