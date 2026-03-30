from sklearn.model_selection import train_test_split

from src.data_loader import load_and_merge_data
from src.preprocessing import preprocess_dataframe
from src.feature_engineering import (
    build_gene_variation_features,
    build_text_features,
    merge_features
)
from src.engine import train_logistic_regression
from src.evaluate import evaluate_model
from src.utils import print_shape_info, create_directory, save_model


def main():
    print("Step 1: Loading data...")
    df = load_and_merge_data(
        "data/training_variants.csv",
        "data/training_text.csv"
    )

    print("Step 2: Preprocessing...")
    df = preprocess_dataframe(df, text_column="TEXT")

    print("Step 3: Splitting data...")
    X = df[["Gene", "Variation", "clean_text"]]
    y = df["Class"]

    X_temp, X_test_df, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
    )

    print("Step 4: Building Gene + Variation features...")
    X_train_gene_var, X_val_gene_var, X_test_gene_var = build_gene_variation_features(
        X_train_df, X_val_df, X_test_df
    )

    print("Step 5: Building text features...")
    X_train_text, X_val_text, X_test_text, tfidf = build_text_features(
        X_train_df, X_val_df, X_test_df
    )

    print("Step 6: Merging features...")
    X_train_final, X_val_final, X_test_final = merge_features(
        X_train_gene_var,
        X_val_gene_var,
        X_test_gene_var,
        X_train_text,
        X_val_text,
        X_test_text
    )

    print_shape_info(X_train_final, X_val_final, X_test_final)

    print("Step 7: Training logistic regression...")
    log_model = train_logistic_regression(
        X_train_final,
        y_train,
        C=10,
        solver="saga",
        max_iter=1000,
        random_state=42
    )

    print("Step 8: Evaluating...")
    labels = sorted(y_train.unique())

    train_results = evaluate_model(
        log_model, X_train_final, y_train, dataset_name="Training", labels=labels
    )
    val_results = evaluate_model(
        log_model, X_val_final, y_val, dataset_name="Validation", labels=labels
    )
    test_results = evaluate_model(
        log_model, X_test_final, y_test, dataset_name="Test", labels=labels
    )

    print("Step 9: Saving model...")
    create_directory("models")
    save_model(log_model, "models/logistic_regression_model.pkl")
    save_model(tfidf, "models/tfidf_vectorizer.pkl")

    print("Done.")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test Log Loss: {test_results['log_loss']:.4f}")


if __name__ == "__main__":
    main()