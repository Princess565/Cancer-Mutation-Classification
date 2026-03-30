from sklearn.metrics import (
    accuracy_score,
    log_loss,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(
    model,
    X,
    y,
    dataset_name="Validation",
    labels=None,
    show_confusion_matrix=True
):
    """
    Evaluate a trained classification model.

    Parameters:
    - model: trained model
    - X: feature matrix
    - y: true labels
    - dataset_name: name of dataset (Train/Validation/Test)
    - labels: sorted list of class labels
    - show_confusion_matrix: whether to plot confusion matrix

    Returns:
    - dict containing metrics and predictions
    """

    # ----------------------------
    # Predictions
    # ----------------------------
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)

    # ----------------------------
    # Metrics
    # ----------------------------
    acc = accuracy_score(y, y_pred)
    ll = log_loss(y, y_prob)

    print(f"\n{dataset_name} Results")
    print("-" * 50)
    print(f"{dataset_name} Accuracy: {acc:.4f}")
    print(f"{dataset_name} Log Loss: {ll:.4f}")

    print(f"\nClassification Report ({dataset_name}):\n")
    print(classification_report(y, y_pred))

    # ----------------------------
    # Confusion Matrix
    # ----------------------------
    cm = confusion_matrix(y, y_pred, labels=labels)

    if show_confusion_matrix:
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels
        )
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title(
            f"{dataset_name} Confusion Matrix\n"
            f"Accuracy: {acc:.3f} | Log Loss: {ll:.4f}"
        )
        plt.tight_layout()
        plt.show()

    # ----------------------------
    # Return results
    # ----------------------------
    return {
        "accuracy": acc,
        "log_loss": ll,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "confusion_matrix": cm
    }