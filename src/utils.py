import os
import joblib


def create_directory(path: str):
    """
    Create directory if it does not exist.
    """
    os.makedirs(path, exist_ok=True)


def save_model(model, filepath: str):
    """
    Save model to disk using joblib.
    """
    joblib.dump(model, filepath)
    print(f"Model saved to: {filepath}")


def load_model(filepath: str):
    """
    Load model from disk.
    """
    model = joblib.load(filepath)
    print(f"Model loaded from: {filepath}")
    return model


def print_shape_info(X_train, X_val, X_test):
    """
    Print dataset shapes.
    """
    print("X_train shape:", X_train.shape)
    print("X_val shape:", X_val.shape)
    print("X_test shape:", X_test.shape)