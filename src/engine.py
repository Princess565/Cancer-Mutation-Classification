from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier


def train_logistic_regression(X_train, y_train, C=10, solver="saga", max_iter=1000, random_state=42):
    model = LogisticRegression(
        C=C,
        solver=solver,
        max_iter=max_iter,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train,
    y_train,
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_naive_bayes(X_train, y_train, alpha=1.0):
    model = MultinomialNB(alpha=alpha)
    model.fit(X_train, y_train)
    return model


def train_knn(X_train, y_train, n_neighbors=5, weights="distance"):
    model = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights
    )
    model.fit(X_train, y_train)
    return model


def predict_model(model, X):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)
    return y_pred, y_prob