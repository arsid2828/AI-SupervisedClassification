import json

import numpy as np
from sklearn.neighbors import KNeighborsClassifier


def create_model(configuration) -> KNeighborsClassifier:
    return KNeighborsClassifier(
        n_neighbors=configuration["n_neighbors"],
        weights="uniform",
        algorithm="brute",
        metric="euclidean",
        n_jobs=1,
    )


def train_model(
    model: KNeighborsClassifier, X_train: np.ndarray, y_train: np.ndarray,
) -> None:
    model.fit(X_train, y_train)


def predict_labels(model: KNeighborsClassifier, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


def test_metrics(model: KNeighborsClassifier):
    return {
        "effective_search_algorithm": model._fit_method,
        "effective_distance_metric": model.effective_metric_,
        "estimator_parameters": json.dumps(model.get_params(), sort_keys=True),
    }
