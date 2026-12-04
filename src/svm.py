import json

import numpy as np
from sklearn.svm import SVC


CACHE_SIZE_MB = 200


def create_model(configuration) -> SVC:
    parameters = dict(configuration)
    kernel = parameters.get("kernel", "rbf")
    if kernel not in ("linear", "poly", "rbf"):
        raise ValueError("Expected an SVM kernel of 'linear', 'poly', or 'rbf'.")
    if parameters.get("cache_size", CACHE_SIZE_MB) != CACHE_SIZE_MB:
        raise ValueError(f"The SVC kernel cache is fixed at {CACHE_SIZE_MB} MB.")
    parameters["cache_size"] = CACHE_SIZE_MB
    if kernel == "poly":
        if parameters.get("degree", 2) != 2:
            raise ValueError("The polynomial kernel requires degree 2.")
        parameters["degree"] = 2
    return SVC(**parameters)


def train_model(model: SVC, X_train: np.ndarray, y_train: np.ndarray) -> None:
    model.fit(X_train, y_train)


def predict_labels(model: SVC, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


def test_metrics(model: SVC):
    return {
        "support_vectors": int(model.n_support_.sum()),
        "effective_gamma": None if model.kernel == "linear" else float(model._gamma),
        "estimator_parameters": json.dumps(model.get_params(), sort_keys=True),
    }
