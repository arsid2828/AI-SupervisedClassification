from collections.abc import Mapping

import numpy as np
from sklearn.svm import SVC


# Create a fresh SVC with one of the assignment kernels
def create_model(configuration: Mapping[str, object]) -> SVC:
    parameters = dict(configuration)
    kernel = parameters.get("kernel", "rbf")
    if kernel not in ("linear", "poly", "rbf"):
        raise ValueError("Expected an SVM kernel of 'linear', 'poly', or 'rbf'.")
    if kernel == "poly":
        if parameters.get("degree", 2) != 2:
            raise ValueError("The polynomial kernel requires degree 2.")
        parameters["degree"] = 2
    return SVC(**parameters)


# Fit the classifier on the prepared features and class labels
def train_model(model: SVC, X_train: np.ndarray, y_train: np.ndarray) -> None:
    model.fit(X_train, y_train)


# Predict one class label per sample
def predict_labels(model: SVC, X: np.ndarray) -> np.ndarray:
    return model.predict(X)
