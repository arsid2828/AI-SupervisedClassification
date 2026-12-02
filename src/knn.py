from collections.abc import Mapping

import numpy as np
from sklearn.neighbors import KNeighborsClassifier


# Create a fresh k-NN classifier with the configured number of neighbors
def create_model(configuration: Mapping[str, int]) -> KNeighborsClassifier:
    return KNeighborsClassifier(
        n_neighbors=configuration["n_neighbors"],
        weights="uniform",
        algorithm="brute",
        metric="euclidean",
        n_jobs=1,
    )


# Fit the classifier on the prepared features and class labels
def train_model(
    model: KNeighborsClassifier, X_train: np.ndarray, y_train: np.ndarray,
) -> None:
    model.fit(X_train, y_train)


# Predict one class label per sample
def predict_labels(model: KNeighborsClassifier, X: np.ndarray) -> np.ndarray:
    return model.predict(X)
