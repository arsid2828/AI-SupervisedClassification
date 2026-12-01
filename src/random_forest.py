from collections.abc import Mapping

import numpy as np
from sklearn.ensemble import RandomForestClassifier


# Create a fresh random forest with the configured number of trees
def create_model(configuration: Mapping[str, int]) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=configuration["n_estimators"],
        criterion="entropy",
        max_features="sqrt",
        max_depth=None,
        bootstrap=True,
        max_samples=None,
        min_samples_split=2,
        min_samples_leaf=1,
        ccp_alpha=0.0,
        random_state=42,
        n_jobs=1,
        oob_score=False,
        warm_start=False,
        class_weight=None,
    )


# Fit the classifier on the prepared features and class labels
def train_model(
    model: RandomForestClassifier, X_train: np.ndarray, y_train: np.ndarray,
) -> None:
    model.fit(X_train, y_train)


# Predict one class label per sample
def predict_labels(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    return model.predict(X)
