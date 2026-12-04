import json
from statistics import mean

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def create_model(configuration) -> RandomForestClassifier:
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


def train_model(
    model: RandomForestClassifier, X_train: np.ndarray, y_train: np.ndarray,
) -> None:
    model.fit(X_train, y_train)


def predict_labels(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


def test_metrics(model: RandomForestClassifier):
    depths = [tree.get_depth() for tree in model.estimators_]
    node_counts = [tree.tree_.node_count for tree in model.estimators_]
    return {
        "fitted_trees": len(model.estimators_),
        "mean_tree_depth": mean(depths),
        "max_tree_depth": max(depths),
        "mean_node_count": mean(node_counts),
        "total_node_count": sum(node_counts),
        "estimator_parameters": json.dumps(model.get_params(), sort_keys=True),
    }
