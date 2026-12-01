from statistics import mean

from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_info, threadpool_limits

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import classification_accuracy, create_cv_splits, time_call
from .random_forest import create_model, predict_labels, train_model


FOLD_INDEX = 0
N_ESTIMATORS = 10


# Time one fit and one validation prediction on the first stratified fold
def main() -> None:
    X, y = load_preprocessed_fashion_mnist_training()
    train_indices, validation_indices = create_cv_splits(y)[FOLD_INDEX]
    if (len(train_indices), len(validation_indices)) != (54_000, 6_000):
        raise ValueError("Expected 54,000 training and 6,000 validation samples.")

    X_train, y_train = X[train_indices], y[train_indices]
    X_validation, y_validation = X[validation_indices], y[validation_indices]
    del X, y

    fold_bytes = X_train.nbytes + y_train.nbytes + X_validation.nbytes + y_validation.nbytes
    model = create_model({"n_estimators": N_ESTIMATORS})
    print(f"scikit-learn {sklearn_version}. Fold index {FOLD_INDEX}.", flush=True)
    print(f"Training features {X_train.shape}, labels {y_train.shape}", flush=True)
    print(f"Validation features {X_validation.shape}, labels {y_validation.shape}", flush=True)
    print(f"Fold feature and label arrays {fold_bytes / 2**20:.2f} MiB", flush=True)

    with threadpool_limits(limits=1):
        native_threads = [pool["num_threads"] for pool in threadpool_info()]
        print(f"n_jobs={model.n_jobs}, native pool thread counts {native_threads}", flush=True)
        print(f"Fitting Random Forest with {N_ESTIMATORS} trees", flush=True)
        _, training_seconds = time_call(train_model, model, X_train, y_train)
        predictions, prediction_seconds = time_call(predict_labels, model, X_validation)

    accuracy = classification_accuracy(y_validation, predictions)
    trees = model.estimators_
    print(f"Fitted trees {len(trees)}")
    print(f"Validation accuracy {accuracy:.8f} ({accuracy:.4%})")
    print(f"Training time {training_seconds:.6f} s")
    print(f"Prediction time {prediction_seconds:.6f} s")
    print(f"Mean tree depth {mean(tree.get_depth() for tree in trees):.2f}")
    print(f"Mean node count per tree {mean(tree.tree_.node_count for tree in trees):.2f}")


if __name__ == "__main__":
    main()
