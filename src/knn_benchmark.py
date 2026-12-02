from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_info, threadpool_limits

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import classification_accuracy, create_cv_splits, time_call
from .knn import create_model, predict_labels, train_model


FOLD_INDEX = 0
N_NEIGHBORS = 5


# Time one fit and one validation prediction on the first stratified fold
def main() -> None:
    X, y = load_preprocessed_fashion_mnist_training()
    train_indices, validation_indices = create_cv_splits(y)[FOLD_INDEX]
    if (len(train_indices), len(validation_indices)) != (54_000, 6_000):
        raise ValueError("Expected 54,000 training and 6,000 validation samples.")

    X_train, y_train = X[train_indices], y[train_indices]
    X_validation, y_validation = X[validation_indices], y[validation_indices]
    del X, y

    model = create_model({"n_neighbors": N_NEIGHBORS})
    print(f"scikit-learn {sklearn_version}. Fold index {FOLD_INDEX}.", flush=True)
    for name, features, labels in (
        ("Training", X_train, y_train),
        ("Validation", X_validation, y_validation),
    ):
        print(f"{name} features {features.shape}, labels {labels.shape}", flush=True)
        print(
            f"{name} array memory {(features.nbytes + labels.nbytes) / 2**20:.2f} MiB "
            f"(features {features.nbytes:,} bytes, labels {labels.nbytes:,} bytes)",
            flush=True,
        )

    with threadpool_limits(limits=1):
        native_threads = [pool["num_threads"] for pool in threadpool_info()]
        print(f"n_jobs={model.n_jobs}, native pool thread counts {native_threads}", flush=True)
        print(f"Fitting k-NN with {model.n_neighbors} neighbors and {model.weights} weights", flush=True)
        _, training_seconds = time_call(train_model, model, X_train, y_train)
        predictions, prediction_seconds = time_call(predict_labels, model, X_validation)

    accuracy = classification_accuracy(y_validation, predictions)
    correct = int((predictions == y_validation).sum())
    print(f"Effective neighbor search algorithm {model._fit_method}")
    print(f"Effective distance metric {model.effective_metric_}")
    print(f"Validation accuracy {accuracy:.8f} ({accuracy:.4%})")
    print(f"Correct validation predictions {correct:,} / {len(y_validation):,}")
    print(f"Training time {training_seconds:.6f} s")
    print(f"Prediction time {prediction_seconds:.6f} s")
    print(f"Mean batch prediction cost {1_000 * prediction_seconds / len(y_validation):.6f} ms/sample")


if __name__ == "__main__":
    main()
