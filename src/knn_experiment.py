from time import perf_counter

from sklearn import __version__ as sklearn_version
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_info, threadpool_limits

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import CandidateResult, create_cv_splits, select_hyperparameters
from .knn import create_model, predict_labels, train_model
from .result_io import save_cv_result


NEIGHBOR_COUNTS = (1, 3, 5, 7, 11, 15, 21)


# Check thread limits after each timed fold
def check_fold_threads(fold: int, model: KNeighborsClassifier) -> None:
    native_threads = [pool["num_threads"] for pool in threadpool_info()]
    if model.n_jobs != 1 or any(count != 1 for count in native_threads):
        raise RuntimeError(
            f"Expected single-thread execution for fold {fold}. "
            f"n_jobs={model.n_jobs}, native pool thread counts {native_threads}."
        )


# Save one configuration after all ten folds finish
def save_candidate(result: CandidateResult[dict[str, int]]) -> None:
    save_cv_result("knn", result)
    seconds = sum(fold["training_seconds"] + fold["prediction_seconds"] for fold in result["folds"])
    print(f"Saved {result['configuration']!r}. Total fit and predict time {seconds:.3f}s.", flush=True)


# Evaluate the fixed grid and report the selected configuration
def run_experiment() -> dict[str, int]:
    start = perf_counter()
    X, y = load_preprocessed_fashion_mnist_training()
    splits = create_cv_splits(y)
    if len(y) != 60_000 or len(splits) != 10 or any(
        (len(train), len(validation)) != (54_000, 6_000) for train, validation in splits
    ):
        raise ValueError("Expected 10 folds with 54,000 training and 6,000 validation samples each.")

    configurations = [{"n_neighbors": count} for count in NEIGHBOR_COUNTS]
    with threadpool_limits(limits=1):
        native_threads = [pool["num_threads"] for pool in threadpool_info()]
        print(f"scikit-learn {sklearn_version}. Native pool thread counts {native_threads}.", flush=True)
        selected, results = select_hyperparameters(
            X, y, splits, configurations, create_model, train_model, predict_labels,
            on_candidate_complete=save_candidate, show_fold_progress=True,
            on_fold_complete=check_fold_threads,
        )

    selected_accuracy = next(
        result["summary"]["accuracy"][0] for result in results if result["configuration"] == selected
    )
    print(f"Selected configuration {selected!r}. Mean CV accuracy {selected_accuracy!r}.", flush=True)
    print(f"Experiment wall-clock time {perf_counter() - start:.6f} s.", flush=True)
    return selected


if __name__ == "__main__":
    run_experiment()
