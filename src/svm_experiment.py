from argparse import ArgumentParser
from collections.abc import Iterable, Mapping

from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import CandidateResult, create_cv_splits, select_hyperparameters
from .result_io import RESULTS_DIR, save_cv_result
from .svm import create_model, predict_labels, train_model
from .svm_benchmark import CACHE_SIZE_MB, THREAD_LIMIT, thread_settings


SVM_RESULTS_DIR = RESULTS_DIR / "svm"
LINEAR_CANDIDATES = ({"C": 0.1}, {"C": 1.0}, {"C": 10.0})


# Evaluate one SVM kernel and save each completed configuration
def run_experiment(
    kernel: str,
    candidates: Iterable[Mapping[str, object]],
    *,
    cache_size: int = CACHE_SIZE_MB,
) -> dict[str, object]:
    configurations = [
        dict(candidate, kernel=kernel, cache_size=cache_size) for candidate in candidates
    ]
    results_family = kernel if cache_size == CACHE_SIZE_MB else f"{kernel}_cache_{cache_size}mb"
    X, y = load_preprocessed_fashion_mnist_training()
    splits = create_cv_splits(y)
    if len(y) != 60_000 or len(splits) != 10 or any(
        (len(train), len(validation)) != (54_000, 6_000) for train, validation in splits
    ):
        raise ValueError("Expected 10 folds with 54,000 training and 6,000 validation samples each.")

    # Persist full-precision results before starting the next configuration
    def save_candidate(result: CandidateResult[dict[str, object]]) -> None:
        save_cv_result(results_family, result, results_root=SVM_RESULTS_DIR)
        seconds = sum(fold["training_seconds"] + fold["prediction_seconds"] for fold in result["folds"])
        print(f"Saved {result['configuration']!r}. Total fit and predict time {seconds:.3f}s.", flush=True)

    with threadpool_limits(limits=THREAD_LIMIT):
        print(f"scikit-learn {sklearn_version}. Thread settings {thread_settings()}", flush=True)
        for configuration in configurations:
            print(f"SVC parameters {create_model(configuration).get_params()}", flush=True)
        selected, _ = select_hyperparameters(
            X, y, splits, configurations, create_model, train_model, predict_labels,
            on_candidate_complete=save_candidate, show_fold_progress=True,
        )

    print(f"Selected configuration {selected!r}", flush=True)
    return selected


if __name__ == "__main__":
    parser = ArgumentParser(description="Run stratified cross-validation for the linear SVM.")
    parser.add_argument("--cache-size", type=int, default=CACHE_SIZE_MB, help="SVC cache size in MB.")
    parser.add_argument("--c", type=float, nargs="+", help="C values to evaluate in order.")
    args = parser.parse_args()
    candidates = LINEAR_CANDIDATES if args.c is None else [{"C": value} for value in args.c]
    run_experiment("linear", candidates, cache_size=args.cache_size)
