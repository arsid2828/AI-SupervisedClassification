from collections.abc import Iterable, Mapping

from sklearn import __version__ as sklearn_version
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import CandidateResult, create_cv_splits, select_hyperparameters
from .result_io import RESULTS_DIR, save_cv_result
from .svm import CACHE_SIZE_MB, create_model, predict_labels, train_model
from .svm_benchmark import THREAD_LIMIT, thread_settings


SVM_RESULTS_DIR = RESULTS_DIR / "svm"
RBF_GAMMA_CANDIDATES = ({"C": 10.0, "gamma": 0.003}, {"C": 10.0, "gamma": 0.03})


# Report the fitted kernel coefficient outside the timed operations
def report_fold(fold: int, model: SVC) -> None:
    if model.kernel in ("poly", "rbf"):
        print(f"  Fold {fold} effective gamma {float(model._gamma)!r}", flush=True)


# Evaluate one SVM kernel and save each completed configuration
def run_experiment(kernel: str, candidates: Iterable[Mapping[str, object]]) -> dict[str, object]:
    configurations = [
        dict(candidate, kernel=kernel, cache_size=CACHE_SIZE_MB) for candidate in candidates
    ]
    X, y = load_preprocessed_fashion_mnist_training()
    splits = create_cv_splits(y)
    if len(y) != 60_000 or len(splits) != 10 or any(
        (len(train), len(validation)) != (54_000, 6_000) for train, validation in splits
    ):
        raise ValueError("Expected 10 folds with 54,000 training and 6,000 validation samples each.")

    # Persist full-precision results before starting the next configuration
    def save_candidate(result: CandidateResult[dict[str, object]]) -> None:
        save_cv_result(kernel, result, results_root=SVM_RESULTS_DIR)
        seconds = sum(fold["training_seconds"] + fold["prediction_seconds"] for fold in result["folds"])
        print(f"Saved {result['configuration']!r}. Total fit and predict time {seconds:.3f}s.", flush=True)

    with threadpool_limits(limits=THREAD_LIMIT):
        print(f"scikit-learn {sklearn_version}. Thread settings {thread_settings()}", flush=True)
        for configuration in configurations:
            print(f"SVC parameters {create_model(configuration).get_params()}", flush=True)
        selected, _ = select_hyperparameters(
            X, y, splits, configurations, create_model, train_model, predict_labels,
            on_candidate_complete=save_candidate, show_fold_progress=True,
            on_fold_complete=report_fold,
        )

    print(f"Selected configuration {selected!r}", flush=True)
    return selected


if __name__ == "__main__":
    run_experiment("rbf", RBF_GAMMA_CANDIDATES)
