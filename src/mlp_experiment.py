from time import perf_counter

import numpy as np
import torch
import torchvision
from threadpoolctl import threadpool_info, threadpool_limits

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import CandidateResult, create_cv_splits, select_hyperparameters
from .mlp import MLP, OUTPUT_DIM, create_model, predict_labels, train_model
from .result_io import save_cv_result


HIDDEN_ARCHITECTURES = (
    (128,),
    (256,),
    (512,),
    (128, 128),
    (256, 256),
    (512, 512),
)


# Verify PyTorch and native thread counts outside the timed operations
def check_threads() -> list[tuple[str, int]]:
    intra_op = torch.get_num_threads()
    inter_op = torch.get_num_interop_threads()
    native_pools = [(pool["internal_api"], pool["num_threads"]) for pool in threadpool_info()]
    if (intra_op, inter_op) != (1, 1) or any(count != 1 for _, count in native_pools):
        raise RuntimeError(
            f"Expected single-thread execution. PyTorch intra-op {intra_op}, "
            f"inter-op {inter_op}. Native pools {native_pools}."
        )
    return native_pools


# Save one configuration after all ten folds finish
def save_candidate(result: CandidateResult[dict[str, list[int]]]) -> None:
    save_cv_result("mlp", result)
    seconds = sum(fold["training_seconds"] + fold["prediction_seconds"] for fold in result["folds"])
    print(f"Saved {result['configuration']!r}. Total fit and predict time {seconds:.3f}s.", flush=True)


# Evaluate the fixed grid and report the selected architecture
def run_experiment() -> dict[str, list[int]]:
    start = perf_counter()
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)

    X, y = load_preprocessed_fashion_mnist_training()
    splits = create_cv_splits(y)
    if len(y) != 60_000 or len(splits) != 10 or any(
        (len(train), len(validation)) != (54_000, 6_000) for train, validation in splits
    ):
        raise ValueError("Expected 10 folds with 54,000 training and 6,000 validation samples each.")

    configurations = [{"hidden_sizes": list(architecture)} for architecture in HIDDEN_ARCHITECTURES]
    fold_predictions: np.ndarray | None = None

    # Keep a reference to the timed predictions for checks after scoring
    def capture_predictions(model: MLP, features: np.ndarray) -> np.ndarray:
        nonlocal fold_predictions
        fold_predictions = predict_labels(model, features)
        return fold_predictions

    # Check fold outputs and report the parameter count on the first fold
    def check_fold(fold: int, model: MLP) -> None:
        nonlocal fold_predictions
        check_threads()
        if (
            fold_predictions is None
            or fold_predictions.shape != (6_000,)
            or fold_predictions.dtype != np.int64
            or np.any((fold_predictions < 0) | (fold_predictions >= OUTPUT_DIM))
        ):
            raise RuntimeError(f"Unexpected validation predictions for fold {fold}.")
        fold_predictions = None

        parameters = tuple(model.parameters())
        if any(parameter.device.type != "cpu" for parameter in parameters):
            raise RuntimeError(f"Expected a CPU model for fold {fold}.")
        if not all(torch.isfinite(parameter).all().item() for parameter in parameters):
            print(f"  Warning: non-finite model parameters in fold {fold}.", flush=True)
        if fold == 1:
            count = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
            print(f"  Trainable parameters {count:,}.", flush=True)

    with threadpool_limits(limits=1):
        native_pools = check_threads()
        print(f"PyTorch {torch.__version__}. torchvision {torchvision.__version__}.", flush=True)
        print(
            f"CPU. PyTorch intra-op {torch.get_num_threads()}, inter-op {torch.get_num_interop_threads()}. "
            f"Native pools (API, threads) {native_pools}.",
            flush=True,
        )
        selected, results = select_hyperparameters(
            X, y, splits, configurations, create_model, train_model, capture_predictions,
            on_candidate_complete=save_candidate, show_fold_progress=True, on_fold_complete=check_fold,
        )

    fold_count = sum(len(result["folds"]) for result in results)
    print(f"Verified prediction labels and single-thread CPU execution across {fold_count} folds.", flush=True)
    selected_accuracy = next(
        result["summary"]["accuracy"][0] for result in results if result["configuration"] == selected
    )
    print(f"Selected configuration {selected!r}. Mean CV accuracy {selected_accuracy!r}.", flush=True)
    print(f"Experiment wall-clock time {perf_counter() - start:.6f} s.", flush=True)
    return selected


if __name__ == "__main__":
    run_experiment()
