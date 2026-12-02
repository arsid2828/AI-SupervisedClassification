import csv
import json
from hashlib import sha256

import numpy as np
import torch
import torchvision
from threadpoolctl import threadpool_limits
from torch import nn

from .dataset import load_preprocessed_fashion_mnist
from .evaluation import as_label_vector, evaluate_test
from .mlp import (
    BATCH_SIZE, DEVICE, EPOCHS, INPUT_DIM, LEARNING_RATE, OUTPUT_DIM, RANDOM_SEED,
    MLP, create_model, predict_labels, train_model,
)
from .mlp_experiment import HIDDEN_ARCHITECTURES, check_threads
from .result_io import RESULTS_DIR, save_test_result


CLASSIFIER_FAMILY = "mlp"


# Select and verify the winner in the original CV evaluation order
def read_winner() -> tuple[dict[str, list[int]], float]:
    candidates = {
        json.dumps({"hidden_sizes": list(architecture)}, separators=(",", ":")): architecture
        for architecture in HIDDEN_ARCHITECTURES
    }
    accuracies: dict[str, float] = {}
    path = RESULTS_DIR / CLASSIFIER_FAMILY / "cv_summary.csv"
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, strict=True):
            hyperparameters = row["hyperparameters"]
            if hyperparameters not in candidates or hyperparameters in accuracies:
                raise ValueError(f"Unexpected or duplicate MLP configuration {hyperparameters!r}.")
            if row["configuration_id"] != sha256(hyperparameters.encode("utf-8")).hexdigest():
                raise ValueError(f"Invalid configuration ID for {hyperparameters!r}.")
            accuracy = float(row["accuracy_mean"])
            if not 0 <= accuracy <= 1:
                raise ValueError(f"Invalid mean CV accuracy for {hyperparameters!r}.")
            accuracies[hyperparameters] = accuracy

    if len(accuracies) != len(candidates):
        raise ValueError("Expected one CV result for each MLP candidate.")
    winner = max(candidates, key=accuracies.__getitem__)
    architecture, cv_accuracy = candidates[winner], accuracies[winner]
    if architecture != (512, 512) or cv_accuracy != 0.8624833333333334:
        raise ValueError(f"Unexpected CV winner {architecture!r} with mean accuracy {cv_accuracy!r}.")
    return {"hidden_sizes": list(architecture)}, cv_accuracy


# Verify the fitted architecture and return its parameter count and storage
def check_model(model: MLP) -> tuple[int, int]:
    layer_types = [type(layer) for layer in model.layers]
    linear_layers = [layer for layer in model.layers if isinstance(layer, nn.Linear)]
    if (
        layer_types != [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
        or [(layer.in_features, layer.out_features) for layer in linear_layers]
        != [(784, 512), (512, 512), (512, 10)]
        or any(layer.bias is None for layer in linear_layers)
    ):
        raise RuntimeError("The fitted model does not match the selected architecture.")

    parameters = tuple(model.parameters())
    if any(parameter.device.type != "cpu" or parameter.dtype != torch.float32 for parameter in parameters):
        raise RuntimeError("Expected float32 parameters on CPU.")
    if not all(torch.isfinite(parameter).all().item() for parameter in parameters):
        raise RuntimeError("The fitted model contains non-finite parameters.")
    count = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    if count != 669_706:
        raise RuntimeError(f"Expected 669,706 trainable parameters, found {count:,}.")
    storage_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    return count, storage_bytes


# Fit and evaluate the verified configuration once on the official splits
def main() -> None:
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    configuration, cv_accuracy = read_winner()
    print(f"Verified CV winner {configuration!r}. Mean accuracy {cv_accuracy!r}.", flush=True)

    X_train, y_train, X_test, y_test = load_preprocessed_fashion_mnist(download=False)
    if (X_train.shape, y_train.shape, X_test.shape, y_test.shape) != (
        (60_000, INPUT_DIM), (60_000,), (10_000, INPUT_DIM), (10_000,),
    ):
        raise ValueError("Expected the complete official Fashion-MNIST training and test splits.")
    for name, features, labels in (("Training", X_train, y_train), ("Test", X_test, y_test)):
        array_bytes = features.nbytes + labels.nbytes
        print(f"{name} features {features.shape} {features.dtype}, labels {labels.shape} {labels.dtype}.")
        print(
            f"{name} input array storage {array_bytes:,} bytes ({array_bytes / 2**20:.4f} MiB), "
            f"features {features.nbytes:,} bytes, labels {labels.nbytes:,} bytes.",
            flush=True,
        )

    with threadpool_limits(limits=1):
        native_pools = check_threads()
        print(f"PyTorch {torch.__version__}. torchvision {torchvision.__version__}.", flush=True)
        print(
            f"CPU. PyTorch intra-op {torch.get_num_threads()}, inter-op {torch.get_num_interop_threads()}. "
            f"Native pools (API, threads) {native_pools}.",
            flush=True,
        )
        print("Fitting once on the full training split and predicting the official test split.", flush=True)
        model, predictions, accuracy, fit_seconds, predict_seconds = evaluate_test(
            X_train, y_train, X_test, y_test, configuration,
            create_model, train_model, predict_labels,
        )
        check_threads()
        parameter_count, parameter_bytes = check_model(model)

    predictions = as_label_vector(predictions)
    if (
        predictions.shape != (10_000,) or predictions.dtype != np.int64
        or np.any((predictions < 0) | (predictions >= OUTPUT_DIM))
    ):
        raise ValueError("Expected one int64 class label in 0 through 9 for each test sample.")
    correct = int(np.count_nonzero(predictions == y_test))
    incorrect = len(y_test) - correct
    if accuracy != correct / len(y_test):
        raise RuntimeError("Test accuracy does not match the number of correct predictions.")

    prediction_ms_per_sample = 1_000 * predict_seconds / len(y_test)
    settings = {
        "device": str(DEVICE),
        "hidden_activation": "ReLU",
        "output": "logits",
        "loss": "CrossEntropyLoss",
        "optimizer": "SGD",
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "random_seed": RANDOM_SEED,
        "shuffle": True,
        "num_workers": 0,
        "torch_intra_op_threads": 1,
        "torch_inter_op_threads": 1,
        "native_threads_per_pool": 1,
        "momentum": 0.0,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "scheduler": None,
        "early_stopping": False,
    }
    metrics = {
        "cv_accuracy_mean": cv_accuracy,
        "training_samples": len(y_train),
        "test_samples": len(y_test),
        "correct_samples": correct,
        "incorrect_samples": incorrect,
        "trainable_parameters": parameter_count,
        "parameter_bytes": parameter_bytes,
        "training_input_bytes": X_train.nbytes + y_train.nbytes,
        "test_input_bytes": X_test.nbytes + y_test.nbytes,
        "mean_batch_prediction_ms_per_sample": prediction_ms_per_sample,
        "training_settings": json.dumps(settings, sort_keys=True),
    }
    configuration_id = save_test_result(
        CLASSIFIER_FAMILY, configuration, y_test, predictions, accuracy, fit_seconds, predict_seconds,
        extra_metrics=metrics,
    )
    print(f"Saved test results for configuration {configuration_id}.", flush=True)
    print(f"Test accuracy {accuracy!r} ({accuracy:.4%}). {correct:,} correct, {incorrect:,} incorrect.")
    print(f"Fit {fit_seconds:.6f} s. Prediction {predict_seconds:.6f} s.")
    print(f"Mean batch prediction cost {prediction_ms_per_sample:.6f} ms/sample.")
    print(f"Trainable parameters {parameter_count:,}. Parameter storage "
          f"{parameter_bytes:,} bytes ({parameter_bytes / 2**20:.4f} MiB).")
    print(f"Verified finite CPU parameters and predictions {predictions.shape} {predictions.dtype}.")


if __name__ == "__main__":
    main()
