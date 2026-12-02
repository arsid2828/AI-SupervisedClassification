import math

import torch
import torchvision
from threadpoolctl import threadpool_info, threadpool_limits
from torch import nn

from .dataset import load_preprocessed_fashion_mnist_training
from .evaluation import classification_accuracy, create_cv_splits, time_call
from .mlp import (
    BATCH_SIZE, DEVICE, EPOCHS, INPUT_DIM, LEARNING_RATE, OUTPUT_DIM, RANDOM_SEED,
    MLP, create_model, predict_labels, train_model,
)


FOLD_INDEX = 0
CONFIGURATION = {"hidden_sizes": [512, 512]}


# Measure validation accuracy and mean loss, then restore the previous model mode
def validation_metrics(
    model: MLP, features: torch.Tensor, labels: torch.Tensor,
) -> tuple[float, float]:
    loss_function = nn.CrossEntropyLoss(reduction="sum")
    correct = 0
    loss_sum = 0.0
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for batch_features, batch_labels in zip(
                features.split(BATCH_SIZE), labels.split(BATCH_SIZE), strict=True,
            ):
                logits = model(batch_features)
                loss_sum += loss_function(logits, batch_labels).item()
                correct += (logits.argmax(dim=1) == batch_labels).sum().item()
    finally:
        model.train(was_training)
    return correct / len(labels), loss_sum / len(labels)


# Benchmark one fit on the first stratified fold of the official training split
def main() -> None:
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)

    X, y = load_preprocessed_fashion_mnist_training()
    train_indices, validation_indices = create_cv_splits(y)[FOLD_INDEX]
    if (len(train_indices), len(validation_indices)) != (54_000, 6_000):
        raise ValueError("Expected 54,000 training and 6,000 validation samples.")

    X_train, y_train = X[train_indices], y[train_indices]
    X_validation, y_validation = X[validation_indices], y[validation_indices]
    del X, y
    validation_features = torch.as_tensor(X_validation, dtype=torch.float32, device=DEVICE)
    validation_labels = torch.as_tensor(y_validation, dtype=torch.int64, device=DEVICE)

    model = create_model(CONFIGURATION)
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    architecture = [INPUT_DIM, *CONFIGURATION["hidden_sizes"], OUTPUT_DIM]
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}. Fold index {FOLD_INDEX}.")
    print(f"Architecture {architecture} with ReLU hidden layers")
    print(f"Trainable parameters {parameter_count:,}")
    print(f"Parameter storage {parameter_bytes:,} bytes ({parameter_bytes / 2**20:.4f} MiB)")
    for name, features, labels in (
        ("Training", X_train, y_train),
        ("Validation", X_validation, y_validation),
    ):
        array_bytes = features.nbytes + labels.nbytes
        print(f"{name} features {features.shape} {features.dtype}, labels {labels.shape} {labels.dtype}")
        print(
            f"{name} array storage {array_bytes:,} bytes ({array_bytes / 2**20:.4f} MiB), "
            f"features {features.nbytes:,} bytes, labels {labels.nbytes:,} bytes"
        )

    history: list[tuple[int, float, float, float]] = []

    # Time each diagnostic pass and keep its metrics in epoch order
    def record_validation(epoch: int, fitted_model: MLP) -> None:
        (accuracy, loss), seconds = time_call(
            validation_metrics, fitted_model, validation_features, validation_labels,
        )
        history.append((epoch, accuracy, loss, seconds))

    with threadpool_limits(limits=1):
        native_pools = [(pool["internal_api"], pool["num_threads"]) for pool in threadpool_info()]
        print(f"PyTorch intra-op {torch.get_num_threads()}, inter-op {torch.get_num_interop_threads()}")
        print(f"Native pools (API, threads) {native_pools}")
        print(
            f"Fitting once on {DEVICE} with seed {RANDOM_SEED}, {EPOCHS} epochs, batch size {BATCH_SIZE}, "
            f"CrossEntropyLoss and SGD at learning rate {LEARNING_RATE}",
            flush=True,
        )
        record_validation(0, model)
        _, fit_seconds = time_call(
            train_model, model, X_train, y_train, on_epoch_complete=record_validation,
        )
        predictions, prediction_seconds = time_call(predict_labels, model, X_validation)
        finite_parameters = all(torch.isfinite(parameter).all().item() for parameter in model.parameters())

    print("Epoch  Validation accuracy  Validation loss  Diagnostic seconds")
    for epoch, accuracy, loss, seconds in history:
        print(f"{epoch:5}  {accuracy:19.4%}  {loss:15.8f}  {seconds:18.6f}")

    final_accuracy = classification_accuracy(y_validation, predictions)
    correct = int((predictions == y_validation).sum())
    diagnostic_seconds = sum(seconds for _, _, _, seconds in history[1:])
    print(f"Final validation accuracy {final_accuracy:.4%} ({correct:,} / {len(y_validation):,} correct)")
    print(f"Finite validation losses at all epochs {all(math.isfinite(loss) for _, _, loss, _ in history)}")
    print(f"Finite final parameters {finite_parameters}")
    print(f"Initial validation outside fit {history[0][3]:.6f} s")
    print(f"Total diagnostic fit time {fit_seconds:.6f} s")
    print(f"Epoch-level validation time within fit {diagnostic_seconds:.6f} s")
    print(f"Approximate net training time {fit_seconds - diagnostic_seconds:.6f} s")
    print(f"Final validation prediction time {prediction_seconds:.6f} s")
    print(f"Mean batch prediction cost {1_000 * prediction_seconds / len(y_validation):.6f} ms/sample")
    print("Official fit timing will call train_model without the epoch callback.")


if __name__ == "__main__":
    main()
