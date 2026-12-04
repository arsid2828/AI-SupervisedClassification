import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


INPUT_DIM = 784
OUTPUT_DIM = 10
DEVICE = torch.device("cpu")
RANDOM_SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.02


class MLP(nn.Module):
    def __init__(self, hidden_sizes: list[int]) -> None:
        super().__init__()
        if (
            not isinstance(hidden_sizes, list)
            or len(hidden_sizes) not in (1, 2)
            or any(type(size) is not int or size <= 0 for size in hidden_sizes)
        ):
            raise ValueError("hidden_sizes must be a list of one or two positive integers.")

        layers: list[nn.Module] = []
        input_dim = INPUT_DIM
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_size, device=DEVICE, dtype=torch.float32))
            layers.append(nn.ReLU())
            input_dim = hidden_size
        layers.append(nn.Linear(input_dim, OUTPUT_DIM, device=DEVICE, dtype=torch.float32))
        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def create_model(configuration) -> MLP:
    # Seed initialization without changing the caller's PyTorch RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(RANDOM_SEED)
        return MLP(configuration.get("hidden_sizes", []))


def train_model(model: MLP, X_train: np.ndarray, y_train: np.ndarray) -> None:
    features = torch.as_tensor(X_train, dtype=torch.float32, device=DEVICE)
    labels = torch.as_tensor(y_train, dtype=torch.int64, device=DEVICE)
    shuffle_generator = torch.Generator(device=DEVICE).manual_seed(RANDOM_SEED)
    batches = DataLoader(
        TensorDataset(features, labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
        drop_last=False,
    )
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for _ in range(EPOCHS):
        for batch_features, batch_labels in batches:
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()


def predict_labels(model: MLP, X: np.ndarray) -> np.ndarray:
    features = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    predictions = np.empty(len(features), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), BATCH_SIZE):
            stop = start + BATCH_SIZE
            logits = model(features[start:stop])
            predictions[start:stop] = logits.argmax(dim=1).numpy()
    return predictions


def test_metrics(model: MLP, training_bytes, test_bytes, prediction_seconds, test_samples):
    parameters = tuple(model.parameters())
    if not all(torch.isfinite(parameter).all().item() for parameter in parameters):
        raise RuntimeError("The fitted MLP contains non-finite parameters.")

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
        "torch_intra_op_threads": torch.get_num_threads(),
        "torch_inter_op_threads": torch.get_num_interop_threads(),
        "native_threads_per_pool": 1,
        "momentum": 0.0,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "scheduler": None,
        "early_stopping": False,
    }
    return {
        "trainable_parameters": sum(p.numel() for p in parameters if p.requires_grad),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in parameters),
        "training_input_bytes": training_bytes,
        "test_input_bytes": test_bytes,
        "mean_batch_prediction_ms_per_sample": 1_000 * prediction_seconds / test_samples,
        "training_settings": json.dumps(settings, sort_keys=True),
    }
