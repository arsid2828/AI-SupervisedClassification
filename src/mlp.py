from collections.abc import Callable, Mapping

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
    # Build one or two ReLU hidden layers followed by a linear output layer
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

    # Return raw class logits for a batch of flattened images
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


# Create a fresh model with reproducible CPU initialization
def create_model(configuration: Mapping[str, list[int]]) -> MLP:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(RANDOM_SEED)
        return MLP(configuration.get("hidden_sizes", []))


# Fit the model in place using reproducibly shuffled mini-batches
def train_model(
    model: MLP,
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    on_epoch_complete: Callable[[int, MLP], None] | None = None,
) -> None:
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
    for epoch in range(1, EPOCHS + 1):
        for batch_features, batch_labels in batches:
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()
        if on_epoch_complete is not None:
            on_epoch_complete(epoch, model)


# Predict one class label per sample in input order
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
