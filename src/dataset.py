from pathlib import Path

import numpy as np
from torchvision.datasets import FashionMNIST


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_fashion_mnist(download: bool = True) -> tuple[FashionMNIST, FashionMNIST]:
    """Load the official training and test splits, in that order."""
    train_set = FashionMNIST(root=DATA_DIR, train=True, download=download)
    test_set = FashionMNIST(root=DATA_DIR, train=False, download=download)
    return train_set, test_set


def load_preprocessed_fashion_mnist(
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return X_train, y_train, X_test, and y_test in their original split order."""
    train_set, test_set = load_fashion_mnist(download=download)
    X_train, y_train = _preprocess_split(train_set)
    X_test, y_test = _preprocess_split(test_set)
    return X_train, y_train, X_test, y_test


def _preprocess_split(dataset: FashionMNIST) -> tuple[np.ndarray, np.ndarray]:
    pixels = dataset.data.numpy().reshape(len(dataset), -1)
    features = np.divide(pixels, 255, dtype=np.float32)
    labels = dataset.targets.numpy().astype(np.int64, copy=False)
    return features, labels
