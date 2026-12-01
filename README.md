# Fashion-MNIST Supervised Classification

Assignment 2 for Foundations of Artificial Intelligence at Ca' Foscari University of Venice.

The assignment compares SVM, Random Forest, k-NN, and MLP on Fashion-MNIST. Data preparation, the shared evaluation framework, and the linear, degree-2 polynomial, and RBF SVM adapters are implemented. Definitive cross-validation is complete for all three SVM kernels.

## SVM methodology

All SVM runs use a 200 MB kernel cache and limit each detected native CPU thread pool to one thread. The runner evaluates configurations and folds sequentially. Definitive cross-validation uses all 60,000 official training images and one shared set of ten shuffled stratified splits with seed 42. Each fold fits a fresh model on 54,000 images and validates on 6,000. Training and prediction are timed separately. The highest mean validation accuracy wins, with ties resolved by configuration order. The official test set is reserved for final evaluation.

Use Python 3.12 with the dependencies in `requirements.txt`. The tested Python 3.12.10 environment is recorded in `requirements-lock.txt`, including CPU builds of PyTorch and torchvision. Torchvision expects the complete extracted Fashion-MNIST cache under `data/FashionMNIST/raw/`. The SVM runner loads and preprocesses only the training split.

## Results

- `results/svm/benchmark.csv` contains the preliminary first-fold benchmarks for the three kernels at 2,000, 5,000, 10,000, and 54,000 training images.
- `results/svm/linear/cv_folds.csv` and `cv_summary.csv` contain the definitive linear results for `C=0.1`, `C=1.0`, and `C=10.0`. The selected value is `C=0.1`.
- `results/svm/poly/cv_folds.csv` and `cv_summary.csv` contain the definitive degree-2 polynomial results. The selected value is `C=10.0`.
- `results/svm/rbf/cv_folds.csv` and `cv_summary.csv` contain all five RBF configurations from the C and gamma searches. The selected configuration is `C=10.0`, `gamma=0.03`, with 90.8633% mean validation accuracy.
- Each kernel directory contains the independent test metrics in `test_results.csv` and the indexed test labels in `test_predictions.csv`.

`python -m src.svm_experiment` runs the final RBF gamma comparison at `C=10.0` with `gamma=0.003` and `gamma=0.03`. It saves the results in `results/svm/rbf/` alongside the phase 1 results. The shared `run_experiment` function also accepts linear and polynomial configurations.

`python -m src.svm_analysis --cv-only` reads the saved CV summaries and generates the four standalone plots and their 2×2 overview in `figures/svm/`. The C sweeps use `gamma="scale"` for polynomial and RBF, with the fixed-gamma RBF timings printed separately.

`python -m src.svm_analysis` also regenerates the independent test comparison and confusion matrices from saved predictions and prints class-level accuracy and confusion counts.
