# Fashion-MNIST Supervised Classification

Assignment 2 compares SVM, Random Forest, k-NN, and MLP on Fashion-MNIST.

## Installation

Use Python 3.12.10 (64-bit) and PowerShell from the project directory.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

## Run the experiments

Fashion-MNIST downloads automatically if it is missing. Each command runs cross-validation and independent test evaluation.

~~~powershell
python -m src.experiments --model all
python -m src.experiments --model svm
python -m src.experiments --model random_forest
python -m src.experiments --model knn
python -m src.experiments --model mlp
~~~

- `src/` contains the classifiers and experiment runner.
- `data/` caches Fashion-MNIST.
- `figures/` contains the figures used in the report.
- `results/` preserves the original measurements. Each new run writes to a separate folder in `reproduced_results/`.
