# Assignment 2 — Supervised Classification on FashionMNIST

**Ca' Foscari University of Venice** · Foundations of Artificial Intelligence · Professor Andrea Torsello

Academic year 2026/2027 · Due 13 December 2026

This project will compare supervised classifiers on FashionMNIST, a dataset of 28 × 28 grayscale clothing images across 10 classes. The official split contains 60,000 training images and 10,000 test images.

## Assignment requirements

- Download FashionMNIST through `torchvision.datasets.FashionMNIST`, following the lecturer's loading example in `references/deep_learning.ipynb`.
- Train and compare the six classifier variants below. Use 10-way (10-fold) cross-validation to select hyperparameters for every variant.
- Submit the complete source code and measured classification performance for both cross-validation and final testing.
- Report training and prediction times separately, and explain how the variants differ in classification performance and computational requirements.

| Classifier variant | Library | Required comparison |
| --- | --- | --- |
| Linear SVM | scikit-learn | Linear kernel |
| Polynomial SVM | scikit-learn | Polynomial kernel with degree fixed at 2 |
| RBF SVM | scikit-learn | Radial basis function kernel |
| Random Forest | scikit-learn | Vary the number of trees |
| k-Nearest Neighbors (k-NN) | scikit-learn | Vary the number of neighbors |
| Multi-Layer Perceptron (MLP) | PyTorch | Compare one and two hidden layers and vary their widths |

## Planned evaluation

1. Use reproducible, shared stratified 10-fold splits of the official training set. Fit any data-dependent preprocessing on the training portion of each fold and initialize a fresh model for each fold.
2. Use validation accuracy as the primary score. Store individual fold scores and the mean and standard deviation for each configuration. Select each variant's hyperparameters using its mean validation accuracy.
3. Retrain each selected configuration on the full official training set. Reserve the official test set for final evaluation of the retrained models.
4. Measure training and prediction time separately under documented CPU and thread settings. Full-data cross-validation for the nonlinear SVMs may be computationally expensive. Retain all required folds and the full dataset when planning runs.
5. Document input representation, preprocessing, hyperparameter ranges, seeds, software versions, training procedures, and timing methods once those choices are made. Use the lecture slides for the theoretical background and explain the observed accuracy and computational trade-offs using measured results.

## Repository structure

```text
.
├── .gitignore             Git exclusions
├── README.md              Project overview and setup
├── requirements.txt       Direct Python dependencies
├── requirements-lock.txt  Exact versions for the verified Windows CPU environment
├── src/                   Python source package
├── data/                  Local dataset downloads
├── results/               Experimental outputs and CSV files
├── figures/               Generated plots
├── report/                Final assignment report
└── references/            Local lecture slides and example notebook
```

Dataset downloads, model checkpoints, and the local reference materials are ignored by Git. The directory markers keep the project layout available in a fresh checkout.

## Experiment hardware

- **CPU:** AMD Ryzen 5 7600, 6 cores, 12 threads, 3.80 GHz base frequency.
- **Memory:** 32 GB RAM.
- **Graphics:** AMD Radeon RX 6750 XT with 12 GB VRAM and integrated AMD Radeon Graphics.
- **OS and storage:** 64-bit Windows on x64, with approximately 350 GB of available storage.

All classifiers will use the CPU by default for the timing comparison.

## Python environment

The verified environment uses 64-bit CPython 3.12.10 on Windows x64 and pip 26.3. From the repository root in PowerShell, confirm that `python --version` reports `Python 3.12.10`, then create and activate `.venv`.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If `python` resolves to another version, use the full path to the Python 3.12.10 executable for the `-m venv` command. The installation commands below call the virtual environment's Python directly, so they also work without activation.

Upgrade pip to the verified version first. Install the two exact CPU wheels from the official PyTorch CPU index before applying `requirements-lock.txt` from PyPI. The second installation resolves the dependencies at their locked versions and retains the two matching CPU builds. [Official PyTorch CPU index](https://download.pytorch.org/whl/cpu)

```powershell
$venvPython = '.\.venv\Scripts\python.exe'
& $venvPython -m pip install --index-url https://pypi.org/simple --upgrade 'pip==26.3'
& $venvPython -m pip install --index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --no-deps 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
& $venvPython -m pip install --index-url https://pypi.org/simple --only-binary=:all: -r requirements-lock.txt
& $venvPython --version
& $venvPython -m pip check
```

`requirements.txt` lists the eight direct dependencies. `requirements-lock.txt` was generated with `pip freeze` and records the exact direct and transitive package versions for this Windows CPU environment. A package-resolution dry run verified that all 32 pinned wheels were available from their documented indexes.

| Library | Verified version |
| --- | --- |
| NumPy | 2.5.4 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| PyTorch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| Matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| tqdm | 4.70.1 |

PowerShell activation selected `.venv`, `pip check` found no broken requirements, and all eight libraries imported from the virtual environment. `torchvision.datasets.FashionMNIST` and the scikit-learn SVM, Random Forest, k-NN, and `StratifiedKFold` APIs imported successfully. PyTorch matrix multiplication and a native Torchvision operation both passed on the CPU. `torch.cuda.is_available()` returned `False`, and the installed PyTorch build reported no CUDA or ROCm support.

## Development status

Repository setup and CPU environment verification are complete. The project is ready for Dataset and Preprocessing. Classifiers, cross-validation, experiments, and the final report are planned for later stages.
