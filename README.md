# Assignment 2 — Supervised Classification on FashionMNIST

**Ca' Foscari University of Venice** · Foundations of Artificial Intelligence · Professor Andrea Torsello

Academic year 2026/2027 · Due 13 December 2026

This project will compare supervised classifiers on FashionMNIST, a dataset of 28 × 28 grayscale clothing images across 10 classes. The official split contains 60,000 training images and 10,000 test images.

## Assignment requirements

- Download FashionMNIST through `torchvision.datasets.FashionMNIST`, following the lecturer's loading example in `references/deep_learning.ipynb`.
- Train and compare the six classifier variants below. Use 10-way (10-fold) cross-validation to select hyperparameters for every variant.
- Submit the complete source code and measured classification performance for both cross-validation and final testing.
- Report training and prediction times separately, and explain how the variants differ in classification performance and computational requirements.

The assignment permits scikit-learn and PyTorch. The table shows the libraries chosen for this project.

| Classifier variant | Library | Required comparison |
| --- | --- | --- |
| Linear SVM | scikit-learn | Linear kernel |
| Polynomial SVM | scikit-learn | Polynomial kernel with degree fixed at 2 |
| RBF SVM | scikit-learn | Radial basis function kernel |
| Random Forest | scikit-learn | Vary the number of trees |
| k-Nearest Neighbors (k-NN) | scikit-learn | Vary the number of neighbors |
| Multi-Layer Perceptron (MLP) | PyTorch | Compare one and two hidden layers and vary their widths |

## Evaluation protocol

1. Preserve the official split and sample order. Flatten each image in row-major order to 784 features and divide its pixels by 255. Features are `float32` and class labels are `int64`. The fixed scaling uses no fitted parameters.
2. Create one list of shuffled stratified 10-fold splits from `y_train` with seed `42` and reuse it across classifier variants and configurations. Each fold uses 54,000 training samples and 6,000 validation samples. Each factory call must create a fresh model. Fit any future data-dependent preprocessing using only the training portion of the fold.
3. Use accuracy as a fraction in `[0, 1]`. Save the per-fold accuracy and elapsed times together with their means and population standard deviations. For the equal-sized Fashion-MNIST folds, compute the mean accuracy by dividing total correct predictions by total validation samples. Select each variant's configuration by mean validation accuracy, using the first candidate in the evaluation order for an exact tie.
4. Fit a fresh model with the selected configuration on the full official training set. Use the official test set once for the final evaluation of each selected variant.
5. Time the training and prediction calls separately with `time.perf_counter()`. Dataset loading, shared preprocessing, model construction, fold indexing, scoring, and CSV writing are outside the timed calls. Record the actual CPU thread settings and any work performed inside the classifier callbacks in the final report.

## Dataset analysis

From the repository root, download the dataset once and generate the class counts and sample figure.

```powershell
& .\.venv\Scripts\python.exe -c 'from src.dataset import load_fashion_mnist; load_fashion_mnist()'
& .\.venv\Scripts\python.exe -m src.dataset_analysis
```

## Saving experiment results

Pass a result-saving callback to `select_hyperparameters` to write each completed candidate before starting the next one. Each classifier variant should use a distinct output directory under `results/`. A configuration ID hashes the JSON hyperparameters with sorted keys. Re-saving the same ID replaces its records within that directory. Use a different results root to retain runs with different seeds, fold definitions, or other settings outside the configuration.

For each classifier variant, `cv_summary.csv` records completed candidates and `cv_folds.csv` contains their fold details. `test_results.csv` and `test_predictions.csv` follow the same pattern for the final test. Use one writer per variant directory and read the files after the writer stops. Use only detail rows whose configuration ID appears in the corresponding summary file. If writing is interrupted, rerun the incomplete candidate and save it again.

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
├── REPORT_HociaArsid_900707.docx  Draft assignment report
└── references/            Local lecture slides and example notebook
```

Dataset downloads, model checkpoints, and local course materials are ignored by Git. A fresh checkout includes the `data/`, `results/`, and `figures/` directories. Obtain the course references separately.

## Experiment hardware

- **CPU:** AMD Ryzen 5 7600, 6 cores, 12 threads, 3.80 GHz base frequency.
- **Memory:** 32 GB RAM.
- **Graphics:** AMD Radeon RX 6750 XT with 12 GB VRAM and integrated AMD Radeon Graphics.
- **OS:** 64-bit Windows on x64.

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

`requirements.txt` lists the eight packages installed directly for the project. The current code uses NumPy, scikit-learn, PyTorch, Torchvision, and Matplotlib. The environment also includes pandas, seaborn, and tqdm. `requirements-lock.txt` records the exact package versions for the Windows CPU environment.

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

Dataset loading, preprocessing, dataset analysis, and shared evaluation and CSV persistence are implemented. The classifier implementations, experiment results, and remaining report sections are pending.
