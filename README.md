# Credit Card Fraud Detection

This project is based on a public credit card transactions dataset (`creditcard.csv`) and includes:

- **EDA (Exploratory Data Analysis)**: class distribution, amount/time distributions, correlation heatmap, and key feature visualizations
- **Feature Engineering**: amount binning, time-period features, rolling-window frequency/statistical features, V-feature combinations, and exporting `features.csv`
- **Model Training & Evaluation**: a training pipeline based on `XGBoost + StandardScaler + SMOTE`, producing a confusion matrix and an AUC curve

> Note: All scripts in this repository can be run directly (data/output paths have been aligned to the current folder structure, and output directories are created automatically).

## Requirements

- **Python**: 3.8+ (recommended 3.10/3.11)
- **Dependencies**: see `requirements.txt`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data and Project Structure

Key directories (matching this repository):

```text
cds524/
  files/
    dataset/
      creditcard.csv
    csv/
      features.csv                # Feature engineering output (generated/overwritten after running)
    01eda_graph/                  # EDA figures (generated after running)
    02training_graph/             # Training/evaluation figures (generated after running)
  src/
    notebooks/
      01_eda.py
      02_features_extract.py
      03_training.py
  requirements.txt
```

## Quick Start (Recommended Order)

Run the following from the repository root:

### 1) Run EDA and export figures

```bash
python src/notebooks/01_eda.py
```

Outputs:

- `files/01eda_graph/*.png`

### 2) Feature engineering: generate the training feature table

```bash
python src/notebooks/02_features_extract.py
```

Outputs:

- `files/csv/features.csv`

### 3) Training and evaluation

```bash
python src/notebooks/03_training.py
```

Outputs (partial):

- Console: 5-fold cross-validation metrics (AUC / F1 / Accuracy / Precision / Recall) and overall AUC
- Figures: `files/02training_graph/00cm.png`, `files/02training_graph/01auc.png`

## Training Configuration Notes

Key switches in `src/notebooks/03_training.py`:

- `IS_OPTUNA_STUDY=True`: enable Optuna hyperparameter search (slower)
- `IS_OPTUNA_STUDY=False`: train directly using the fixed parameters in the script (faster)

> Note: The Optuna section for `XGBoost` currently includes `device='cuda'`. If your machine does not have CUDA/GPU support, you may need to change it to a CPU configuration.

## FAQ

### 1) It says it cannot find `creditcard.csv`

- Confirm the dataset path exists: `files/dataset/creditcard.csv`
- Confirm you are running commands from the **repository root** (do not run inside `src/`)

### 2) Saving fails because output directories do not exist

The scripts include `os.makedirs(..., exist_ok=True)` and will automatically create:

- `files/01eda_graph/`
- `files/csv/`
- `files/02training_graph/`

### 3) Optuna training is too slow

In `src/notebooks/03_training.py`, change:

- `IS_OPTUNA_STUDY=True` to `False`

## Acknowledgements

Dataset: public credit card fraud detection dataset (a commonly used version is the Kaggle `creditcard.csv`).
