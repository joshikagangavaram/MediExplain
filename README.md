# MediExplain

**MediExplain: Explainable Healthcare Risk Prediction System** is a learning and research prototype that explores a public heart disease dataset, prepares it for binary risk classification, compares baseline models, and explains the saved model's behavior with SHAP and LIME.

## Project objectives

- Create a repeatable data-to-explanation workflow using a public dataset.
- Keep preprocessing separate from evaluation data to reduce leakage.
- Compare baseline classifiers with multiple metrics, including recall.
- Make model behavior easier to inspect with global and local explanations.
- Keep the results educational: this project is not a clinical decision tool.

## Completed stages

1. **Dataset collection** - `download_data.py` downloads UCI Heart Disease dataset 45 using `ucimlrepo` and saves `data/heart_disease.csv`.
2. **Exploratory Data Analysis** - `src/data_exploration.py` and `notebooks/01_data_exploration.ipynb` inspect data quality, distributions, target values, and feature relationships. Figures and a text summary are saved under `reports/`.
3. **Data preprocessing** - `src/preprocessing.py` derives a separate binary target from `num`, splits the data 80:20 with stratification and `random_state=42`, then fits median/mode imputers, scaling, and one-hot encoding on training data only.
4. **Model training and comparison** - `src/model_training.py` trains Logistic Regression, Decision Tree, and Random Forest baselines using the transformed training split. Each saved model bundle contains its fitted preprocessing transformer.
5. **Model evaluation** - the same training script evaluates the held-out test split with accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices. It writes a CSV comparison and a text report.
6. **SHAP and LIME explainability** - `src/explainability.py` loads the saved Logistic Regression bundle without retraining or refitting preprocessing. It creates global and local SHAP figures and LIME explanations for representative test predictions.

## Architecture and workflow

```text
UCI Heart Disease dataset
          |
          v
 data/heart_disease.csv
          |
          +--> EDA script / notebook --> reports/ and figures
          |
          v
 stratified train/test split (80/20, seed 42)
          |
          +--> fit preprocessing on train only --> transform train and test
          |
          +--> train three baseline classifiers --> compare on held-out test set
          |                                      --> models/*.joblib (local artifacts)
          |
          +--> load saved Logistic Regression bundle --> SHAP and LIME reports
```

The original `num` column is not a model input. A separate binary target maps `num = 0` to absence (0) and original values 1 through 4 to presence (1). The original dataset and target are preserved.

## Project layout

- `data/` - downloaded source dataset
- `notebooks/` - EDA notebook
- `src/` - EDA, preprocessing, model training/evaluation, and explainability scripts
- `models/` - locally generated model bundles; ignored by Git
- `reports/` - summaries, metric comparison, EDA plots, and SHAP/LIME figures
- `app/` - reserved for the future application stage
- `download_data.py` - UCI dataset downloader

## Dataset source and attribution

The data comes from the [UCI Machine Learning Repository Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), dataset ID 45. The current CSV contains the 303-row, 14-column processed dataset used by this project. UCI identifies the dataset as **CC BY 4.0**. If redistributing the dataset, retain this attribution:

> Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Licensed under CC BY 4.0.

The repository page documents the license and dataset details: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).

## Technologies

Python 3.14.5; NumPy; Pandas; SciPy; Matplotlib; Seaborn; Scikit-learn; Jupyter; SHAP; LIME; Streamlit; Plotly; `ucimlrepo`; and Joblib. The versions in `requirements.txt` are the versions installed in the environment used for this project.

## Installation

Use Python 3.14.5 and a virtual environment. From the project root in PowerShell, install into the existing `.venv` with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If creating a fresh environment, create it with Python 3.14.5 first, then run the same install command. These requirements pin the versions tested in the current environment; no package upgrade is implied.

## Run the workflow

Run commands from the project root using the existing environment:

```powershell
# Stage 1: download data (requires an internet connection)
.\.venv\Scripts\python.exe download_data.py

# Stage 2: generate EDA summary and figures
.\.venv\Scripts\python.exe src\data_exploration.py

# Stage 3: split and preprocess data (does not train a model)
.\.venv\Scripts\python.exe src\preprocessing.py

# Stages 4 and 5: train baseline models and evaluate/compare on the held-out set
.\.venv\Scripts\python.exe src\model_training.py

# Stage 6: explain the saved Logistic Regression model
.\.venv\Scripts\python.exe src\explainability.py
```

The EDA notebook can also be opened and run in Jupyter. The model training command creates the model bundles locally; those `.joblib` files are intentionally excluded from Git. Explainability requires the Logistic Regression bundle to exist, so run model training first.

## Evaluation results

The fixed 80:20 stratified split contains 242 training rows and 61 test rows. The values below are the recorded baseline results for positive class 1; confusion matrices use `[[TN, FP], [FN, TP]]`.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.885 | 0.839 | 0.929 | 0.881 | 0.966 | `[[28, 5], [2, 26]]` |
| Decision Tree | 0.738 | 0.676 | 0.821 | 0.742 | 0.744 | `[[22, 11], [5, 23]]` |
| Random Forest | 0.852 | 0.806 | 0.893 | 0.847 | 0.943 | `[[27, 6], [3, 25]]` |

Logistic Regression was the best baseline under the project's selection rule: recall first, then F1 and ROC-AUC as tie-breakers. These are results from one small holdout set, not evidence of clinical performance.

## Explainability methods

- **SHAP** reports transformed-feature contributions for the positive class (class 1), with global mean absolute importance, a beeswarm summary, and local explanations. For this linear classifier, values are on the class-1 log-odds scale. One-hot category indicators are shown as separate transformed features.
- **LIME** fits a simple local surrogate around selected raw-feature examples. The project reports a correctly predicted positive, a correctly predicted negative, and an incorrect prediction when those examples are available. LIME is an approximation whose explanation can depend on the local sampling setup.

These explanations describe how the saved model responds to its input features. They do not show that a feature causes disease.

## Limitations and disclaimer

This project uses a small, older dataset and a single holdout split. Results may not generalize to other populations or current care settings. Feature contributions, correlations, and classification scores do not establish causation or clinical usefulness. The model has not been clinically validated, and **MediExplain is not a diagnostic system**. Do not use it for medical decisions or advice.

## Upcoming development stages

- Build a Streamlit interface for interactive exploration.
- Add further validation, calibration, fairness checks, and robustness analysis before considering broader evaluation.
- Document deployment, privacy, and monitoring requirements if the prototype is ever shared beyond learning or research.
