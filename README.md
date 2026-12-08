# Credit Card Fraud Detection

<p align="center">
  <strong>A privacy-conscious machine learning workflow for identifying potentially fraudulent transactions</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Project type" src="https://img.shields.io/badge/Project-Classification-6A5ACD">
  <img alt="Privacy" src="https://img.shields.io/badge/Data-Privacy--first-16865A">
</p>

> **Educational project only.** This prototype is not a bank fraud-control system, payment authorization service, financial recommendation, or production risk engine. It must not be used to block transactions or make decisions about real customers.

## Contents

- [Project overview](#project-overview)
- [Problem statement](#problem-statement)
- [Dataset and privacy](#dataset-and-privacy)
- [Methodology](#methodology)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Run locally in VS Code](#run-locally-in-vs-code)
- [Score a new feature file](#score-a-new-feature-file)
- [Interactive exploration](#interactive-exploration)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future enhancements](#future-enhancements)
- [Authoring and acknowledgements](#authoring-and-acknowledgements)

<details>
  <summary><strong>At a glance — expand project summary</strong></summary>

  This project analyzes an anonymized transaction dataset and evaluates supervised classifiers for the rare-event problem of credit-card fraud detection. It validates the feature schema, checks exact duplicates, uses class-weighted learning, compares multiple models on validation data, selects a threshold without using the final test set, and reports precision–recall-aware evaluation metrics.

  The supplied source workbook is deliberately **not included** in this repository or submission ZIP. Place an authorized local copy in `data/creditcard.xlsx` before running the workflow.
</details>

## Project overview

Payment systems process a large number of legitimate transactions and a very small number of fraudulent ones. A useful fraud-screening model must identify suspicious patterns without flooding investigators with false alerts. This project demonstrates the full supervised-learning workflow, from validation and exploratory analysis to model comparison, threshold selection, test-set evaluation and local inference.

The dataset's feature schema contains `Time`, `Amount`, `V1`–`V28`, and the target `Class`. The source workbook does not provide business-level definitions for the individual `V` features, so they are treated as numerical model inputs rather than interpreted as customer attributes.

### Project objectives

1. Understand the class imbalance and quality of the provided transaction table.
2. Validate the expected schema and identify missing values and exact duplicate rows.
3. Compare a simple baseline with supervised classifiers.
4. Address rare fraud examples with class-weighted learning.
5. Select a model using validation PR-AUC and tune its decision threshold on validation F1.
6. Evaluate the selected model on a separate, stratified test set.
7. Keep raw source data and row-level predictions out of the public repository by default.

## Problem statement

Build an educational binary classifier that assigns a fraud-risk score to a transaction feature vector and labels it as legitimate (`Class = 0`) or potentially fraudulent (`Class = 1`). Because fraud accounts for a very small fraction of the records, accuracy alone is not an adequate measure of usefulness. Precision, recall, F1, PR-AUC, ROC-AUC and the confusion matrix are used to explain the trade-off between missed fraud and false alerts.

## Dataset and privacy

### Dataset profile

| Property | Observed value |
|---|---:|
| Source rows | 284,807 |
| Source columns | 31 |
| Model input features | 30 |
| Target column | `Class` |
| Legitimate transactions (`Class = 0`) | 284,315 |
| Fraud transactions (`Class = 1`) | 492 |
| Fraud share | 0.173% |
| Missing cells in required fields | 0 |
| Excess exact duplicate rows | 1,081 |
| Distinct duplicate groups | 773 |
| Rows after exact-deduplication | 283,726 |

The 1,081 excess exact duplicate rows were removed before splitting. Duplicate feature vectors in the provided workbook had consistent `Class` labels. The first occurrence was retained. After deduplication, 473 fraud and 283,253 legitimate rows remained.

### Feature dictionary

| Feature | Description used in this project |
|---|---|
| `Time` | Numeric transaction-time feature supplied in the workbook |
| `V1`–`V28` | Transformed numeric features; individual field meanings are not documented in the workbook |
| `Amount` | Transaction amount supplied in the workbook |
| `Class` | Binary target: 0 = legitimate, 1 = fraud |

### Privacy-by-default handling

- The original Excel workbook is not bundled or committed. It may contain data that the repository owner is not authorized to redistribute.
- `.gitignore` excludes the `data/` directory and common raw-data formats (`.xlsx`, `.xls`, `.csv`, `.parquet`).
- The training pipeline passes only the fixed allowlist `Time`, `V1`–`V28`, and `Amount` to the model.
- The prediction script does not copy arbitrary input columns into its output. It writes only a row number, predicted class and fraud probability.
- No source rows, card numbers, customer names, account identifiers, addresses or contact details are included in this package.
- Review all notebook outputs, charts and staged files before publishing. See [PRIVACY.md](PRIVACY.md).

## Methodology

```mermaid
flowchart TD
    A[Local authorized Excel or CSV file] --> B[Schema and numeric validation]
    B --> C[Duplicate and missing-value checks]
    C --> D[Stratified development / test split]
    D --> E[Train and validation split]
    E --> F[Compare candidate classifiers]
    F --> G[Select highest validation PR-AUC]
    G --> H[Choose threshold using validation F1]
    H --> I[Refit on development data]
    I --> J[Evaluate once on held-out test data]
    J --> K[Save metrics, plots and model]
```

### Preprocessing and splitting

- The required 30 numeric features are validated; missing or non-numeric values stop the pipeline rather than being silently imputed.
- Exact duplicate rows are removed while preserving the first occurrence.
- A stratified 80/20 development/test split is used (`random_state=42`).
- The development portion is split again into training and validation partitions (80/20, stratified).
- Standard scaling is included inside the Logistic Regression pipeline. Decision Tree and Gaussian Naive Bayes use the validated numeric features directly.
- No resampling is applied. Logistic Regression and Decision Tree use class weighting to account for the rare positive class.

### Models compared

| Candidate | Role | Validation PR-AUC |
|---|---|---:|
| Logistic Regression (`class_weight="balanced"`) | Main linear classifier | **0.8129** |
| Decision Tree (`class_weight="balanced"`) | Non-linear interpretable comparison | 0.5757 |
| Gaussian Naive Bayes | Probabilistic baseline | 0.2071 |
| Dummy Classifier | Majority-class reference baseline | 0.0017 |

The selected model is **Logistic Regression**. The threshold is chosen on validation data by maximizing F1; it is not selected by optimizing the final test set.

## Results

<details open>
  <summary><strong>Held-out test performance — selected threshold</strong></summary>

  | Metric | Test result |
  |---|---:|
  | Accuracy | 99.94% |
  | Balanced accuracy | 87.88% |
  | Precision | 84.71% |
  | Recall | 75.79% |
  | F1-score | 80.00% |
  | ROC-AUC | 0.9657 |
  | PR-AUC / Average Precision | 0.6718 |
  | Validation-selected threshold | 0.99999454 |

  Test-set size: 56,746 transactions, including 95 fraud cases and 56,651 legitimate cases.

  Confusion matrix (rows = actual, columns = predicted):

  |  | Predicted legitimate | Predicted fraud |
  |---|---:|---:|
  | Actual legitimate | 56,638 (TN) | 13 (FP) |
  | Actual fraud | 23 (FN) | 72 (TP) |

  At this threshold, 72 of the 95 fraud cases in the test split were detected, while 23 were missed; 13 legitimate transactions were flagged. These are benchmark test results, not an estimate of live-bank performance.
</details>

### Evaluation visuals

<p align="center">
  <img src="results/class_distribution.png" alt="Class distribution plot" width="47%">
  <img src="results/amount_distribution.png" alt="Transaction amount distribution plot" width="47%">
</p>
<p align="center">
  <img src="results/validation_model_comparison.png" alt="Validation model comparison by PR-AUC" width="47%">
  <img src="results/confusion_matrix.png" alt="Test confusion matrix" width="47%">
</p>

[Open the precision–recall curve](results/precision_recall_curve.png) · [Open complete metrics JSON](results/metrics.json)

**Interpretation:** The high accuracy is partly a consequence of the dominant legitimate class, so it should not be read in isolation. PR-AUC, precision, recall and the confusion matrix give a more useful view of rare-fraud detection. The selected threshold is close to 1 because the class-weighted model produces highly concentrated scores; threshold stability and calibration would need further study before any real deployment.

## Repository structure

```text
Credit-Card-Fraud-Detection/
├── README.md
├── PRIVACY.md
├── PROJECT_DESCRIPTION.txt
├── requirements.txt
├── .gitignore
├── data/
│   └── .gitkeep                 # raw data intentionally not included
├── models/
│   └── fraud_detection_model.joblib
├── notebooks/
│   └── Credit_Card_Fraud_Detection.ipynb
├── presentation/
│   └── Credit_Card_Fraud_Detection_VOIS_Template_Filled.pptx
├── results/
│   ├── amount_distribution.png
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── metrics.json
│   ├── precision_recall_curve.png
│   └── validation_model_comparison.png
└── src/
    ├── __init__.py
    ├── train.py
    └── predict.py
```

## Run locally in VS Code

### 1. Open the project

Extract the submission package, open the `Credit-Card-Fraud-Detection` folder in VS Code, and open **Terminal → New Terminal**.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the source workbook locally

Create the `data` folder if it does not exist and place an authorized copy of the task workbook here:

```text
data/creditcard.xlsx
```

The workbook is deliberately not included in the ZIP or GitHub repository. The loader also accepts CSV through the `--data` argument.

### 5. Train, compare and evaluate

```bash
python src/train.py --data data/creditcard.xlsx
```

The script creates or refreshes:

- `models/fraud_detection_model.joblib`
- `results/metrics.json`
- `results/class_distribution.png`
- `results/amount_distribution.png`
- `results/validation_model_comparison.png`
- `results/confusion_matrix.png`
- `results/precision_recall_curve.png`

### 6. Explore the notebook

```bash
jupyter lab notebooks/Credit_Card_Fraud_Detection.ipynb
```

The notebook includes guided EDA, model-result review and an optional interactive threshold explorer. It expects the local dataset at `data/creditcard.xlsx`.

## Score a new feature file

Prepare a CSV with exactly the model feature columns: `Time`, `V1`–`V28`, and `Amount`. Do not include names, card numbers, account IDs, addresses, or other personal information.

```bash
python src/predict.py --input data/new_transactions.csv --output results/predictions.csv
```

The script uses the threshold stored in the fitted model. To explore a different threshold explicitly:

```bash
python src/predict.py --input data/new_transactions.csv --output results/predictions.csv --threshold 0.50
```

The output contains only `Row_Number`, `Predicted_Class`, and `Fraud_Probability`. Local CSV input and output files are ignored by Git.

## Interactive exploration

The notebook includes an optional `ipywidgets` slider to explore how a threshold changes precision, recall, F1 and the confusion matrix. It is intended for learning and visual inspection only. The saved operating threshold is selected from validation data; do not use the held-out test split as a tuning set.

## Limitations and responsible use

- Fraud is extremely rare in the provided data; precision and recall will change with fraud prevalence.
- `V1`–`V28` are transformed features without business definitions in the task workbook, limiting explainability.
- The split is stratified and random; it does not establish performance under future time drift or a live transaction stream.
- The model is not calibrated or externally validated for any real institution.
- False positives can inconvenience customers; false negatives can miss fraudulent activity. Threshold selection is a policy decision that needs domain expertise.
- Production use would require independent validation, time-based evaluation, monitoring, calibration, explainability, security review, governance, and human oversight.
- No model can guarantee complete fraud detection or zero false alerts.

## Future enhancements

- Add time-based and out-of-period evaluation to measure concept drift.
- Compare additional imbalance-aware learners and cost-sensitive objectives.
- Calibrate probability scores and examine precision/recall at business-defined alert budgets.
- Add explainability analysis using feature attribution, while respecting the anonymized feature schema.
- Add monitoring for feature drift, prediction drift and alert volumes.
- Build a controlled review interface with role-based access and privacy-preserving audit logs.

## Authoring and acknowledgements

Prepared as a VOIS DIY AI/ML project submission. The source workbook was supplied for this project exercise; its raw rows are not redistributed in this package. Verify the dataset's license and permitted use independently before publishing or reusing the data.
