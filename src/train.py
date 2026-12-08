"""Train and evaluate an educational credit-card fraud detection model.

The raw dataset is intentionally not included in this repository. Place the
provided workbook at data/creditcard.xlsx or pass --data with a local path.
Only the approved model features are used; any unrelated columns are ignored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import posixpath
import zipfile
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42


def read_xlsx_stream(path: Path) -> pd.DataFrame:
    """Load a numeric .xlsx sheet with a low-overhead streaming XML reader.

    The task workbook is large (roughly 285k rows). Reading worksheet XML
    directly avoids the high memory/time overhead of a general Excel engine.
    """
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with zipfile.ZipFile(path) as archive:
        workbook_root = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet = workbook_root.find(f"{ns}sheets/{ns}sheet")
        rel_id = sheet.attrib[f"{rel_ns}id"]
        rel_root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = None
        for rel in rel_root:
            if rel.attrib.get("Id") == rel_id:
                target = rel.attrib["Target"]
                break
        if not target:
            raise ValueError("Could not resolve the first worksheet in the Excel workbook.")
        sheet_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))

        shared_strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in shared_root.findall(f"{ns}si"):
                shared_strings.append("".join(t.text or "" for t in item.findall(f".//{ns}t")))

        headers = None
        data_rows = []
        with archive.open(sheet_path) as stream:
            for _, element in ET.iterparse(stream, events=("end",)):
                if element.tag != f"{ns}row":
                    continue
                row_values = [None] * 31
                for col_index, cell in enumerate(element.findall(f"{ns}c")):
                    if col_index >= 31:
                        continue
                    value_node = cell.find(f"{ns}v")
                    value = None if value_node is None else value_node.text
                    if value is not None and cell.attrib.get("t") == "s":
                        value = shared_strings[int(value)]
                    elif value is not None:
                        value = float(value)
                    row_values[col_index] = value
                if headers is None:
                    headers = row_values
                else:
                    data_rows.append([np.nan if value is None else value for value in row_values])
                element.clear()
    if headers is None:
        raise ValueError("The workbook does not contain a data sheet.")
    return pd.DataFrame(np.asarray(data_rows, dtype=np.float64), columns=headers)


def load_dataset(path: Path) -> pd.DataFrame:
    """Read an Excel or CSV dataset and validate the expected feature schema."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place the supplied workbook at data/creditcard.xlsx, or use --data PATH. "
            "The dataset is excluded from GitHub by default."
        )
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        frame = read_xlsx_stream(path)
    elif suffix == ".xls":
        raise ValueError("Legacy .xls files are not supported; save the workbook as .xlsx or CSV.")
    elif suffix == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("Supported dataset formats are .xlsx and .csv")

    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Use only known anonymized model fields. Extra input columns are not passed
    # to the estimator, saved model, charts or predictions.
    frame = frame[required].copy()
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[required].isna().any().any():
        raise ValueError("Missing or non-numeric values found in required columns. Review the local source file.")
    observed_classes = set(frame[TARGET].unique().tolist())
    if not observed_classes.issubset({0, 1}) or len(observed_classes) != 2:
        raise ValueError(f"Expected binary Class labels 0 and 1; found {sorted(observed_classes)}")
    return frame


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    """Pick the F1-maximizing threshold from validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1_values = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = int(np.nanargmax(f1_values[:-1]))
    return float(thresholds[best_idx]), {
        "validation_best_f1": float(f1_values[best_idx]),
        "validation_precision": float(precision[best_idx]),
        "validation_recall": float(recall[best_idx]),
    }


def save_charts(
    original_y: pd.Series,
    clean_frame: pd.DataFrame,
    validation_results: dict,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    threshold: float,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution — count view makes the severe imbalance explicit.
    counts = original_y.value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(["Legitimate (0)", "Fraud (1)"], counts.values)
    ax.set_title("Transaction Class Distribution")
    ax.set_ylabel("Number of transactions")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "class_distribution.png", dpi=180)
    plt.close(fig)

    # 2. Amount distribution: logarithmic x-axis keeps the long tail readable.
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for label, name in [(0, "Legitimate"), (1, "Fraud")]:
        values = clean_frame.loc[clean_frame[TARGET] == label, "Amount"].to_numpy()
        ax.hist(np.log1p(values), bins=55, alpha=0.58, density=True, label=name)
    ax.set_title("Transaction Amount Distribution (log1p scale)")
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "amount_distribution.png", dpi=180)
    plt.close(fig)

    # 3. Model comparison on validation set only.
    names = list(validation_results)
    values = [validation_results[name]["validation_pr_auc"] for name in names]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(names, values)
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_title("Model Comparison — Validation PR-AUC")
    ax.set_ylabel("Average precision / PR-AUC")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "validation_model_comparison.png", dpi=180)
    plt.close(fig)

    # 4. Confusion matrix for final untouched test set.
    predictions = (test_scores >= threshold).astype(int)
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Legitimate (0)", "Fraud (1)"],
        yticklabels=["Legitimate (0)", "Fraud (1)"],
        title="Confusion Matrix — Held-out Test Set",
        ylabel="Actual class", xlabel="Predicted class",
    )
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{cm[row, col]:,}", ha="center", va="center", color="black", fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=8, ha="right")
    fig.subplots_adjust(left=0.20, bottom=0.17, right=0.94, top=0.88)
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # 5. Precision-recall curve is more informative than accuracy for rare fraud.
    precision, recall, _ = precision_recall_curve(y_test, test_scores)
    ap = average_precision_score(y_test, test_scores)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(recall, precision, label=f"Logistic Regression (AP={ap:.3f})")
    ax.axhline(float(np.mean(y_test)), linestyle="--", label=f"Prevalence={np.mean(y_test):.4f}")
    ax.set_title("Precision–Recall Curve — Held-out Test Set")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "precision_recall_curve.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the credit card fraud detection models.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "creditcard.xlsx", help="Local .xlsx or .csv dataset path")
    args = parser.parse_args()

    print(f"Loading dataset from {args.data} ...", flush=True)
    frame = load_dataset(args.data)
    print(f"Loaded {len(frame):,} rows. Preparing data ...", flush=True)
    original_rows = len(frame)
    original_y = frame[TARGET].copy()
    duplicate_rows = int(frame.duplicated(keep="first").sum())
    duplicate_groups = int(frame.loc[frame.duplicated(keep=False)].drop_duplicates().shape[0])
    # Duplicate feature rows were checked in the supplied workbook and carried
    # consistent Class labels. Keep the first occurrence to limit leakage.
    clean = frame.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"Removed {duplicate_rows:,} excess duplicate rows. Training models ...", flush=True)
    X = clean[FEATURES].to_numpy(dtype=np.float64)
    y = clean[TARGET].to_numpy(dtype=np.int8)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.20, random_state=RANDOM_STATE, stratify=y_dev
    )

    candidates = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=0.5, class_weight="balanced", max_iter=2000,
                solver="lbfgs", random_state=RANDOM_STATE,
            )),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20,
            class_weight="balanced", random_state=RANDOM_STATE,
        ),
        "Gaussian Naive Bayes": GaussianNB(),
        "Dummy Baseline": DummyClassifier(strategy="prior", random_state=RANDOM_STATE),
    }

    validation_results = {}
    for name, estimator in candidates.items():
        print(f"Training {name} ...", flush=True)
        estimator.fit(X_train, y_train)
        scores = estimator.predict_proba(X_val)[:, 1]
        threshold, threshold_metrics = best_f1_threshold(y_val, scores)
        validation_results[name] = {
            "validation_pr_auc": float(average_precision_score(y_val, scores)),
            "validation_roc_auc": float(roc_auc_score(y_val, scores)),
            "threshold": threshold,
            **threshold_metrics,
        }

    # Select with validation PR-AUC only; keep the test set untouched until now.
    best_name = max(validation_results, key=lambda key: validation_results[key]["validation_pr_auc"])
    selected_threshold = validation_results[best_name]["threshold"]
    best_model = candidates[best_name]
    best_model.fit(X_dev, y_dev)
    test_scores = best_model.predict_proba(X_test)[:, 1]
    y_pred = (test_scores >= selected_threshold).astype(np.int8)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "pr_auc": float(average_precision_score(y_test, test_scores)),
        "threshold": float(selected_threshold),
        "confusion_matrix": cm.tolist(),
        "test_rows": int(len(y_test)),
        "test_fraud": int(y_test.sum()),
        "test_legitimate": int((y_test == 0).sum()),
    }

    summary = {
        "source_rows": int(original_rows),
        "source_columns": int(frame.shape[1]),
        "source_features": len(FEATURES),
        "source_fraud": int(original_y.sum()),
        "source_legitimate": int((original_y == 0).sum()),
        "source_fraud_rate": float(original_y.mean()),
        "duplicate_excess_rows_removed": duplicate_rows,
        "duplicate_groups": duplicate_groups,
        "unique_rows": int(len(clean)),
        "unique_fraud": int(y.sum()),
        "unique_legitimate": int((y == 0).sum()),
        "missing_cells": int(frame.isna().sum().sum()),
        "deduplication": "Removed exact duplicate rows, retaining the first occurrence. Duplicate feature vectors in the supplied file had consistent Class labels.",
        "model_selection": "Highest validation PR-AUC; classification threshold selected by maximum validation F1.",
        "best_model": best_name,
        "validation_results": validation_results,
        "test_metrics": test_metrics,
        "split": {
            "development_fraction": 0.80,
            "test_fraction": 0.20,
            "train_fraction_within_development": 0.80,
            "validation_fraction_within_development": 0.20,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    dump(
        {
            "model": best_model,
            "feature_columns": FEATURES,
            "threshold": selected_threshold,
            "model_name": best_name,
        },
        MODELS_DIR / "fraud_detection_model.joblib",
        compress=3,
    )
    save_charts(original_y, clean, validation_results, y_test, test_scores, selected_threshold)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved model to: {MODELS_DIR / 'fraud_detection_model.joblib'}")
    print(f"Saved evaluation assets to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
