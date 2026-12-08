"""Score a local CSV containing only the model's anonymized feature columns.

Example:
python src/predict.py --input data/new_transactions.csv --output results/predictions.csv

The output intentionally contains only a row number, predicted label and score;
source columns and any accidental identifier fields are never copied to output.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from joblib import load

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "fraud_detection_model.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score anonymized transaction feature rows.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with Time, V1..V28 and Amount")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "predictions.csv")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold override (0-1)")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")
    if not args.model.exists():
        raise FileNotFoundError(f"Trained model not found: {args.model}. Run src/train.py first.")

    bundle = load(args.model)
    features = bundle["feature_columns"]
    threshold = bundle["threshold"] if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    # Read only the allowed feature names. Any unrelated column (including
    # names, identifiers, account fields or notes) is discarded immediately.
    header = pd.read_csv(args.input, nrows=0).columns.tolist()
    missing = [name for name in features if name not in header]
    if missing:
        raise ValueError(f"Input CSV is missing required feature columns: {missing}")
    frame = pd.read_csv(args.input, usecols=features)
    frame = frame[features].apply(pd.to_numeric, errors="coerce")
    if frame.isna().any().any():
        raise ValueError("Required feature values contain missing or non-numeric entries.")

    probabilities = bundle["model"].predict_proba(frame.to_numpy())[:, 1]
    predicted = (probabilities >= threshold).astype(int)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({
        "Row_Number": range(1, len(frame) + 1),
        "Predicted_Class": predicted,
        "Fraud_Probability": probabilities,
    })
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result):,} rows. Results written to {args.output}")
    print("Reminder: educational prototype only; do not use for real-time payment decisions.")


if __name__ == "__main__":
    main()
