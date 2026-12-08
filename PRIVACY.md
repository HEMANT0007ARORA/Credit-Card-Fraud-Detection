# Privacy and safe-sharing notes

This project is designed to keep the transaction workbook local by default.

## What is shared

- Model source code, documentation, a fitted educational model, aggregate evaluation metrics and charts.
- The feature schema used by the model: `Time`, `V1`–`V28`, and `Amount`, plus `Class` for training/evaluation.
- No source transaction rows, card numbers, customer names, account identifiers, addresses, contact details or raw predictions are packaged.

## What is intentionally excluded

- The original Excel workbook and any CSV exports (`data/`, `*.xlsx`, `*.xls`, `*.csv`).
- Local prediction output files, secrets, credentials and environment files.

## Before pushing to a public repository

1. Keep the source workbook inside the ignored `data/` folder or another private local location.
2. Run `git status --short` and check that no raw data or personal information is staged.
3. Run `git check-ignore -v data/creditcard.xlsx` to confirm the dataset is ignored.
4. Review notebook outputs and screenshots before committing. Do not display actual source rows or identifiers.
5. Never place API keys, passwords, tokens or private connection strings in code or notebooks.
6. Remember that deleting a sensitive file in a later commit does not remove it from Git history. If a secret or sensitive dataset was committed, treat it as exposed and follow a history-cleanup and credential-rotation process.

The prediction script reads only the allowlisted model features and writes only a row number, predicted class and fraud probability. Any unrelated source columns are not copied to its output.

This is a best-effort project-level safeguard, not a guarantee against every possible data disclosure. Confirm that the source dataset is authorized for the intended use before sharing results.
