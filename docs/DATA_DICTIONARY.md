# Data dictionary

The uploaded workbook contains one transaction table with 31 columns. The model uses only the 30 numeric predictor fields listed below.

| Column | Role | Project interpretation |
|---|---|---|
| `Time` | Input | Numeric transaction-time feature; the workbook does not provide further field documentation. |
| `V1`–`V28` | Inputs | Transformed numeric features whose individual business meanings are not defined in the workbook. |
| `Amount` | Input | Transaction amount. |
| `Class` | Target | Binary label: `0` = legitimate, `1` = fraud. Excluded from prediction inputs. |

**Privacy rule:** do not append customer names, card numbers, account IDs, contact details or other personal identifiers to this table. The training and prediction scripts use a fixed allowlist and do not require identity fields.
