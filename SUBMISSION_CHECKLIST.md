# Submission checklist

- [x] Original task workbook analyzed (284,807 rows; 31 columns).
- [x] Exact duplicate rows reviewed and deduplicated before splitting.
- [x] Stratified development, validation and test workflow implemented.
- [x] Candidate models compared using validation PR-AUC.
- [x] Classification threshold selected on validation F1.
- [x] Final held-out test metrics and plots generated.
- [x] Original 7-slide VOIS project template filled while retaining its layout and artwork.
- [x] Informative README, notebook, source scripts and requirements included.
- [x] Privacy notes and `.gitignore` added.
- [x] Raw source workbook excluded from the ZIP and repository package.

Before a public GitHub push, check `git status --short` and `git check-ignore -v data/creditcard.xlsx`.
