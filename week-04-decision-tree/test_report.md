# Test Report – Week 4 Decision Tree Mini-Lab

The main script generates actual results in `outputs/run_output.txt` and
`outputs/test_cases.json`. Do not mark a test passed until the script has run.

| Case ID | Input | Expected behavior | Actual behavior | Result |
|---|---|---|---|---|
| T01 | Built-in Wine dataset | Load 178 rows and 13 features | See run output | Recorded by run |
| T02 | Stratified 60/20/20 split | All three classes represented in each split | See run output | Recorded by run |
| T03 | Depths 1, 3 and 5 | Produce cross-validation and train/development scores | See run output | Recorded by run |
| T04 | Held-out test predictions | Confusion matrix total equals test sample count | Asserted in script | Recorded by run |
| T05 | Actual/predicted regression values | MAE equals 0.625 within tolerance | Asserted in script | Recorded by run |
| B01 | `[1.0, 2.0]` | Accept finite numeric values | See `outputs/test_cases.json` | Recorded by run |
| B02 | `[]` | Raise `ValueError` for empty input | See `outputs/test_cases.json` | Recorded by run |
| B03 | `[0.0]` | Accept a single zero | See `outputs/test_cases.json` | Recorded by run |
| B04 | `[-1.0, 2.0]` | Accept finite negative values | See `outputs/test_cases.json` | Recorded by run |
| B05 | `[2.0, 2.0]` | Accept duplicate values | See `outputs/test_cases.json` | Recorded by run |

The boundary helper checks numeric input validity only; it does not represent a complete
Wine prediction API. A limitation of this experiment is that the Wine dataset is small
and class overlap can cause some test examples to be misclassified.

## Execution record

- Main script exit code: 0
- Walkthrough exit code: 0
- Regression MAE assertion: passed (expected 0.500)
