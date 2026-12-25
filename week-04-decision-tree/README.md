# Week 4 – Decision Tree Classification Mini-Lab

## Purpose and limitations

This project compares shallow Decision Tree classifiers on the built-in Wine dataset.
It demonstrates stratified splitting, cross-validation, a small parameter search,
held-out evaluation, classification metrics, boundary checks, and a separate regression
metric example. The Wine dataset is small and comes from a known benchmark; results
may differ on new real-world data. A tree's learned rules are not proof of causation.

## Data provenance

- Classification: `load_wine()` from scikit-learn's built-in datasets; no external download.
- Regression metric demonstration: four self-created numeric actual/predicted values.
- `walkthrough.py`: six self-created illustrative rows. If Sheet 3 contains exact supplied
  walkthrough inputs, replace the illustrative rows with those exact inputs before submission.

## Environment and dependencies

- Python 3.9 or newer recommended
- scikit-learn
- NumPy
- Pandas is included in the suggested environment but is not required by the scripts.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Files

- `decision_tree.py` – main Wine classification experiment.
- `walkthrough.py` – small standalone walkthrough example.
- `test_report.md` – test case descriptions and observed run results.
- `outputs/run_output.txt` – captured output from the main script.
- `outputs/test_cases.json` – machine-readable boundary-test results.

## Correct execution order

Run from this folder:

```bash
python walkthrough.py
python decision_tree.py
```

A successful main run prints depth comparisons, grid-search selection, held-out test
metrics, a labeled confusion matrix, per-class scores, one error explanation (if any),
regression MAE/RMSE, and boundary checks. The output is also saved in `outputs/`.

## Method

1. Load the scikit-learn Wine dataset (178 rows, 13 numeric features, 3 classes).
2. Split using stratification: 60% training, 20% development, 20% held-out test.
3. Compare depths 1, 3 and 5 with five-fold stratified cross-validation on training data.
4. Also compare an unrestricted tree's training and development accuracy.
5. Search `max_depth` and `min_samples_leaf` with five-fold stratified CV on training data.
6. Evaluate the selected configuration on development data, then evaluate once on test data.
7. Print confusion matrix and per-class precision, recall and F1.
8. Calculate MAE and RMSE on a separate small numeric example.

Pipeline settings: no preprocessing is required because all Wine features are numeric and
Decision Trees do not require feature scaling. Random state is fixed at 42 for repeatability.

## Why the test set is not used for tuning

The test set is kept separate until model selection is complete. If we repeatedly choose
parameters based on test scores, information from the test set leaks into model selection.
The final score would then be an optimistic estimate rather than an independent check.
Use training cross-validation and development results for choices; reserve test data for
the final evaluation.

## Key observations to record

Use the actual values in `outputs/run_output.txt`, not hypothetical values. Compare:
- whether the unrestricted tree has a larger training/development gap;
- whether a shallow depth performs differently from deeper trees;
- which classes the final model confuses, if any.

## Reproducibility

The random state is fixed. Small numerical or library-version differences may still occur.
Record your Python and scikit-learn versions when submitting if your instructor requests them.
