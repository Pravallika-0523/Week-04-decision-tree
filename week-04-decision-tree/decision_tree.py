"""
Week 4 Mini-Lab: Decision Tree Classification
Dataset: scikit-learn built-in Wine dataset
Split: stratified 60% train / 20% development / 20% test
"""

from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    f1_score, mean_absolute_error, mean_squared_error
)

RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    # 1. Load the built-in dataset.
    wine = load_wine()
    X, y = wine.data, wine.target
    class_names = wine.target_names

    # 2. Stratified split: 20% test, then 25% of remaining data for development.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_dev, y_train, y_dev = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp
    )

    lines = []
    lines.append("WEEK 4 - DECISION TREE CLASSIFICATION")
    lines.append("=" * 48)
    lines.append(f"Dataset shape: {X.shape[0]} rows, {X.shape[1]} features")
    lines.append(f"Class names: {', '.join(class_names)}")
    lines.append(
        f"Split sizes: train={len(y_train)}, development={len(y_dev)}, test={len(y_test)}"
    )
    lines.append("Split proportions: 60% train / 20% development / 20% test")
    lines.append("Random state: 42; stratify=y used for both splits")
    lines.append("")

    # 3. Compare depths 1, 3, 5 with stratified CV on training folds.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lines.append("DEPTH COMPARISON (5-fold stratified CV on training data)")
    depth_results = {}
    for depth in [1, 3, 5]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train, y_train)
        train_score = accuracy_score(y_train, model.predict(X_train))
        dev_score = accuracy_score(y_dev, model.predict(X_dev))
        depth_results[depth] = {
            "cv_mean": float(scores.mean()),
            "cv_std": float(scores.std()),
            "train_accuracy": float(train_score),
            "development_accuracy": float(dev_score),
        }
        lines.append(
            f"Depth {depth}: CV accuracy={scores.mean():.3f} (+/- {scores.std():.3f}), "
            f"train={train_score:.3f}, development={dev_score:.3f}"
        )

    # Include an unrestricted tree as a comparison.
    unrestricted = DecisionTreeClassifier(random_state=RANDOM_STATE)
    unrestricted.fit(X_train, y_train)
    unrestricted_train = accuracy_score(y_train, unrestricted.predict(X_train))
    unrestricted_dev = accuracy_score(y_dev, unrestricted.predict(X_dev))
    lines.append(
        f"Unrestricted: train={unrestricted_train:.3f}, "
        f"development={unrestricted_dev:.3f}"
    )
    lines.append("")

    # 4. Tune only on the training portion using development folds (CV folds).
    # The held-out test set is not used for selection.
    param_grid = {
        "max_depth": [1, 2, 3, 4, 5, None],
        "min_samples_leaf": [1, 2, 4],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=None,
        refit=True,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    dev_pred = best_model.predict(X_dev)
    dev_macro_f1 = f1_score(y_dev, dev_pred, average="macro")
    lines.append("GRID SEARCH (5-fold stratified validation folds)")
    lines.append(f"Candidates evaluated: {len(grid.cv_results_['params'])}")
    lines.append(f"Selected parameters: {grid.best_params_}")
    lines.append(f"Best CV macro F1: {grid.best_score_:.3f}")
    lines.append(f"Selected model development accuracy: {accuracy_score(y_dev, dev_pred):.3f}")
    lines.append(f"Selected model development macro F1: {dev_macro_f1:.3f}")
    lines.append("")

    # 5. Final evaluation exactly once on held-out test set.
    test_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])
    test_macro_f1 = f1_score(y_test, test_pred, average="macro")
    lines.append("HELD-OUT TEST RESULTS")
    lines.append(f"Test accuracy: {accuracy_score(y_test, test_pred):.3f}")
    lines.append(f"Test macro F1: {test_macro_f1:.3f}")
    lines.append("Confusion matrix (rows=actual, columns=predicted):")
    lines.append("                 " + "  ".join(f"{name:>10}" for name in class_names))
    for name, row in zip(class_names, cm):
        lines.append(f"{name:>15}  " + "  ".join(f"{value:10d}" for value in row))
    lines.append("")
    lines.append("Per-class precision, recall and F1:")
    lines.append(classification_report(
        y_test, test_pred, labels=[0, 1, 2], target_names=class_names, zero_division=0
    ))

    # 6. Explain one actual misclassification if one exists.
    mistakes = np.flatnonzero(test_pred != y_test)
    if len(mistakes):
        i = int(mistakes[0])
        lines.append("ONE CLASSIFICATION ERROR")
        lines.append(
            f"Test row index {i}: actual={class_names[y_test[i]]}, "
            f"predicted={class_names[test_pred[i]]}."
        )
        lines.append(
            "This means the selected tree assigned this sample to a different wine class. "
            "The classes have overlapping feature patterns, and a small tree uses only a "
            "limited number of threshold rules, so some samples can fall on the wrong side "
            "of a learned split."
        )
    else:
        lines.append("ONE CLASSIFICATION ERROR")
        lines.append(
            "No test mistakes occurred in this run. This does not prove the model is perfect; "
            "it only describes this small held-out sample."
        )

    # 7. Separate small numeric regression example.
    actual = np.array([3.0, 5.0, 2.0, 7.0])
    predicted = np.array([2.5, 5.5, 2.0, 6.0])
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    lines.append("")
    lines.append("SEPARATE REGRESSION METRICS EXAMPLE")
    lines.append(f"Actual values: {actual.tolist()}")
    lines.append(f"Predicted values: {predicted.tolist()}")
    lines.append(f"MAE: {mae:.3f}")
    lines.append(f"RMSE: {rmse:.3f}")

    # 8. Boundary checks for a small input-validation helper.
    def validate_features(values):
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            raise ValueError("Input must contain at least one feature.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input must contain only finite numbers.")
        return arr

    lines.append("")
    lines.append("BOUNDARY CHECKS")
    boundary_results = []
    cases = [
        ("B01", [1.0, 2.0], "accept finite numeric values"),
        ("B02", [], "raise ValueError for empty input"),
        ("B03", [0.0], "accept a single zero value"),
        ("B04", [-1.0, 2.0], "accept finite negative values"),
        ("B05", [2.0, 2.0], "accept duplicate values"),
    ]
    for case_id, values, expected in cases:
        try:
            validate_features(values)
            actual_result = "accepted"
            passed = expected.startswith("accept")
        except ValueError as exc:
            actual_result = f"ValueError: {exc}"
            passed = expected.startswith("raise")
        boundary_results.append({
            "case_id": case_id, "input": values, "expected": expected,
            "actual": actual_result, "result": "PASS" if passed else "FAIL"
        })
        lines.append(
            f"{case_id}: input={values}; expected={expected}; "
            f"actual={actual_result}; result={'PASS' if passed else 'FAIL'}"
        )

    # Exact arithmetic checks: confusion matrix total and manually checkable MAE.
    assert int(cm.sum()) == len(y_test), "Confusion matrix total must equal test sample count."
    assert abs(mae - 0.5) < 1e-12, "Regression MAE does not match the manual result."
    assert all(item["result"] == "PASS" for item in boundary_results)

    output_text = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "run_output.txt").write_text(output_text, encoding="utf-8")
    (OUTPUT_DIR / "test_cases.json").write_text(
        json.dumps(boundary_results, indent=2), encoding="utf-8"
    )
    print(output_text)
    print(f"Saved output to: {OUTPUT_DIR / 'run_output.txt'}")


if __name__ == "__main__":
    main()
