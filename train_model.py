"""Train and evaluate the three-score student performance classifier."""
from pathlib import Path
import hashlib
import json
import pickle

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from schema import CLASSES, FEATURES, TARGET

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "StudentsPerformance.csv"
MODEL = ROOT / "model" / "student_performance_model.pkl"
METRICS = ROOT / "model" / "metrics.json"
SEED = 42


def main():
    # Load the original assignment dataset; use ONLY the three test scores.
    df = pd.read_csv(DATA)
    original_rows = len(df)
    # Clean missing or invalid scores and reject any unexpected target labels.
    scores = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = scores.notna().all(axis=1) & scores.ge(0).all(axis=1) & scores.le(100).all(axis=1)
    valid &= scores.mod(1).eq(0).all(axis=1) & df[TARGET].isin(CLASSES)
    X = scores.loc[valid].astype(int).reset_index(drop=True)
    y = df.loc[valid, TARGET].reset_index(drop=True)
    if set(y.unique()) != set(CLASSES):
        raise ValueError("Dataset must contain all five expected groups.")

    # Keep identical score triples together so the exact same inputs cannot
    # appear on both sides of any training/validation or training/test split.
    groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(X, y, groups))
    assert not (set(groups[train]) & set(groups[test]))
    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]

    # Scale only within each training fold for distance-based/linear models.
    candidates = {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", random_state=SEED)),
        "KNN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, random_state=SEED, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=SEED, n_estimators=75, max_depth=2),
    }
    baseline_name = "Majority-class baseline"
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, estimator in candidates.items():
        result = cross_validate(
            estimator, X_train, y_train, groups=groups[train], cv=cv,
            scoring=["accuracy", "balanced_accuracy"], n_jobs=1, error_score="raise")
        cv_results[name] = {
            "mean_accuracy": round(float(result["test_accuracy"].mean()), 8),
            "std_accuracy": round(float(result["test_accuracy"].std()), 8),
            "mean_balanced_accuracy": round(float(result["test_balanced_accuracy"].mean()), 8),
        }
        print(f"{name}: CV accuracy {cv_results[name]['mean_accuracy']:.2%}")

    # Select by CV accuracy only; the holdout is not used for model selection.
    selected = max(
        (name for name in candidates if name != baseline_name),
        key=lambda name: cv_results[name]["mean_accuracy"])
    model = candidates[selected].fit(X_train, y_train)
    prediction = model.predict(X_test)
    baseline = candidates[baseline_name].fit(X_train, y_train)
    baseline_prediction = baseline.predict(X_test)
    matrix = confusion_matrix(y_test, prediction, labels=CLASSES)
    metrics = {
        "source_file": DATA.name,
        "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "original_rows": original_rows,
        "usable_rows": len(X),
        "removed_rows": original_rows - len(X),
        "features": FEATURES,
        "target": TARGET,
        "labels": CLASSES,
        "class_counts": {label: int((y == label).sum()) for label in CLASSES},
        "duplicate_score_triples_after_first": int(X.duplicated().sum()),
        "random_state": SEED,
        "train_rows": len(train),
        "test_rows": len(test),
        "split": "First fold of five-fold StratifiedGroupKFold; groups are identical score triples",
        "cross_validation_folds": 5,
        "cross_validation": cv_results,
        "selected_model": selected,
        "test_accuracy": float(accuracy_score(y_test, prediction)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
        "baseline_test_accuracy": float(accuracy_score(y_test, baseline_prediction)),
        "baseline_test_balanced_accuracy": float(balanced_accuracy_score(y_test, baseline_prediction)),
        "confusion_matrix": matrix.tolist(),
        "example_predictions": [
            {"scores": row, "label": str(model.predict(pd.DataFrame([row], columns=FEATURES))[0])}
            for row in [[70, 75, 80], [95, 95, 95], [45, 50, 55]]
        ],
    }
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    # The saved pipeline includes its fitted scaler.
    with MODEL.open("wb") as file:
        pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Selected: {selected}")
    print(f"Holdout accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Majority baseline: {metrics['baseline_test_accuracy']:.2%}")
    print("Confusion matrix (actual rows, predicted columns; A–E):")
    print(matrix)
    print(f"Saved {MODEL.name} and {METRICS.name}")


if __name__ == "__main__":
    main()
