
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from preprocess import (
    load_dataset,
    build_preprocessor,
    split_dataset
)


RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


def train_models():

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("TELECOM CUSTOMER CHURN - MODEL TRAINING")
    print("=" * 65)

    X, y = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        )
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []
    best_model_name = None
    best_pipeline = None
    best_score = -1.0

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise"
        )

        result = {
            "model": name,
            "accuracy": float(scores["test_accuracy"].mean()),
            "precision": float(scores["test_precision"].mean()),
            "recall": float(scores["test_recall"].mean()),
            "f1": float(scores["test_f1"].mean()),
            "roc_auc": float(scores["test_roc_auc"].mean()),
            "roc_auc_std": float(scores["test_roc_auc"].std())
        }

        results.append(result)

        print(f"CV Accuracy: {result['accuracy']:.4f}")
        print(f"CV Precision: {result['precision']:.4f}")
        print(f"CV Recall: {result['recall']:.4f}")
        print(f"CV F1-score: {result['f1']:.4f}")
        print(f"CV ROC-AUC: {result['roc_auc']:.4f}")

        if result["roc_auc"] > best_score:
            best_score = result["roc_auc"]
            best_model_name = name
            best_pipeline = pipeline

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "roc_auc",
        ascending=False
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON - CROSS VALIDATION")
    print("=" * 65)

    print(comparison.to_string(index=False))

    comparison.to_csv(
        ARTIFACT_DIR / "model_comparison.csv",
        index=False
    )

    print(f"\nSelected model: {best_model_name}")

    best_pipeline.fit(X_train, y_train)

    predictions = best_pipeline.predict(X_test)
    probabilities = best_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "model_name": best_model_name,
        "selection_metric": "roc_auc",
        "cv_roc_auc": float(best_score),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "training_records": len(X_train),
        "testing_records": len(X_test)
    }

    print("\n" + "=" * 65)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 65)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]:
        print(f"{metric}: {metrics[metric]:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    joblib.dump(
        best_pipeline,
        ARTIFACT_DIR / "model.joblib"
    )

    with open(
        ARTIFACT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved artifacts:")
    print("artifacts/model.joblib")
    print("artifacts/metrics.json")
    print("artifacts/model_comparison.csv")

    print("\n" + "=" * 65)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    train_models()
