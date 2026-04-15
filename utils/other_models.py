from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from utils.data_preprocessing import (
    SECONDARY_DISEASE_CONFIG,
    build_class_profiles,
    build_feature_defaults,
    build_generic_preprocessor,
    ensure_secondary_datasets,
    load_secondary_dataset,
)


def _secondary_candidates(random_state: int) -> list[tuple[str, Any]]:
    return [
        ("Logistic Regression", LogisticRegression(max_iter=2500, class_weight="balanced")),
        ("Random Forest", RandomForestClassifier(n_estimators=220, random_state=random_state, class_weight="balanced")),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=random_state)),
    ]


def _evaluate_secondary_model(
    estimator: Pipeline,
    X_reference: pd.DataFrame,
    y_reference: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int,
) -> dict[str, Any]:
    predictions = estimator.predict(X_test)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(estimator, X_reference, y_reference, cv=cv, scoring="f1")
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
        "cv_f1_std": round(float(np.std(cv_scores)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }


def train_secondary_models(
    project_root: Path,
    random_state: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    artifact_path = project_root / "models" / "artifacts" / "secondary_artifact.pkl"
    metrics_path = project_root / "models" / "artifacts" / "secondary_metrics.json"

    if artifact_path.exists() and not force:
        with artifact_path.open("rb") as file:
            return pickle.load(file)

    ensure_secondary_datasets(project_root / "data")
    disease_artifacts: dict[str, Any] = {}
    benchmark_rows: list[dict[str, Any]] = []

    for disease_key, config in SECONDARY_DISEASE_CONFIG.items():
        df = load_secondary_dataset(disease_key, project_root / "data")
        X = df.drop(columns=["target"])
        y = df["target"]
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=random_state,
        )

        best_bundle: dict[str, Any] | None = None
        for model_name, estimator in _secondary_candidates(random_state):
            preprocessor, numeric_features, categorical_features = build_generic_preprocessor(X_train)
            pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            metrics = _evaluate_secondary_model(pipeline, X, y, X_test, y_test, random_state)
            metrics["model_name"] = model_name
            benchmark_rows.append({"disease": disease_key, **metrics})

            importance = permutation_importance(
                pipeline,
                X_test,
                y_test,
                n_repeats=12,
                random_state=random_state,
                scoring="f1",
            )
            importance_df = pd.DataFrame(
                {
                    "feature": X.columns,
                    "importance": importance.importances_mean,
                    "importance_std": importance.importances_std,
                }
            )
            importance_df["feature_label"] = importance_df["feature"].map(config["feature_labels"])
            importance_df = importance_df.sort_values("importance", ascending=False).reset_index(drop=True)

            candidate = {
                "model_name": model_name,
                "pipeline": pipeline,
                "metrics": metrics,
                "feature_importance": importance_df,
                "feature_defaults": build_feature_defaults(df, config["feature_labels"]),
                "feature_profiles": build_class_profiles(df, "target", config["feature_labels"]),
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
            }
            if best_bundle is None or metrics["f1"] > best_bundle["metrics"]["f1"]:
                best_bundle = candidate

        assert best_bundle is not None
        disease_artifacts[disease_key] = {
            "display_name": config["display_name"],
            "source": config["source"],
            "target_name": config["target_name"],
            "negative_name": config["negative_name"],
            "feature_labels": config["feature_labels"],
            **best_bundle,
        }
        best_bundle["feature_importance"].to_csv(
            project_root / "models" / "artifacts" / f"{disease_key}_feature_importance.csv",
            index=False,
        )

    secondary_artifact = {
        "artifact_version": "1.0.0",
        "diseases": disease_artifacts,
        "benchmark_table": benchmark_rows,
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("wb") as file:
        pickle.dump(secondary_artifact, file)

    metrics_path.write_text(json.dumps(benchmark_rows, indent=2), encoding="utf-8")
    return secondary_artifact


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    artifact = train_secondary_models(root, force=True)
    print(f"Secondary models ready: {', '.join(sorted(artifact['diseases'].keys()))}")
