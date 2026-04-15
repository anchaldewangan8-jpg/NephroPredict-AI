from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from utils.data_preprocessing import (
    CKD_FEATURE_HELP,
    CKD_FEATURE_LABELS,
    CKD_NUMERIC_FEATURES,
    build_ckd_preprocessor,
    build_class_profiles,
    build_feature_defaults,
    load_ckd_dataset,
)

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None


def _ckd_model_candidates(random_state: int) -> list[tuple[str, Any, dict[str, list[Any]]]]:
    candidates: list[tuple[str, Any, dict[str, list[Any]]]] = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {
                "model__C": [0.1, 1.0, 5.0],
                "model__solver": ["liblinear", "lbfgs"],
            },
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=random_state, class_weight="balanced"),
            {
                "model__n_estimators": [200, 350],
                "model__max_depth": [None, 6, 10],
                "model__min_samples_split": [2, 5],
            },
        ),
        (
            "Support Vector Machine",
            SVC(probability=True, class_weight="balanced", random_state=random_state),
            {
                "model__C": [0.5, 1.0, 3.0],
                "model__kernel": ["rbf", "linear"],
                "model__gamma": ["scale", "auto"],
            },
        ),
    ]
    if XGBClassifier is not None:
        candidates.append(
            (
                "XGBoost",
                XGBClassifier(
                    random_state=random_state,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                ),
                {
                    "model__n_estimators": [160, 260],
                    "model__max_depth": [3, 4],
                    "model__learning_rate": [0.03, 0.1],
                    "model__subsample": [0.8, 1.0],
                },
            )
        )
    return candidates


def _evaluate_model(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    predictions = estimator.predict(X_test)
    probabilities = estimator.predict_proba(X_test)[:, 1]
    matrix = confusion_matrix(y_test, predictions)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "confusion_matrix": matrix.tolist(),
    }
    return metrics, probabilities


def _compute_cross_validation(
    estimator: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = []
    for train_idx, valid_idx in cv.split(X, y):
        estimator.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = estimator.predict(X.iloc[valid_idx])
        scores.append(f1_score(y.iloc[valid_idx], predictions, zero_division=0))
    return {
        "cv_f1_mean": round(float(np.mean(scores)), 4),
        "cv_f1_std": round(float(np.std(scores)), 4),
    }


def _compute_feature_importance(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    result = permutation_importance(
        estimator,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        scoring="f1",
    )
    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    importance_df["feature_label"] = importance_df["feature"].map(CKD_FEATURE_LABELS)
    return importance_df.sort_values("importance", ascending=False).reset_index(drop=True)


def _dataset_profile(df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    feature_columns = [column for column in df.columns if column != target_col]
    missing_counts = {column: int(df[column].isna().sum()) for column in feature_columns}
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "feature_count": int(len(feature_columns)),
        "class_balance": {
            "no_ckd": int((df[target_col] == 0).sum()),
            "ckd": int((df[target_col] == 1).sum()),
        },
        "missing_values": missing_counts,
        "missing_total": int(sum(missing_counts.values())),
    }


def train_kidney_models(
    project_root: Path,
    random_state: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    artifact_path = project_root / "models" / "artifacts" / "kidney_artifact.pkl"
    metrics_path = project_root / "models" / "artifacts" / "kidney_metrics.json"
    importance_path = project_root / "models" / "artifacts" / "kidney_feature_importance.csv"

    if artifact_path.exists() and not force:
        with artifact_path.open("rb") as file:
            return pickle.load(file)

    df = load_ckd_dataset(project_root / "data")
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    model_results: list[dict[str, Any]] = []
    best_artifact: dict[str, Any] | None = None

    for model_name, estimator, param_grid in _ckd_model_candidates(random_state):
        preprocessor: ColumnTransformer = build_ckd_preprocessor()
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1",
            n_jobs=-1,
            cv=cv,
            refit=True,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best_estimator = search.best_estimator_
        evaluation, probabilities = _evaluate_model(best_estimator, X_test, y_test)
        evaluation.update(_compute_cross_validation(best_estimator, X, y, random_state))
        evaluation["model_name"] = model_name
        evaluation["best_params"] = search.best_params_
        evaluation["mean_probability"] = round(float(np.mean(probabilities)), 4)
        model_results.append(evaluation)

        candidate_artifact = {
            "model_name": model_name,
            "pipeline": best_estimator,
            "metrics": evaluation,
            "feature_importance": _compute_feature_importance(best_estimator, X_test, y_test),
            "feature_defaults": build_feature_defaults(df, CKD_FEATURE_LABELS, CKD_FEATURE_HELP),
            "feature_profiles": build_class_profiles(df, "target", CKD_FEATURE_LABELS),
        }

        if best_artifact is None or evaluation["f1"] > best_artifact["metrics"]["f1"]:
            best_artifact = candidate_artifact

    assert best_artifact is not None

    kidney_artifact = {
        "artifact_version": "1.0.0",
        "best_model_name": best_artifact["model_name"],
        "pipeline": best_artifact["pipeline"],
        "feature_importance": best_artifact["feature_importance"],
        "feature_defaults": best_artifact["feature_defaults"],
        "feature_profiles": best_artifact["feature_profiles"],
        "feature_labels": CKD_FEATURE_LABELS,
        "feature_help": CKD_FEATURE_HELP,
        "numeric_features": CKD_NUMERIC_FEATURES,
        "categorical_features": [column for column in CKD_FEATURE_LABELS if column not in CKD_NUMERIC_FEATURES],
        "metrics": best_artifact["metrics"],
        "model_comparison": model_results,
        "dataset_profile": _dataset_profile(df, "target"),
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("wb") as file:
        pickle.dump(kidney_artifact, file)

    serializable_metrics = {
        "best_model_name": kidney_artifact["best_model_name"],
        "metrics": kidney_artifact["metrics"],
        "model_comparison": kidney_artifact["model_comparison"],
        "dataset_profile": kidney_artifact["dataset_profile"],
    }
    metrics_path.write_text(json.dumps(serializable_metrics, indent=2), encoding="utf-8")
    kidney_artifact["feature_importance"].to_csv(importance_path, index=False)
    return kidney_artifact


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    artifact = train_kidney_models(root, force=True)
    print(f"Kidney model ready: {artifact['best_model_name']} | F1={artifact['metrics']['f1']}")
