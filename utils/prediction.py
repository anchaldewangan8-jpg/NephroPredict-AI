from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.bootstrap import ensure_project_ready
from utils.data_preprocessing import SECONDARY_DISEASE_CONFIG

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RISK_PHRASES = {
    "age": {"high": "advanced age", "low": "younger age profile"},
    "bp": {"high": "high blood pressure", "low": "controlled blood pressure"},
    "sg": {"high": "strong urine concentration", "low": "low specific gravity"},
    "al": {"high": "elevated urine albumin", "low": "limited urine albumin"},
    "su": {"high": "higher urine sugar", "low": "lower urine sugar"},
    "bgr": {"high": "high blood glucose", "low": "stable blood glucose"},
    "bu": {"high": "high blood urea", "low": "steady blood urea"},
    "sc": {"high": "high serum creatinine", "low": "healthy creatinine"},
    "sod": {"high": "higher sodium", "low": "low sodium"},
    "pot": {"high": "higher potassium", "low": "stable potassium"},
    "hemo": {"high": "healthy hemoglobin", "low": "low hemoglobin"},
    "pcv": {"high": "healthy packed cell volume", "low": "low packed cell volume"},
    "wc": {"high": "elevated white cell count", "low": "stable white cell count"},
    "rc": {"high": "healthy red cell count", "low": "low red cell count"},
    "rbc": {"abnormal": "abnormal red blood cells", "normal": "normal red blood cells"},
    "pc": {"abnormal": "abnormal pus cells", "normal": "normal pus cells"},
    "pcc": {"present": "pus cell clumps present", "notpresent": "no pus cell clumps"},
    "ba": {"present": "bacteria present in urine", "notpresent": "no bacteria detected"},
    "htn": {"yes": "hypertension history", "no": "no hypertension history"},
    "dm": {"yes": "diabetes history", "no": "no diabetes history"},
    "cad": {"yes": "coronary artery disease history", "no": "no coronary artery disease history"},
    "appet": {"poor": "poor appetite", "good": "good appetite"},
    "pe": {"yes": "pedal edema", "no": "no pedal edema"},
    "ane": {"yes": "anemia", "no": "no anemia"},
}


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


def load_project_assets(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    project_root = Path(project_root)
    ensure_project_ready(project_root)
    kidney_artifact = _load_pickle(project_root / "models" / "artifacts" / "kidney_artifact.pkl")
    secondary_artifact = _load_pickle(project_root / "models" / "artifacts" / "secondary_artifact.pkl")
    return {"kidney": kidney_artifact, "secondary": secondary_artifact}


def _risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "High"
    if probability >= 0.45:
        return "Medium"
    return "Low"


def _confidence(prediction: int, probability: float) -> float:
    return round(float(probability if prediction == 1 else (1.0 - probability)) * 100.0, 1)


def _numeric_contribution(value: float, profile: dict[str, Any]) -> float:
    disease_delta = profile["disease_median"] - profile["healthy_median"]
    if abs(disease_delta) < 1e-6:
        return 0.0
    return float((value - profile["healthy_median"]) / disease_delta)


def _categorical_contribution(value: str, profile: dict[str, Any]) -> float:
    if value == profile["disease_mode"] and value != profile["healthy_mode"]:
        return 1.0
    if value == profile["healthy_mode"] and value != profile["disease_mode"]:
        return -1.0
    return 0.0


def _feature_phrase(feature: str, value: Any, direction: str) -> str:
    template = RISK_PHRASES.get(feature, {})
    if direction in template:
        return template[direction]
    if isinstance(value, str) and value in template:
        return template[value]
    return feature.replace("_", " ")


def _top_contributors(
    record: dict[str, Any],
    feature_profiles: dict[str, Any],
    feature_importance: pd.DataFrame,
    predicted_positive: bool,
    feature_labels: dict[str, str],
) -> list[dict[str, Any]]:
    contributors: list[dict[str, Any]] = []
    ranked = feature_importance.sort_values("importance", ascending=False).head(10)

    for _, row in ranked.iterrows():
        feature = row["feature"]
        value = record.get(feature)
        if value is None or pd.isna(value):
            continue
        profile = feature_profiles[feature]
        if profile["type"] == "numeric":
            signed_score = _numeric_contribution(float(value), profile)
            disease_direction = "high" if profile["disease_median"] >= profile["healthy_median"] else "low"
            protective_direction = "low" if disease_direction == "high" else "high"
            phrase = _feature_phrase(feature, value, disease_direction if signed_score >= 0 else protective_direction)
        else:
            signed_score = _categorical_contribution(str(value), profile)
            phrase = _feature_phrase(feature, value, str(value))

        weighted_score = float(row["importance"]) * signed_score
        if predicted_positive and weighted_score <= 0:
            continue
        if not predicted_positive and weighted_score >= 0:
            continue
        contributors.append(
            {
                "feature": feature,
                "feature_label": feature_labels.get(feature, feature.replace("_", " ").title()),
                "importance": round(float(row["importance"]), 4),
                "effect": round(abs(weighted_score), 4),
                "value": value,
                "direction": "Increased risk" if weighted_score > 0 else "Lowered risk",
                "phrase": phrase,
            }
        )

    contributors.sort(key=lambda item: item["effect"], reverse=True)
    return contributors[:3]


def _summary_sentence(contributors: list[dict[str, Any]], predicted_positive: bool) -> str:
    if not contributors:
        return (
            "The model leaned on the overall feature pattern rather than one dominant driver."
            if predicted_positive
            else "Most feature values stayed closer to the lower-risk profile."
        )
    phrases = ", ".join(contributor["phrase"] for contributor in contributors[:-1])
    if len(contributors) > 1:
        phrases = f"{phrases}, and {contributors[-1]['phrase']}" if phrases else contributors[-1]["phrase"]
    else:
        phrases = contributors[0]["phrase"]
    if predicted_positive:
        return f"{phrases.capitalize()} increased the predicted CKD risk."
    return f"{phrases.capitalize()} helped keep the predicted CKD risk lower."


def predict_kidney(input_payload: dict[str, Any], kidney_artifact: dict[str, Any]) -> dict[str, Any]:
    record = pd.DataFrame([input_payload])
    probability = float(kidney_artifact["pipeline"].predict_proba(record)[0, 1])
    prediction = int(probability >= 0.5)
    contributors = _top_contributors(
        input_payload,
        kidney_artifact["feature_profiles"],
        kidney_artifact["feature_importance"],
        predicted_positive=bool(prediction),
        feature_labels=kidney_artifact["feature_labels"],
    )
    return {
        "prediction": prediction,
        "label": "CKD Detected" if prediction else "No CKD Detected",
        "risk_level": _risk_level(probability),
        "probability": round(probability, 4),
        "confidence": _confidence(prediction, probability),
        "contributors": contributors,
        "explanation": _summary_sentence(contributors, bool(prediction)),
    }


def predict_secondary(
    disease_key: str,
    input_payload: dict[str, Any],
    secondary_artifact: dict[str, Any],
) -> dict[str, Any]:
    disease_bundle = secondary_artifact["diseases"][disease_key]
    record = pd.DataFrame([input_payload])
    probability = float(disease_bundle["pipeline"].predict_proba(record)[0, 1])
    prediction = int(probability >= 0.5)
    contributors = _top_contributors(
        input_payload,
        disease_bundle["feature_profiles"],
        disease_bundle["feature_importance"],
        predicted_positive=bool(prediction),
        feature_labels=disease_bundle["feature_labels"],
    )
    return {
        "prediction": prediction,
        "label": disease_bundle["target_name"] if prediction else disease_bundle["negative_name"],
        "risk_level": _risk_level(probability),
        "probability": round(probability, 4),
        "confidence": _confidence(prediction, probability),
        "contributors": contributors,
        "explanation": (
            f"Top drivers: {', '.join(item['phrase'] for item in contributors)}."
            if contributors
            else "The model prediction is driven by the combined feature pattern."
        ),
    }


def batch_predict(
    disease_key: str,
    dataframe: pd.DataFrame,
    assets: dict[str, Any],
) -> pd.DataFrame:
    if disease_key == "kidney":
        bundle = assets["kidney"]
        expected_features = list(bundle["feature_labels"].keys())
        frame = dataframe.copy()
        frame = frame[expected_features]
        probabilities = bundle["pipeline"].predict_proba(frame)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        frame["prediction"] = np.where(predictions == 1, "CKD Detected", "No CKD Detected")
        frame["risk_level"] = [ _risk_level(probability) for probability in probabilities ]
        frame["confidence_score"] = [ _confidence(prediction, probability) for prediction, probability in zip(predictions, probabilities) ]
        frame["probability"] = np.round(probabilities, 4)
        return frame

    disease_bundle = assets["secondary"]["diseases"][disease_key]
    expected_features = list(disease_bundle["feature_labels"].keys())
    frame = dataframe.copy()
    frame = frame[expected_features]
    probabilities = disease_bundle["pipeline"].predict_proba(frame)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    frame["prediction"] = np.where(predictions == 1, disease_bundle["target_name"], disease_bundle["negative_name"])
    frame["risk_level"] = [_risk_level(probability) for probability in probabilities]
    frame["confidence_score"] = [_confidence(prediction, probability) for prediction, probability in zip(predictions, probabilities)]
    frame["probability"] = np.round(probabilities, 4)
    return frame


def expected_columns(disease_key: str, assets: dict[str, Any]) -> list[str]:
    if disease_key == "kidney":
        return list(assets["kidney"]["feature_labels"].keys())
    return list(assets["secondary"]["diseases"][disease_key]["feature_labels"].keys())


def disease_catalog() -> dict[str, dict[str, str]]:
    catalog = {
        "kidney": {
            "display_name": "Kidney Disease",
            "target_name": "CKD Detected",
            "negative_name": "No CKD Detected",
        }
    }
    for key, value in SECONDARY_DISEASE_CONFIG.items():
        catalog[key] = {
            "display_name": value["display_name"],
            "target_name": value["target_name"],
            "negative_name": value["negative_name"],
        }
    return catalog
