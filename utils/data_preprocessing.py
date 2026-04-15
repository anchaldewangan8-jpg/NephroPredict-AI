from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_KIDNEY_SOURCE = Path.home() / "Downloads" / "kidney_disease.sav.txt"

# Chronic Kidney Disease dataset columns from the common UCI schema:
# age  -> patient age in years
# bp   -> blood pressure (mm/Hg)
# sg   -> specific gravity
# al   -> albumin level in urine
# su   -> sugar level in urine
# rbc  -> red blood cells status
# pc   -> pus cell status
# pcc  -> pus cell clumps presence
# ba   -> bacteria presence
# bgr  -> blood glucose random
# bu   -> blood urea
# sc   -> serum creatinine
# sod  -> sodium
# pot  -> potassium
# hemo -> hemoglobin
# pcv  -> packed cell volume
# wc   -> white blood cell count
# rc   -> red blood cell count
# htn  -> hypertension history
# dm   -> diabetes mellitus history
# cad  -> coronary artery disease history
# appet-> appetite quality
# pe   -> pedal edema
# ane  -> anemia

CKD_FEATURE_LABELS = {
    "age": "Age",
    "bp": "Blood Pressure",
    "sg": "Specific Gravity",
    "al": "Albumin",
    "su": "Sugar",
    "rbc": "Red Blood Cells",
    "pc": "Pus Cell",
    "pcc": "Pus Cell Clumps",
    "ba": "Bacteria",
    "bgr": "Blood Glucose Random",
    "bu": "Blood Urea",
    "sc": "Serum Creatinine",
    "sod": "Sodium",
    "pot": "Potassium",
    "hemo": "Hemoglobin",
    "pcv": "Packed Cell Volume",
    "wc": "White Blood Cell Count",
    "rc": "Red Blood Cell Count",
    "htn": "Hypertension",
    "dm": "Diabetes Mellitus",
    "cad": "Coronary Artery Disease",
    "appet": "Appetite",
    "pe": "Pedal Edema",
    "ane": "Anemia",
}

CKD_FEATURE_HELP = {
    "age": "Age of the patient in years.",
    "bp": "Diastolic blood pressure estimate in mm/Hg.",
    "sg": "Urine specific gravity; lower values can indicate impaired concentration.",
    "al": "Albumin level in urine from 0 to 5.",
    "su": "Urine sugar level from 0 to 5.",
    "rbc": "Red blood cell status from urinalysis.",
    "pc": "Pus cell status from urinalysis.",
    "pcc": "Presence of pus cell clumps.",
    "ba": "Presence of bacteria in urine.",
    "bgr": "Random blood glucose reading in mg/dL.",
    "bu": "Blood urea level in mg/dL.",
    "sc": "Serum creatinine level in mg/dL.",
    "sod": "Serum sodium in mEq/L.",
    "pot": "Serum potassium in mEq/L.",
    "hemo": "Hemoglobin concentration in g/dL.",
    "pcv": "Packed cell volume percentage.",
    "wc": "White blood cell count per cubic millimeter.",
    "rc": "Red blood cell count in millions/cmm.",
    "htn": "Known history of hypertension.",
    "dm": "Known history of diabetes mellitus.",
    "cad": "Known history of coronary artery disease.",
    "appet": "Overall appetite reported by the patient.",
    "pe": "Pedal edema present or not.",
    "ane": "Anemia present or not.",
}

CKD_NUMERIC_FEATURES = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wc",
    "rc",
]

CKD_CATEGORICAL_FEATURES = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]

SECONDARY_DISEASE_CONFIG = {
    "diabetes": {
        "display_name": "Diabetes",
        "filename": "diabetes.csv",
        "source": "Schema-aligned offline dataset",
        "target_name": "Diabetes Risk",
        "negative_name": "Lower Risk",
        "feature_labels": {
            "pregnancies": "Pregnancies",
            "glucose": "Glucose",
            "blood_pressure": "Blood Pressure",
            "skin_thickness": "Skin Thickness",
            "insulin": "Insulin",
            "bmi": "BMI",
            "diabetes_pedigree": "Diabetes Pedigree",
            "age": "Age",
        },
    },
    "heart": {
        "display_name": "Heart Disease",
        "filename": "heart.csv",
        "source": "Schema-aligned offline dataset",
        "target_name": "Heart Disease Risk",
        "negative_name": "Lower Risk",
        "feature_labels": {
            "age": "Age",
            "sex": "Sex",
            "chest_pain_type": "Chest Pain Type",
            "resting_bp": "Resting Blood Pressure",
            "cholesterol": "Cholesterol",
            "fasting_blood_sugar": "Fasting Blood Sugar",
            "rest_ecg": "Rest ECG",
            "max_heart_rate": "Max Heart Rate",
            "exercise_angina": "Exercise Angina",
            "oldpeak": "Oldpeak",
            "st_slope": "ST Slope",
            "major_vessels": "Major Vessels",
            "thal": "Thalassemia",
        },
    },
    "liver": {
        "display_name": "Liver Disease",
        "filename": "liver.csv",
        "source": "Schema-aligned offline dataset",
        "target_name": "Liver Disease Risk",
        "negative_name": "Lower Risk",
        "feature_labels": {
            "age": "Age",
            "gender": "Gender",
            "total_bilirubin": "Total Bilirubin",
            "direct_bilirubin": "Direct Bilirubin",
            "alkaline_phosphotase": "Alkaline Phosphotase",
            "alt": "ALT",
            "ast": "AST",
            "total_proteins": "Total Proteins",
            "albumin": "Albumin",
            "ag_ratio": "A/G Ratio",
        },
    },
    "breast_cancer": {
        "display_name": "Breast Cancer",
        "filename": "breast_cancer.csv",
        "source": "scikit-learn breast cancer benchmark",
        "target_name": "Malignancy Risk",
        "negative_name": "Likely Benign",
        "feature_labels": {
            "mean_radius": "Mean Radius",
            "mean_texture": "Mean Texture",
            "mean_perimeter": "Mean Perimeter",
            "mean_area": "Mean Area",
            "mean_smoothness": "Mean Smoothness",
            "mean_compactness": "Mean Compactness",
            "mean_concavity": "Mean Concavity",
            "mean_concave_points": "Mean Concave Points",
            "mean_symmetry": "Mean Symmetry",
            "mean_fractal_dimension": "Mean Fractal Dimension",
        },
    },
    "parkinsons": {
        "display_name": "Parkinson's",
        "filename": "parkinsons.csv",
        "source": "Schema-aligned offline dataset",
        "target_name": "Parkinson's Risk",
        "negative_name": "Lower Risk",
        "feature_labels": {
            "fo_hz": "MDVP Fo (Hz)",
            "fhi_hz": "MDVP Fhi (Hz)",
            "flo_hz": "MDVP Flo (Hz)",
            "jitter_percent": "Jitter (%)",
            "shimmer_db": "Shimmer (dB)",
            "nhr": "NHR",
            "hnr": "HNR",
            "rpde": "RPDE",
            "dfa": "DFA",
            "spread1": "Spread1",
            "spread2": "Spread2",
            "d2": "D2",
            "ppe": "PPE",
        },
    },
}


class IQRClipper(BaseEstimator, TransformerMixin):
    """Winsorize numeric values using the training-set IQR bounds."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor
        self.lower_bounds_: np.ndarray | None = None
        self.upper_bounds_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any | None = None) -> "IQRClipper":
        frame = pd.DataFrame(X)
        q1 = frame.quantile(0.25)
        q3 = frame.quantile(0.75)
        iqr = q3 - q1
        self.lower_bounds_ = (q1 - self.factor * iqr).to_numpy()
        self.upper_bounds_ = (q3 + self.factor * iqr).to_numpy()
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(X).copy()
        return np.clip(frame.to_numpy(dtype=float), self.lower_bounds_, self.upper_bounds_)


def ensure_kidney_dataset(data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    target_path = data_dir / "kidney_disease.csv"
    if target_path.exists():
        return target_path
    if DEFAULT_KIDNEY_SOURCE.exists():
        shutil.copy2(DEFAULT_KIDNEY_SOURCE, target_path)
        return target_path
    raise FileNotFoundError(
        "Kidney dataset not found. Place `kidney_disease.sav.txt` in Downloads or copy `kidney_disease.csv` into data/."
    )


def _normalize_text(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).replace("\t", "").replace("?", "").strip().lower()
    return text if text else np.nan


def clean_ckd_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    frame = raw_df.copy()
    frame.columns = [column.strip() for column in frame.columns]
    object_columns = frame.select_dtypes(include=["object"]).columns
    for column in object_columns:
        frame[column] = frame[column].apply(_normalize_text)

    frame = frame.drop(columns=["id"], errors="ignore")
    frame = frame.rename(columns={"classification": "target"})

    category_maps = {
        "rbc": {"normal": "normal", "abnormal": "abnormal"},
        "pc": {"normal": "normal", "abnormal": "abnormal"},
        "pcc": {"present": "present", "notpresent": "notpresent"},
        "ba": {"present": "present", "notpresent": "notpresent"},
        "htn": {"yes": "yes", "no": "no"},
        "dm": {"yes": "yes", "no": "no"},
        "cad": {"yes": "yes", "no": "no"},
        "appet": {"good": "good", "poor": "poor"},
        "pe": {"yes": "yes", "no": "no"},
        "ane": {"yes": "yes", "no": "no"},
    }

    for column, mapping in category_maps.items():
        frame[column] = frame[column].map(mapping)

    for column in CKD_NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    target_map = {"ckd": 1, "notckd": 0}
    frame["target"] = frame["target"].map(target_map)
    frame = frame.dropna(subset=["target"]).reset_index(drop=True)
    frame["target"] = frame["target"].astype(int)
    return frame


def load_ckd_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = ensure_kidney_dataset(data_dir)
    raw_df = pd.read_csv(path, sep="\t")
    return clean_ckd_dataset(raw_df)


def build_ckd_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", IQRClipper()),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, CKD_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CKD_CATEGORICAL_FEATURES),
        ]
    )


def build_generic_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor, numeric_features, categorical_features


def _feature_stats(values: pd.Series) -> dict[str, float]:
    clean = pd.to_numeric(values, errors="coerce")
    minimum = float(clean.min()) if clean.notna().any() else 0.0
    maximum = float(clean.max()) if clean.notna().any() else 1.0
    median = float(clean.median()) if clean.notna().any() else 0.0
    std = float(clean.std(ddof=0)) if clean.notna().any() else 0.0
    return {"min": minimum, "max": maximum, "median": median, "std": std}


def build_feature_defaults(
    df: pd.DataFrame,
    feature_labels: dict[str, str],
    feature_help: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    profile: dict[str, dict[str, Any]] = {}
    feature_help = feature_help or {}
    for feature in feature_labels:
        series = df[feature]
        if pd.api.types.is_numeric_dtype(series):
            stats = _feature_stats(series)
            profile[feature] = {
                "type": "numeric",
                "label": feature_labels[feature],
                "help": feature_help.get(feature, ""),
                **stats,
                "default": stats["median"],
            }
        else:
            categories = [str(item) for item in sorted(series.dropna().unique().tolist())]
            mode = series.mode(dropna=True)
            profile[feature] = {
                "type": "categorical",
                "label": feature_labels[feature],
                "help": feature_help.get(feature, ""),
                "options": categories,
                "default": str(mode.iloc[0]) if not mode.empty else categories[0],
            }
    return profile


def build_class_profiles(
    df: pd.DataFrame,
    target_column: str,
    feature_labels: dict[str, str],
) -> dict[str, dict[str, Any]]:
    healthy_df = df[df[target_column] == 0]
    disease_df = df[df[target_column] == 1]
    profiles: dict[str, dict[str, Any]] = {}
    for feature in feature_labels:
        series = df[feature]
        if pd.api.types.is_numeric_dtype(series):
            profiles[feature] = {
                "type": "numeric",
                "healthy_median": float(healthy_df[feature].median()),
                "disease_median": float(disease_df[feature].median()),
                "overall_median": float(series.median()),
            }
        else:
            healthy_mode = healthy_df[feature].mode(dropna=True)
            disease_mode = disease_df[feature].mode(dropna=True)
            profiles[feature] = {
                "type": "categorical",
                "healthy_mode": str(healthy_mode.iloc[0]) if not healthy_mode.empty else "",
                "disease_mode": str(disease_mode.iloc[0]) if not disease_mode.empty else "",
            }
    return profiles


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _save_if_missing(df: pd.DataFrame, path: Path) -> None:
    if not path.exists():
        df.to_csv(path, index=False)


def _generate_diabetes_dataset(seed: int = 42, rows: int = 768) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pregnancies = rng.poisson(2.6, rows).clip(0, 13)
    glucose = rng.normal(124, 32, rows).clip(65, 230)
    blood_pressure = rng.normal(72, 13, rows).clip(40, 122)
    skin_thickness = rng.normal(26, 10, rows).clip(7, 60)
    insulin = rng.lognormal(4.6, 0.55, rows).clip(15, 420)
    bmi = rng.normal(31.5, 6.8, rows).clip(16, 58)
    pedigree = rng.gamma(2.2, 0.23, rows).clip(0.05, 2.5)
    age = rng.normal(41, 13, rows).clip(21, 81)

    logit = (
        -8.2
        + 0.034 * (glucose - 100)
        + 0.055 * (bmi - 27)
        + 0.026 * (age - 40)
        + 0.16 * pregnancies
        + 0.003 * (insulin - 90)
        + 0.7 * pedigree
    )
    target = rng.binomial(1, _sigmoid(logit))

    return pd.DataFrame(
        {
            "pregnancies": pregnancies.astype(int),
            "glucose": glucose.round(1),
            "blood_pressure": blood_pressure.round(1),
            "skin_thickness": skin_thickness.round(1),
            "insulin": insulin.round(1),
            "bmi": bmi.round(1),
            "diabetes_pedigree": pedigree.round(3),
            "age": age.round(0).astype(int),
            "target": target.astype(int),
        }
    )


def _generate_heart_dataset(seed: int = 42, rows: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(54, 9, rows).clip(29, 79)
    sex = rng.integers(0, 2, rows)
    chest_pain_type = rng.integers(0, 4, rows)
    resting_bp = rng.normal(132, 17, rows).clip(90, 210)
    cholesterol = rng.normal(245, 48, rows).clip(120, 620)
    fasting_blood_sugar = rng.integers(0, 2, rows)
    rest_ecg = rng.integers(0, 3, rows)
    max_heart_rate = rng.normal(151, 24, rows).clip(70, 210)
    exercise_angina = rng.integers(0, 2, rows)
    oldpeak = rng.normal(1.1, 1.0, rows).clip(0, 6.5)
    st_slope = rng.integers(0, 3, rows)
    major_vessels = rng.integers(0, 5, rows)
    thal = rng.integers(0, 4, rows)

    logit = (
        -3.4
        + 0.045 * (age - 50)
        + 0.018 * (resting_bp - 120)
        + 0.012 * (cholesterol - 210)
        - 0.028 * (max_heart_rate - 150)
        + 0.85 * exercise_angina
        + 0.55 * oldpeak
        + 0.28 * major_vessels
        + 0.4 * thal
        + 0.35 * fasting_blood_sugar
        + 0.2 * (chest_pain_type == 3)
    )
    target = rng.binomial(1, _sigmoid(logit))

    return pd.DataFrame(
        {
            "age": age.round(0).astype(int),
            "sex": sex.astype(int),
            "chest_pain_type": chest_pain_type.astype(int),
            "resting_bp": resting_bp.round(0).astype(int),
            "cholesterol": cholesterol.round(0).astype(int),
            "fasting_blood_sugar": fasting_blood_sugar.astype(int),
            "rest_ecg": rest_ecg.astype(int),
            "max_heart_rate": max_heart_rate.round(0).astype(int),
            "exercise_angina": exercise_angina.astype(int),
            "oldpeak": oldpeak.round(2),
            "st_slope": st_slope.astype(int),
            "major_vessels": major_vessels.astype(int),
            "thal": thal.astype(int),
            "target": target.astype(int),
        }
    )


def _generate_liver_dataset(seed: int = 42, rows: int = 580) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(46, 13, rows).clip(18, 85)
    gender = rng.choice(["male", "female"], rows, p=[0.63, 0.37])
    total_bilirubin = rng.lognormal(0.2, 0.65, rows).clip(0.2, 11.5)
    direct_bilirubin = (total_bilirubin * rng.uniform(0.25, 0.65, rows)).clip(0.1, 6.5)
    alkaline_phosphotase = rng.normal(210, 85, rows).clip(70, 650)
    alt = rng.normal(52, 34, rows).clip(8, 320)
    ast = rng.normal(61, 40, rows).clip(10, 420)
    total_proteins = rng.normal(6.9, 0.8, rows).clip(4.2, 9.4)
    albumin = rng.normal(3.5, 0.65, rows).clip(1.8, 5.8)
    ag_ratio = (albumin / (total_proteins - albumin + 1.4)).clip(0.35, 2.7)

    logit = (
        -5.5
        + 0.03 * (age - 40)
        + 0.9 * (total_bilirubin - 1.0)
        + 0.6 * (direct_bilirubin - 0.35)
        + 0.006 * (alkaline_phosphotase - 160)
        + 0.009 * (alt - 38)
        + 0.01 * (ast - 35)
        - 0.7 * (albumin - 3.4)
        - 0.5 * (ag_ratio - 1.0)
    )
    target = rng.binomial(1, _sigmoid(logit))

    return pd.DataFrame(
        {
            "age": age.round(0).astype(int),
            "gender": gender,
            "total_bilirubin": total_bilirubin.round(2),
            "direct_bilirubin": direct_bilirubin.round(2),
            "alkaline_phosphotase": alkaline_phosphotase.round(0).astype(int),
            "alt": alt.round(0).astype(int),
            "ast": ast.round(0).astype(int),
            "total_proteins": total_proteins.round(2),
            "albumin": albumin.round(2),
            "ag_ratio": ag_ratio.round(2),
            "target": target.astype(int),
        }
    )


def _generate_parkinsons_dataset(seed: int = 42, rows: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fo_hz = rng.normal(150, 32, rows).clip(90, 260)
    fhi_hz = (fo_hz + rng.normal(18, 11, rows)).clip(100, 300)
    flo_hz = (fo_hz - rng.normal(20, 10, rows)).clip(70, 220)
    jitter_percent = rng.lognormal(-3.4, 0.55, rows).clip(0.0015, 0.035)
    shimmer_db = rng.normal(0.28, 0.12, rows).clip(0.05, 0.85)
    nhr = rng.lognormal(-4.0, 0.55, rows).clip(0.001, 0.06)
    hnr = rng.normal(22.5, 5.5, rows).clip(6, 35)
    rpde = rng.normal(0.48, 0.11, rows).clip(0.25, 0.82)
    dfa = rng.normal(0.72, 0.08, rows).clip(0.45, 0.95)
    spread1 = rng.normal(-5.7, 0.9, rows).clip(-8.5, -2.3)
    spread2 = rng.normal(0.24, 0.08, rows).clip(0.04, 0.5)
    d2 = rng.normal(2.3, 0.45, rows).clip(1.0, 3.9)
    ppe = rng.normal(0.21, 0.08, rows).clip(0.05, 0.55)

    logit = (
        -1.8
        + 65 * jitter_percent
        + 1.9 * shimmer_db
        + 36 * nhr
        - 0.18 * (hnr - 20)
        + 2.1 * (rpde - 0.45)
        + 1.2 * (dfa - 0.7)
        - 0.65 * (spread1 + 6)
        + 2.6 * spread2
        + 0.65 * (d2 - 2.1)
        + 3.2 * (ppe - 0.18)
    )
    target = rng.binomial(1, _sigmoid(logit))

    return pd.DataFrame(
        {
            "fo_hz": fo_hz.round(2),
            "fhi_hz": fhi_hz.round(2),
            "flo_hz": flo_hz.round(2),
            "jitter_percent": jitter_percent.round(4),
            "shimmer_db": shimmer_db.round(3),
            "nhr": nhr.round(4),
            "hnr": hnr.round(2),
            "rpde": rpde.round(3),
            "dfa": dfa.round(3),
            "spread1": spread1.round(3),
            "spread2": spread2.round(3),
            "d2": d2.round(3),
            "ppe": ppe.round(3),
            "target": target.astype(int),
        }
    )


def _generate_breast_cancer_dataset() -> pd.DataFrame:
    from sklearn.datasets import load_breast_cancer

    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.frame.copy()
    selected_columns = {
        "mean radius": "mean_radius",
        "mean texture": "mean_texture",
        "mean perimeter": "mean_perimeter",
        "mean area": "mean_area",
        "mean smoothness": "mean_smoothness",
        "mean compactness": "mean_compactness",
        "mean concavity": "mean_concavity",
        "mean concave points": "mean_concave_points",
        "mean symmetry": "mean_symmetry",
        "mean fractal dimension": "mean_fractal_dimension",
    }
    breast_df = frame[list(selected_columns.keys())].rename(columns=selected_columns)
    breast_df["target"] = (dataset.target == 0).astype(int)
    return breast_df


def ensure_secondary_datasets(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    generators = {
        "diabetes": _generate_diabetes_dataset,
        "heart": _generate_heart_dataset,
        "liver": _generate_liver_dataset,
        "breast_cancer": _generate_breast_cancer_dataset,
        "parkinsons": _generate_parkinsons_dataset,
    }
    output_paths: dict[str, Path] = {}
    for disease_key, config in SECONDARY_DISEASE_CONFIG.items():
        path = data_dir / config["filename"]
        if not path.exists():
            dataframe = generators[disease_key]()
            dataframe.to_csv(path, index=False)
        output_paths[disease_key] = path
    return output_paths


def load_secondary_dataset(disease_key: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    ensure_secondary_datasets(data_dir)
    config = SECONDARY_DISEASE_CONFIG[disease_key]
    return pd.read_csv(data_dir / config["filename"])
