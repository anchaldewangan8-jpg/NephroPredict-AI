from __future__ import annotations

from pathlib import Path

from utils.data_preprocessing import ensure_kidney_dataset, ensure_secondary_datasets
from utils.kidney_model import train_kidney_models
from utils.other_models import train_secondary_models


def ensure_project_ready(project_root: Path, force_retrain: bool = False) -> dict[str, object]:
    project_root = Path(project_root)
    (project_root / "data").mkdir(parents=True, exist_ok=True)
    (project_root / "models").mkdir(parents=True, exist_ok=True)
    (project_root / "models" / "artifacts").mkdir(parents=True, exist_ok=True)

    kidney_data_path = ensure_kidney_dataset(project_root / "data")
    secondary_paths = ensure_secondary_datasets(project_root / "data")
    kidney_artifact = train_kidney_models(project_root, force=force_retrain)
    secondary_artifact = train_secondary_models(project_root, force=force_retrain)

    return {
        "kidney_data_path": str(kidney_data_path),
        "secondary_data_paths": {key: str(path) for key, path in secondary_paths.items()},
        "kidney_best_model": kidney_artifact["best_model_name"],
        "kidney_best_f1": kidney_artifact["metrics"]["f1"],
        "secondary_models": {
            key: value["model_name"] for key, value in secondary_artifact["diseases"].items()
        },
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    summary = ensure_project_ready(root, force_retrain=True)
    print(summary)
