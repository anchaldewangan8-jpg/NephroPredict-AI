<<<<<<< HEAD
# Kidney Disease Detection System (ML + Streamlit)

A portfolio-ready disease prediction platform built with Python, machine learning, and Streamlit. The project is designed around a **CKD-first workflow**, with chronic kidney disease detection as the main module and additional disease predictors included as lighter secondary features.

## Highlights

- CKD-first modeling pipeline with:
  - missing-value handling
  - label normalization
  - outlier clipping
  - feature scaling
  - multi-model training and comparison
  - GridSearchCV-based hyperparameter tuning
  - cross-validation
  - confusion matrix and classification metrics
  - feature importance ranking
- Secondary disease predictors for:
  - diabetes
  - heart disease
  - liver disease
  - breast cancer
  - Parkinson's
- Interactive Streamlit dashboard with:
  - modern card-based home page
  - CKD risk gauge
  - model analytics dashboard
  - batch prediction upload/download workflow
  - explainability-focused risk summaries

## Project Structure

```text
disease-prediction-system/
│── app.py
│── requirements.txt
│── README.md
│── data/
│── models/
│── notebooks/
│── utils/
│── components/
│── assets/
```

## Screenshots

Add screenshots here after running the app:

- `assets/screenshots/home-page.png`
- `assets/screenshots/ckd-page.png`
- `assets/screenshots/analytics-dashboard.png`
- `assets/screenshots/batch-prediction.png`

## Datasets

### Primary Dataset

- **Chronic Kidney Disease (CKD)**: bundled locally and used for the most advanced workflow in the project.

### Secondary Datasets

- Diabetes
- Heart Disease
- Liver Disease
- Breast Cancer
- Parkinson's

The app is built to stay runnable offline. The CKD dataset is bundled from the local source provided for this project. Secondary modules use bundled benchmark or schema-aligned offline datasets so the full demo works without extra downloads.

## CKD Modeling Workflow

The CKD module includes:

1. raw dataset cleaning and normalization
2. missing-value handling with imputers
3. IQR-based outlier clipping for numeric features
4. categorical encoding
5. feature scaling
6. model training with:
   - Logistic Regression
   - Random Forest
   - Support Vector Machine
   - XGBoost (when available)
7. hyperparameter tuning with GridSearchCV
8. cross-validation scoring
9. permutation-based feature importance ranking
10. model serialization for fast reuse

## Features

### 1. Home Page

- project introduction
- dataset and performance summary cards
- CKD-first positioning

### 2. Kidney Disease Module

- detailed patient form
- CKD / No CKD prediction
- risk level and confidence score
- explanation of key drivers
- feature importance chart
- probability gauge

### 3. Other Diseases

- lighter prediction workflows
- quick forms for five secondary disease modules

### 4. Analytics Dashboard

- CKD model comparison
- confusion matrix
- feature importance plots
- correlation heatmap
- missing-value analysis
- feature distribution explorer
- secondary benchmark table

### 5. Upload & Batch Prediction

- CSV upload
- multi-record predictions
- downloadable results

## Installation

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

## Output Artifacts

The app bootstraps model artifacts inside `models/artifacts/` the first time it runs:

- `kidney_artifact.pkl`
- `secondary_artifact.pkl`
- `kidney_metrics.json`
- `secondary_metrics.json`
- feature importance CSV files

## Future Improvements

- add SHAP-based local explanations directly in the UI
- connect to real-world secondary datasets with versioned download scripts
- add authentication and audit logging for clinical demo environments
- deploy with Docker and Streamlit Community Cloud or a container platform
- expand into longitudinal renal trend monitoring

## Why This Repo Works Well for a Portfolio

- strong emphasis on one flagship ML workflow
- clean, modular code organization
- clear separation between training, inference, and visualization
- polished frontend presentation
- practical batch-scoring workflow

=======
# NephroPredict-AI
>>>>>>> 3be63159bed2c52ef5ed19fc07721628d47c6274
