from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from components.forms import render_ckd_form, render_secondary_form
from components.layout import hero_block, inject_custom_css, section_heading, stat_cards
from utils.bootstrap import ensure_project_ready
from utils.data_preprocessing import load_ckd_dataset, load_secondary_dataset
from utils.prediction import batch_predict, disease_catalog, expected_columns, load_project_assets, predict_kidney, predict_secondary
from utils.visualization import (
    confusion_matrix_chart,
    correlation_heatmap,
    distribution_chart,
    feature_importance_chart,
    missing_values_chart,
    model_comparison_chart,
    risk_gauge,
)

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Kidney Disease Detection System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css(PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_assets() -> dict[str, object]:
    ensure_project_ready(PROJECT_ROOT)
    return load_project_assets(PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def get_kidney_dataframe() -> pd.DataFrame:
    return load_ckd_dataset(PROJECT_ROOT / "data")


@st.cache_data(show_spinner=False)
def get_secondary_dataframe(disease_key: str) -> pd.DataFrame:
    return load_secondary_dataset(disease_key, PROJECT_ROOT / "data")


with st.spinner("Preparing the CKD-first analytics stack..."):
    assets = get_assets()

kidney_artifact = assets["kidney"]
secondary_artifact = assets["secondary"]
catalog = disease_catalog()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <span>PRIMARY MODULE</span>
            <h2>CKD Detection System</h2>
            <p>Kidney-first decision support with secondary disease screening modules.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        ["Home", "Kidney Disease", "Other Diseases", "Analytics Dashboard", "Upload & Batch Prediction", "About"],
    )
    st.markdown("---")
    st.caption(f"Best CKD model: {kidney_artifact['best_model_name']}")
    st.caption(f"CKD F1-score: {kidney_artifact['metrics']['f1']:.2f}")
    if st.button("Rebuild Models", use_container_width=True):
        ensure_project_ready(PROJECT_ROOT, force_retrain=True)
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()


if page == "Home":
    hero_block(
        title="Kidney Disease Detection System",
        eyebrow="Portfolio-ready ML + Streamlit platform",
        description=(
            "A polished clinical risk screening dashboard centered on chronic kidney disease prediction, with "
            "supporting diabetes, heart, liver, breast cancer, and Parkinson's modules."
        ),
        badge="CKD-first",
    )

    stat_cards(
        [
            {"label": "Datasets", "value": "6", "caption": "1 primary CKD dataset + 5 secondary disease datasets"},
            {
                "label": "Best CKD Accuracy",
                "value": f"{kidney_artifact['metrics']['accuracy'] * 100:.1f}%",
                "caption": f"{kidney_artifact['best_model_name']} selected after tuning",
            },
            {"label": "Diseases Covered", "value": "6", "caption": "Kidney, diabetes, heart, liver, breast cancer, Parkinson's"},
            {
                "label": "Explainability",
                "value": "Yes",
                "caption": "Permutation importance, feature drivers, analytics dashboard",
            },
        ]
    )

    left, right = st.columns([1.4, 1.0], gap="large")
    with left:
        section_heading(
            "Why this project stands out",
            "The CKD workflow goes deeper than the supporting modules with stronger preprocessing, multi-model tuning, and richer interpretability.",
        )
        st.markdown(
            """
            <div class="glass-card">
                <ul class="feature-list">
                    <li>Deep CKD preprocessing with missing-value treatment, outlier clipping, encoding, and feature scaling.</li>
                    <li>Model tournament across Logistic Regression, Random Forest, SVM, and XGBoost when available.</li>
                    <li>Interactive analytics: confusion matrices, correlation heatmaps, missing-value views, and distribution plots.</li>
                    <li>Batch prediction workflow with downloadable CSV outputs for clinical screening demos.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.image(str(PROJECT_ROOT / "assets" / "hero.svg"), use_container_width=True)
        st.markdown(
            """
            <div class="callout-card">
                <strong>Primary objective</strong>
                <p>Chronic Kidney Disease detection is the flagship workflow and receives the most detailed modeling and explanation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


elif page == "Kidney Disease":
    hero_block(
        title="CKD Risk Screening",
        eyebrow="Main prediction workflow",
        description="Enter patient labs and clinical indicators to estimate CKD risk, confidence, and the strongest contributing factors.",
        badge="Primary module ⭐",
    )
    submitted, payload = render_ckd_form(kidney_artifact["feature_defaults"])
    if submitted:
        result = predict_kidney(payload, kidney_artifact)
        stat_cards(
            [
                {"label": "Prediction", "value": result["label"], "caption": "Binary model output"},
                {"label": "Risk Level", "value": result["risk_level"], "caption": "Probability-based severity band"},
                {"label": "Confidence", "value": f"{result['confidence']:.1f}%", "caption": "Model confidence in the predicted class"},
            ]
        )
        left, right = st.columns([1.0, 1.0], gap="large")
        with left:
            st.plotly_chart(risk_gauge(result["probability"], "CKD Probability"), use_container_width=True)
        with right:
            st.markdown(
                f"""
                <div class="insight-card">
                    <span class="eyebrow">Why the model leaned this way</span>
                    <h3>{result['explanation']}</h3>
                    <p>This explanation combines the patient input with the model's learned CKD risk profile.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if result["contributors"]:
                st.dataframe(pd.DataFrame(result["contributors"])[["feature_label", "value", "direction", "importance"]], use_container_width=True)

    charts_left, charts_right = st.columns([1.1, 0.9], gap="large")
    with charts_left:
        st.plotly_chart(
            feature_importance_chart(kidney_artifact["feature_importance"], "Global CKD feature importance", top_n=12),
            use_container_width=True,
        )
    with charts_right:
        st.plotly_chart(
            confusion_matrix_chart(
                kidney_artifact["metrics"]["confusion_matrix"],
                ["No CKD", "CKD"],
                "Best CKD model confusion matrix",
            ),
            use_container_width=True,
        )
    with st.expander("Model selection details", expanded=False):
        st.dataframe(pd.DataFrame(kidney_artifact["model_comparison"]).sort_values("f1", ascending=False), use_container_width=True)


elif page == "Other Diseases":
    secondary_options = list(secondary_artifact["diseases"].keys())
    selected_disease = st.selectbox(
        "Choose a secondary module",
        secondary_options,
        format_func=lambda key: secondary_artifact["diseases"][key]["display_name"],
    )
    disease_bundle = secondary_artifact["diseases"][selected_disease]
    hero_block(
        title=disease_bundle["display_name"],
        eyebrow="Secondary screening module",
        description=f"Lightweight predictive workflow using {disease_bundle['model_name']} trained on a bundled {disease_bundle['source'].lower()}.",
        badge="Secondary feature",
    )
    submitted, payload = render_secondary_form(selected_disease, disease_bundle["feature_defaults"])
    if submitted:
        result = predict_secondary(selected_disease, payload, secondary_artifact)
        stat_cards(
            [
                {"label": "Prediction", "value": result["label"], "caption": "Model classification"},
                {"label": "Risk Level", "value": result["risk_level"], "caption": "Probability-derived severity band"},
                {"label": "Confidence", "value": f"{result['confidence']:.1f}%", "caption": "Confidence in the predicted class"},
            ]
        )
        st.markdown(
            f"""
            <div class="callout-card">
                <strong>Model explanation</strong>
                <p>{result['explanation']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result["contributors"]:
            st.dataframe(pd.DataFrame(result["contributors"])[["feature_label", "value", "direction", "importance"]], use_container_width=True)

    st.plotly_chart(
        feature_importance_chart(
            disease_bundle["feature_importance"],
            f"{disease_bundle['display_name']} feature importance",
            top_n=min(10, len(disease_bundle["feature_importance"])),
        ),
        use_container_width=True,
    )


elif page == "Analytics Dashboard":
    hero_block(
        title="Analytics Dashboard",
        eyebrow="Model benchmarking + data quality",
        description="Explore model performance, CKD feature importance, data quality signals, and the supporting disease benchmarks.",
        badge="Interactive analytics",
    )
    kidney_df = get_kidney_dataframe()
    tab1, tab2, tab3 = st.tabs(["CKD Model Benchmarks", "CKD Data Quality", "Secondary Models"])

    with tab1:
        top, bottom = st.columns([1.2, 0.8], gap="large")
        with top:
            st.plotly_chart(
                model_comparison_chart(kidney_artifact["model_comparison"], "CKD model comparison"),
                use_container_width=True,
            )
        with bottom:
            st.plotly_chart(
                feature_importance_chart(kidney_artifact["feature_importance"], "Top CKD drivers"),
                use_container_width=True,
            )
        st.dataframe(pd.DataFrame(kidney_artifact["model_comparison"]).sort_values("f1", ascending=False), use_container_width=True)

    with tab2:
        selected_feature = st.selectbox(
            "Feature distribution",
            kidney_artifact["feature_importance"]["feature"].tolist(),
            format_func=lambda feature: kidney_artifact["feature_labels"][feature],
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.plotly_chart(
                missing_values_chart(kidney_df, "CKD missing-value profile"),
                use_container_width=True,
            )
            st.plotly_chart(
                distribution_chart(
                    kidney_df,
                    selected_feature,
                    "target",
                    f"{kidney_artifact['feature_labels'][selected_feature]} distribution by class",
                ),
                use_container_width=True,
            )
        with right:
            st.plotly_chart(
                correlation_heatmap(kidney_df, "CKD numeric feature correlation"),
                use_container_width=True,
            )

    with tab3:
        benchmark_df = pd.DataFrame(secondary_artifact["benchmark_table"])
        best_rows = (
            benchmark_df.sort_values(["disease", "f1"], ascending=[True, False])
            .drop_duplicates(subset=["disease"])
            .reset_index(drop=True)
        )
        chart = px.bar(
            best_rows,
            x="disease",
            y="f1",
            color="model_name",
            title="Best secondary model by disease",
            color_discrete_sequence=["#14818A", "#E88F2A", "#C65A4B"],
        )
        chart.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(chart, use_container_width=True)
        st.dataframe(benchmark_df.sort_values(["disease", "f1"], ascending=[True, False]), use_container_width=True)


elif page == "Upload & Batch Prediction":
    hero_block(
        title="Upload & Batch Prediction",
        eyebrow="CSV workflow",
        description="Upload a CSV with patient features, run inference for multiple records at once, and download a scored result file.",
        badge="Batch mode",
    )
    disease_key = st.selectbox(
        "Prediction module",
        list(catalog.keys()),
        format_func=lambda key: catalog[key]["display_name"],
    )
    expected = expected_columns(disease_key, assets)
    with st.expander("Expected CSV columns", expanded=True):
        st.code(", ".join(expected))

    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing = [column for column in expected if column not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            results = batch_predict(disease_key, batch_df, assets)
            st.success(f"Scored {len(results)} records successfully.")
            st.dataframe(results.head(20), use_container_width=True)
            st.download_button(
                "Download predictions as CSV",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name=f"{disease_key}_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )


elif page == "About":
    hero_block(
        title="About the Project",
        eyebrow="Engineering notes",
        description="This repo is organized for strong portfolio presentation: modular utilities, offline-friendly datasets, and a polished Streamlit experience.",
        badge="Resume-ready",
    )
    st.markdown(
        """
        <div class="glass-card">
            <h3>Architecture</h3>
            <ul class="feature-list">
                <li><strong>utils/data_preprocessing.py</strong> handles CKD cleaning, dataset generation, encoding, and scaling logic.</li>
                <li><strong>utils/kidney_model.py</strong> runs the full CKD model tournament with tuning and feature importance ranking.</li>
                <li><strong>utils/other_models.py</strong> trains lightweight secondary predictors.</li>
                <li><strong>utils/prediction.py</strong> centralizes single-patient and batch inference flows.</li>
                <li><strong>utils/visualization.py</strong> powers interactive Plotly charts for the dashboard.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Run locally")
    st.code("pip install -r requirements.txt\nstreamlit run app.py")
    st.markdown("#### Notes")
    st.write(
        "The CKD module uses a bundled chronic kidney disease dataset and deeper preprocessing. "
        "Secondary modules are intentionally lighter to keep the main focus on kidney disease detection."
    )
