from __future__ import annotations

from typing import Any

import streamlit as st


def _numeric_widget(feature: str, profile: dict[str, Any], key_prefix: str) -> float:
    minimum = profile["min"]
    maximum = profile["max"]
    if minimum == maximum:
        maximum = minimum + 1
    step = max((maximum - minimum) / 100, 0.01)
    return st.number_input(
        profile["label"],
        min_value=float(minimum),
        max_value=float(maximum),
        value=float(profile["default"]),
        step=float(round(step, 2)),
        help=profile.get("help", ""),
        key=f"{key_prefix}_{feature}",
    )


def _categorical_widget(feature: str, profile: dict[str, Any], key_prefix: str) -> str:
    options = profile["options"]
    default_index = options.index(profile["default"]) if profile["default"] in options else 0
    return st.selectbox(
        profile["label"],
        options=options,
        index=default_index,
        help=profile.get("help", ""),
        key=f"{key_prefix}_{feature}",
    )


def render_ckd_form(feature_defaults: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    groups = {
        "Patient Snapshot": ["age", "bp", "sg", "al", "su"],
        "Urinalysis": ["rbc", "pc", "pcc", "ba"],
        "Blood Chemistry": ["bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"],
        "Comorbidities": ["htn", "dm", "cad", "appet", "pe", "ane"],
    }
    payload: dict[str, Any] = {}
    with st.form("kidney_prediction_form", clear_on_submit=False):
        for group_name, features in groups.items():
            st.markdown(f"#### {group_name}")
            columns = st.columns(3)
            for index, feature in enumerate(features):
                profile = feature_defaults[feature]
                with columns[index % 3]:
                    if profile["type"] == "numeric":
                        payload[feature] = _numeric_widget(feature, profile, "kidney")
                    else:
                        payload[feature] = _categorical_widget(feature, profile, "kidney")
        submitted = st.form_submit_button("Run CKD Prediction", use_container_width=True)
    return submitted, payload


def render_secondary_form(disease_name: str, feature_defaults: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    payload: dict[str, Any] = {}
    with st.form(f"{disease_name}_prediction_form", clear_on_submit=False):
        columns = st.columns(3)
        for index, (feature, profile) in enumerate(feature_defaults.items()):
            with columns[index % 3]:
                if profile["type"] == "numeric":
                    payload[feature] = _numeric_widget(feature, profile, disease_name)
                else:
                    payload[feature] = _categorical_widget(feature, profile, disease_name)
        submitted = st.form_submit_button(f"Predict {disease_name.replace('_', ' ').title()} Risk", use_container_width=True)
    return submitted, payload
