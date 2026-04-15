from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PALETTE = {
    "primary": "#14818A",
    "accent": "#E88F2A",
    "success": "#2C8C5B",
    "danger": "#C65A4B",
    "surface": "#F6FBFA",
    "ink": "#17353A",
}


def feature_importance_chart(feature_importance: pd.DataFrame, title: str, top_n: int = 10) -> go.Figure:
    chart_df = feature_importance.head(top_n).copy().sort_values("importance")
    figure = px.bar(
        chart_df,
        x="importance",
        y="feature_label",
        orientation="h",
        color="importance",
        color_continuous_scale=["#B8E1D9", PALETTE["primary"], "#11474F"],
        title=title,
    )
    figure.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Permutation Importance",
        yaxis_title="",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=56, b=12),
        font=dict(color=PALETTE["ink"]),
    )
    return figure


def risk_gauge(probability: float, title: str = "Predicted Risk") -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": title},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": PALETTE["primary"]},
                "steps": [
                    {"range": [0, 45], "color": "#CFEBDD"},
                    {"range": [45, 75], "color": "#F8D59E"},
                    {"range": [75, 100], "color": "#F0B1A8"},
                ],
            },
        )
    )
    figure.update_layout(height=320, margin=dict(l=10, r=10, t=50, b=10))
    return figure


def model_comparison_chart(comparison_rows: list[dict[str, object]], title: str) -> go.Figure:
    frame = pd.DataFrame(comparison_rows)
    chart_df = frame.melt(
        id_vars=["model_name"],
        value_vars=["accuracy", "precision", "recall", "f1", "cv_f1_mean"],
        var_name="metric",
        value_name="score",
    )
    figure = px.bar(
        chart_df,
        x="model_name",
        y="score",
        color="metric",
        barmode="group",
        title=title,
        color_discrete_sequence=["#14818A", "#37A488", "#E88F2A", "#C65A4B", "#5A7C8A"],
    )
    figure.update_layout(
        yaxis=dict(range=[0, 1]),
        xaxis_title="",
        yaxis_title="Score",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=56, b=12),
    )
    return figure


def confusion_matrix_chart(confusion_matrix_values: list[list[int]], labels: list[str], title: str) -> go.Figure:
    figure = px.imshow(
        confusion_matrix_values,
        text_auto=True,
        x=labels,
        y=labels,
        color_continuous_scale=["#EDF7F5", "#14818A"],
        title=title,
    )
    figure.update_layout(
        xaxis_title="Predicted",
        yaxis_title="Actual",
        margin=dict(l=12, r=12, t=56, b=12),
        coloraxis_showscale=False,
    )
    return figure


def missing_values_chart(df: pd.DataFrame, title: str) -> go.Figure:
    missing_df = (
        df.isna()
        .sum()
        .reset_index()
        .rename(columns={"index": "feature", 0: "missing_count"})
        .sort_values("missing_count", ascending=False)
    )
    figure = px.bar(
        missing_df,
        x="feature",
        y="missing_count",
        title=title,
        color="missing_count",
        color_continuous_scale=["#D6ECE8", PALETTE["accent"], PALETTE["danger"]],
    )
    figure.update_layout(
        xaxis_title="Feature",
        yaxis_title="Missing Values",
        coloraxis_showscale=False,
        margin=dict(l=12, r=12, t=56, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def correlation_heatmap(df: pd.DataFrame, title: str) -> go.Figure:
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr(numeric_only=True)
    figure = px.imshow(
        corr,
        color_continuous_scale=["#B43E35", "#F8F7F3", "#14818A"],
        title=title,
        aspect="auto",
    )
    figure.update_layout(
        margin=dict(l=12, r=12, t=56, b=12),
        coloraxis_colorbar=dict(title="r"),
    )
    return figure


def distribution_chart(df: pd.DataFrame, feature: str, target: str, title: str) -> go.Figure:
    chart_df = df[[feature, target]].copy()
    chart_df[target] = chart_df[target].map({0: "Lower risk class", 1: "Disease class"})
    figure = px.histogram(
        chart_df,
        x=feature,
        color=target,
        marginal="box",
        barmode="overlay",
        opacity=0.72,
        title=title,
        color_discrete_sequence=[PALETTE["success"], PALETTE["danger"]],
    )
    figure.update_layout(
        margin=dict(l=12, r=12, t=56, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return figure
