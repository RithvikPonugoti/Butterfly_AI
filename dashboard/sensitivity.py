import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@st.cache_data
def load_sensitivity():
    matrix = pd.read_csv(
        ROOT / "reports/sensitivity_matrix.csv"
    )

    shocks = pd.read_csv(
        ROOT / "reports/shock_sensitivity.csv"
    )

    return matrix, shocks

def show_sensitivity():

    st.title("🔥 Economic Sensitivity Matrix")

    st.caption(
        "Explore economic responses to standardized shocks."
    )

    matrix, shocks = load_sensitivity()

    indicators = matrix["source"].unique().tolist()

    a, b, c = st.columns(3)

    a.metric("Economic Indicators", len(indicators))

    b.metric(
        "Shock Scenarios",
        len(shocks[["source", "shock_std"]].drop_duplicates())
    )

    c.metric("Sensitivity Relationships", len(matrix))

    st.divider()

    metrics = {
        "Cumulative Sensitivity": "cumulative_sensitivity",
        "First Month Response": "first_month_response",
        "Absolute Sensitivity": "absolute_sensitivity"
    }

    selected_metric = st.selectbox(
        "Sensitivity Measurement",
        list(metrics)
    )

    metric = metrics[selected_metric]

    heatmap = matrix.pivot(
        index="source",
        columns="target",
        values=metric
    )

    heatmap.index = [
        x.replace("_", " ").title()
        for x in heatmap.index
    ]

    heatmap.columns = [
        x.replace("_", " ").title()
        for x in heatmap.columns
    ]

    fig = px.imshow(
        heatmap,
        text_auto=".3f",
        aspect="auto",
        color_continuous_scale=(
            "Viridis" if metric == "absolute_sensitivity"
            else "RdBu_r"
        ),
        color_continuous_midpoint=(
            None if metric == "absolute_sensitivity"
            else 0
        ),
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=550,
        title=selected_metric,
        xaxis_title="Affected Indicator",
        yaxis_title="Shock Source"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Economic Shock Influence Ranking")

    spillovers = matrix[
        matrix["source"] != matrix["target"]
    ]

    ranking = (
        spillovers.groupby("source")["absolute_sensitivity"]
        .sum()
        .reset_index()
        .sort_values("absolute_sensitivity")
    )

    fig = px.bar(
        ranking,
        x="absolute_sensitivity",
        y="source",
        orientation="h",
        text_auto=".3f",
        template="plotly_dark"
    )

    fig.update_traces(marker_color="#22D3EE")

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=400,
        xaxis_title="Standardized Spillover Strength",
        yaxis_title=""
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Shock Magnitude Analysis")

    left, right = st.columns(2)

    with left:

        source = st.selectbox(
            "Shock Source",
            indicators,
            format_func=lambda x: x.replace("_", " ").title()
        )

    with right:

        target = st.selectbox(
            "Affected Indicator",
            indicators,
            index=3,
            format_func=lambda x: x.replace("_", " ").title()
        )

    filtered = shocks[
        (shocks["source"] == source) &
        (shocks["target"] == target)
    ].sort_values("shock_std")

    fig = px.line(
        filtered,
        x="shock_std",
        y="cumulative_response",
        markers=True,
        template="plotly_dark"
    )

    fig.update_traces(
        line_color="#22D3EE",
        line_width=3
    )

    fig.add_hline(y=0, line_dash="dash")
    fig.add_vline(x=0, line_dash="dash")

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=450,
        xaxis_title="Shock Magnitude (Standard Deviations)",
        yaxis_title="Cumulative Response (pp)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed Sensitivity Results")

    st.dataframe(
        filtered.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Sensitivity Report",
        shocks.to_csv(index=False),
        file_name="economic_sensitivity.csv",
        mime="text/csv"
    )

    st.info(
        "Sensitivity measures standardized statistical "
        "responses. The linear VAR model produces "
        "proportional responses to shock magnitudes "
        "and does not identify nonlinear tipping points."
    )
