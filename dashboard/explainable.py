import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@st.cache_data
def load_importance():
    return pd.read_csv(
        ROOT / "reports/explainable_ai.csv"
    )

def show_explainable():

    st.title("💡 Explainable AI")
    st.caption("Understand economic forecasting features.")

    report = load_importance()

    models = {
        "crude_oil": "Ridge",
        "brent_oil": "Ridge",
        "inflation": "Random Forest"
    }

    left, right = st.columns(2)

    with left:
        selected = st.selectbox(
            "Economic Indicator",
            report["indicator"].unique(),
            format_func=lambda x: x.replace("_", " ").title()
        )

    with right:
        top_n = st.slider("Number of Features", 5, 30, 10)

    data = report[
        report["indicator"] == selected
    ].sort_values("importance", ascending=False)

    a, b, c, d = st.columns(4)

    a.metric("Forecasting Model", models[selected])
    b.metric("Input Features", len(data))
    c.metric("Positive Importance", int((data["importance"] > 0).sum()))
    d.metric("Permutation Repeats", 30)

    st.divider()
    st.subheader("Feature Importance Ranking")

    top = data.head(top_n).sort_values("importance").copy()

    top["Direction"] = top["importance"].apply(
        lambda x: "Positive" if x >= 0 else "Negative"
    )

    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        color="Direction",
        error_x="importance_std",
        color_discrete_map={
            "Positive": "#22D3EE",
            "Negative": "#FF6384"
        },
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=max(450, top_n * 28),
        xaxis_title="Increase in Validation MAE",
        yaxis_title="Economic Feature"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key Model Insights")

    best = data.iloc[0]

    if best["importance"] > 0:
        st.info(
            f"Highest positive importance: {best['feature']} | "
            f"MAE increase: {best['importance']:.6f}"
        )
    else:
        st.warning("No positive feature importance was observed.")

    st.subheader("Feature Importance Heatmap")

    matrix = report.pivot(
        index="feature",
        columns="indicator",
        values="importance"
    )

    fig = px.imshow(
        matrix,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=850
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Importance scores are not normalized across indicators."
    )

    st.subheader("Detailed Feature Analysis")

    st.dataframe(
        data.round(6),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Explainability Report",
        data.to_csv(index=False),
        file_name=f"{selected}_explainability.csv",
        mime="text/csv"
    )

    st.warning(
        "Feature importance measures model reliance, "
        "not economic causality. Correlated features "
        "and time-series shuffling may affect results."
    )

    st.caption(
        "Zero-change baseline models have no input feature importance."
    )
