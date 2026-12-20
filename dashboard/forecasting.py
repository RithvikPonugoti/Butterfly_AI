import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def show_forecasting():

    st.title("🧠 AI Forecasting")

    st.caption(
        "Historical out-of-sample forecasting performance"
    )

    predictions = pd.read_csv(
        ROOT / "reports/final_predictions.csv",
        parse_dates=["date"]
    )

    metrics = pd.read_csv(
        ROOT / "reports/final_test_results.csv"
    )

    selected = st.selectbox(
        "Select Economic Indicator",
        predictions["indicator"].unique(),
        format_func=lambda x:
            x.replace("_", " ").title()
    )

    data = predictions[
        predictions["indicator"] == selected
    ].sort_values("date")

    performance = metrics[
        metrics["indicator"] == selected
    ].iloc[0]

    st.subheader(
        f"Selected Model: {performance['model']}"
    )

    a, b, c, d = st.columns(4)

    a.metric("MAE", f"{performance['MAE']:.4f}")

    b.metric("RMSE", f"{performance['RMSE']:.4f}")

    c.metric("R² Score", f"{performance['R2']:.4f}")

    d.metric(
        "Directional Accuracy",
        f"{performance['directional_accuracy']:.2f}%"
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=data["date"],
        y=data["actual"],
        name="Actual",
        line=dict(color="#22D3EE", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=data["date"],
        y=data["predicted"],
        name="Model Prediction",
        line=dict(color="#A78BFA", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=data["date"],
        y=data["baseline_prediction"],
        name="Baseline",
        line=dict(color="#FBBF24", dash="dash")
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=500,
        title="Actual vs Predicted Economic Changes",
        xaxis_title="Target Date",
        yaxis_title="Monthly Change",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model vs Baseline")

    a, b, c = st.columns(3)

    a.metric(
        "Model MAE",
        f"{performance['MAE']:.4f}"
    )

    b.metric(
        "Baseline MAE",
        f"{performance['baseline_MAE']:.4f}"
    )

    c.metric(
        "Improvement",
        f"{performance['improvement_pct']:.2f}%"
    )

    if performance["improvement_pct"] > 0:
        st.success(
            "Selected model outperformed the baseline."
        )

    elif performance["improvement_pct"] < 0:
        st.warning(
            "Baseline outperformed the selected model."
        )

    else:
        st.info(
            "Selected model and baseline performed equally."
        )

    st.subheader("All Model Performance Results")

    st.dataframe(
        metrics.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Historical Predictions")

    st.dataframe(
        data.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Predictions",
        data.to_csv(index=False),
        file_name=f"{selected}_predictions.csv",
        mime="text/csv"
    )

    st.caption(
        "Historical evaluation uses retrospectively "
        "available economic data. Results do not "
        "guarantee future forecasting accuracy."
    )
