import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@st.cache_resource
def load_model():
    return joblib.load(
        ROOT / "models/var_model.joblib"
    )

def show_simulator():

    st.title("⚡ Economic Shock Simulator")

    st.caption(
        "Explore hypothetical economic ripple effects "
        "using a trained Vector Autoregression model."
    )

    model = load_model()

    indicators = list(model.names)

    labels = {
        "crude_oil": "Crude Oil",
        "brent_oil": "Brent Oil",
        "usd_inr": "USD/INR",
        "inflation": "Inflation",
        "unemployment": "Unemployment",
        "interest_rate": "Interest Rate"
    }

    limits = {
        "crude_oil": 50.0,
        "brent_oil": 50.0,
        "usd_inr": 15.0,
        "inflation": 5.0,
        "unemployment": 5.0,
        "interest_rate": 3.0
    }

    left, right = st.columns(2)

    with left:

        source = st.selectbox(
            "Economic Shock Source",
            indicators,
            format_func=lambda x: labels[x]
        )

        limit = limits[source]

        magnitude = st.slider(
            "Shock Magnitude (percentage points)",
            -limit,
            limit,
            min(30.0, limit),
            step=0.1,
            key=f"shock_{source}"
        )

    with right:

        horizon = st.slider(
            "Simulation Horizon (months)",
            1, 24, 12
        )

        selected = st.multiselect(
            "Affected Indicators",
            indicators,
            default=indicators,
            format_func=lambda x: labels[x]
        )

    shock = np.zeros(len(indicators))

    shock[indicators.index(source)] = magnitude

    matrices = model.ma_rep(maxn=horizon)

    impact = matrices @ shock

    result = pd.DataFrame(
        impact,
        columns=indicators
    )

    result.index.name = "month"

    a, b, c = st.columns(3)

    a.metric(
        "Initial Shock",
        f"{magnitude:+.1f} pp"
    )

    b.metric(
        "Simulation Horizon",
        f"{horizon} months"
    )

    c.metric(
        "Model Stability",
        "Stable" if model.is_stable() else "Unstable"
    )

    st.divider()

    st.subheader("Economic Ripple Effects")

    if selected:

        long = result[selected].reset_index().melt(
            id_vars="month",
            var_name="indicator",
            value_name="response"
        )

        long["indicator"] = (
            long["indicator"].map(labels)
        )

        fig = px.line(
            long,
            x="month",
            y="response",
            color="indicator",
            markers=True,
            template="plotly_dark"
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="gray"
        )

        fig.update_layout(
            paper_bgcolor="#080F1E",
            plot_bgcolor="#111C30",
            height=550,
            xaxis_title="Months After Shock",
            yaxis_title="Response (percentage points)",
            legend_title="Economic Indicator",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning("Select at least one indicator.")

    st.subheader("Individual Economic Responses")

    columns = st.columns(2)

    for i, indicator in enumerate(selected):

        fig = px.line(
            result.reset_index(),
            x="month",
            y=indicator,
            title=labels[indicator],
            template="plotly_dark",
            markers=True
        )

        fig.update_traces(
            line_color="#22D3EE",
            fill="tozeroy"
        )

        fig.add_hline(
            y=0,
            line_dash="dash"
        )

        fig.update_layout(
            paper_bgcolor="#080F1E",
            plot_bgcolor="#111C30",
            height=300,
            xaxis_title="Month",
            yaxis_title="Response (pp)"
        )

        with columns[i % 2]:
            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Economic Impact Summary")

    summary = []

    for indicator in indicators:

        values = result[indicator]

        peak = values.abs().idxmax()

        summary.append({
            "Indicator": labels[indicator],
            "Peak Impact": values.loc[peak],
            "Peak Month": peak,
            "Cumulative Response": values.sum(),
            "Final Impact": values.iloc[-1]
        })

    summary = pd.DataFrame(summary)

    st.dataframe(
        summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Simulation Results",
        result.to_csv(),
        file_name=f"{source}_shock_simulation.csv",
        mime="text/csv"
    )

    st.warning(
        "Hypothetical statistical simulation, "
        "not a causal prediction. Responses are "
        "deviations from a no-shock trajectory. "
        "Extreme shocks may exceed the model's "
        "historical experience."
    )
