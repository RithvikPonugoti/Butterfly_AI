import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from uncertainty_engine import estimate_uncertainty

@st.cache_data
def run_simulation(source, shock, horizon, simulations):

    return estimate_uncertainty(
        source,
        shock,
        horizon,
        simulations
    )

def show_uncertainty():

    st.title("🎲 Monte Carlo Uncertainty Analysis")

    st.caption(
        "Estimate uncertainty in economic shock responses "
        "using residual bootstrap simulations."
    )

    indicators = [
        "crude_oil",
        "brent_oil",
        "usd_inr",
        "inflation",
        "unemployment",
        "interest_rate"
    ]

    limits = {
        "crude_oil": 50.0,
        "brent_oil": 50.0,
        "usd_inr": 15.0,
        "inflation": 5.0,
        "unemployment": 5.0,
        "interest_rate": 3.0
    }

    with st.form("uncertainty_settings"):

        left, right = st.columns(2)

        with left:

            source = st.selectbox(
                "Shock Source",
                indicators,
                format_func=lambda x:
                    x.replace("_", " ").title()
            )

            shock = st.number_input(
                "Shock Magnitude (pp)",
                value=1.0,
                step=0.5
            )

        with right:

            horizon = st.slider(
                "Simulation Horizon",
                1, 24, 12
            )

            simulations = st.selectbox(
                "Bootstrap Simulations",
                [100, 250, 500, 1000],
                index=2
            )

        submitted = st.form_submit_button(
            "Run Monte Carlo Simulation",
            type="primary"
        )

    if submitted:

        if abs(shock) > limits[source]:

            st.error(
                f"Choose a shock between "
                f"{-limits[source]} and {limits[source]} pp."
            )

            return

        with st.spinner(
            "Running bootstrap simulations..."
        ):

            try:

                report, successful = run_simulation(
                    source,
                    shock,
                    horizon,
                    simulations
                )

            except Exception as error:

                st.error(str(error))
                return

        st.session_state["uncertainty_result"] = (
            report,
            successful,
            simulations,
            source,
            shock,
            horizon
        )

    if "uncertainty_result" not in st.session_state:

        st.info(
            "Configure your scenario and click "
            "Run Monte Carlo Simulation."
        )

        return

    report, successful, requested, used_source, used_shock, used_horizon = (
        st.session_state["uncertainty_result"]
    )

    st.success("Monte Carlo simulation completed.")

    st.caption(
        f"Displayed scenario: {used_source} | "
        f"{used_shock:+g} pp | {used_horizon} months"
    )

    a, b, c, d = st.columns(4)

    a.metric("Requested Runs", requested)

    b.metric("Successful Runs", successful)

    c.metric("Rejected Runs", requested - successful)

    d.metric("Uncertainty Interval", "95%")

    selected = st.selectbox(
        "Affected Economic Indicator",
        indicators,
        index=3,
        format_func=lambda x:
            x.replace("_", " ").title()
    )

    data = report[
        report["indicator"] == selected
    ].sort_values("month")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=data["month"],
        y=data["upper_95"],
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(
        x=data["month"],
        y=data["lower_95"],
        mode="lines",
        fill="tonexty",
        fillcolor="rgba(34,211,238,0.20)",
        line=dict(width=0),
        name="95% Bootstrap Interval"
    ))

    fig.add_trace(go.Scatter(
        x=data["month"],
        y=data["median"],
        mode="lines+markers",
        line=dict(
            color="#22D3EE",
            width=3
        ),
        name="Median Response"
    ))

    fig.add_trace(go.Scatter(
        x=data["month"],
        y=data["point_estimate"],
        mode="lines",
        line=dict(
            color="#FBBF24",
            dash="dash",
            width=2
        ),
        name="Original VAR Estimate"
    ))

    fig.add_hline(
        y=0,
        line_dash="dot",
        line_color="gray"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=550,
        title="Economic Response With Uncertainty",
        xaxis_title="Months After Shock",
        yaxis_title="Response (pp)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("First Month Ripple Effects")

    first_month = report[
        report["month"] == 1
    ]

    st.dataframe(
        first_month.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Complete Uncertainty Results")

    st.dataframe(
        data.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Uncertainty Analysis",
        report.to_csv(index=False),
        file_name="monte_carlo_uncertainty.csv",
        mime="text/csv"
    )

    st.warning(
        "These pointwise bootstrap intervals estimate "
        "model-parameter uncertainty. They are not "
        "prediction intervals for actual future "
        "economic outcomes."
    )
