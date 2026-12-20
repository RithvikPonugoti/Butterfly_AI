import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@st.cache_data
def load_scenarios():

    results = pd.read_csv(
        ROOT / "reports/scenario_predictions.csv"
    )

    summary = pd.read_csv(
        ROOT / "reports/scenario_summary.csv"
    )

    ranking = pd.read_csv(
        ROOT / "reports/scenario_ranking.csv"
    )

    return results, summary, ranking


def show_scenarios():

    st.title("🌍 Global Crisis Scenario Comparison")

    st.caption(
        "Compare hypothetical economic shocks "
        "and their simulated ripple effects."
    )

    results, summary, ranking = load_scenarios()

    scenarios = results["scenario"].unique().tolist()

    indicators = results["indicator"].unique().tolist()

    selected = st.multiselect(
        "Select Economic Scenarios",
        scenarios,
        default=scenarios
    )

    if not selected:

        st.warning("Select at least one scenario.")
        return

    indicator = st.selectbox(
        "Affected Economic Indicator",
        indicators,
        format_func=lambda x:
            x.replace("_", " ").title()
    )

    filtered = results[
        results["scenario"].isin(selected)
    ]

    ranked = ranking[
        ranking["scenario"].isin(selected)
    ].sort_values(
        "standardized_spillover_score",
        ascending=False
    )

    a, b, c = st.columns(3)

    a.metric(
        "Selected Scenarios",
        len(selected)
    )

    b.metric(
        "Simulation Horizon",
        f"{filtered['month'].max()} months"
    )

    c.metric(
        "Highest Spillover Score",
        f"{ranked.iloc[0]['standardized_spillover_score']:.3f}"
    )

    st.divider()

    st.subheader("Selected Scenario Profiles")

    columns = st.columns(3)

    for i, row in enumerate(ranked.itertuples()):

        with columns[i % 3]:

            st.metric(
                row.scenario,
                f"{row.shock:+g} pp"
            )

            st.caption(
                row.source.replace("_", " ").title()
            )

    st.subheader("Economic Response Comparison")

    comparison = filtered[
        filtered["indicator"] == indicator
    ].sort_values("month")

    fig = px.line(
        comparison,
        x="month",
        y="response",
        color="scenario",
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
        height=500,
        xaxis_title="Months After Shock",
        yaxis_title="Response (pp)",
        legend_title="Economic Scenario",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Economic Spillover Ranking")

    fig = px.bar(
        ranked.sort_values(
            "standardized_spillover_score"
        ),
        x="standardized_spillover_score",
        y="scenario",
        orientation="h",
        text_auto=".3f",
        template="plotly_dark"
    )

    fig.update_traces(
        marker_color="#22D3EE"
    )

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=450,
        xaxis_title="Standardized Spillover Score",
        yaxis_title=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Cross-Scenario Impact Matrix")

    selected_summary = summary[
        summary["scenario"].isin(selected)
    ]

    matrix = selected_summary.pivot(
        index="scenario",
        columns="indicator",
        values="cumulative_response"
    )

    fig = px.imshow(
        matrix,
        text_auto=".3f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=450,
        xaxis_title="Economic Indicator",
        yaxis_title="Scenario"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Cumulative response is the sum of monthly "
        "response deviations, not an exact compounded "
        "price change."
    )

    st.subheader("Detailed Scenario Analysis")

    st.dataframe(
        selected_summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Scenario Comparison",
        filtered.to_csv(index=False),
        file_name="scenario_comparison.csv",
        mime="text/csv"
    )

    st.warning(
        "These are hypothetical stress tests, "
        "not forecasts of actual crises. "
        "Spillover rankings depend on the selected "
        "shock magnitudes and fitted VAR model."
    )
