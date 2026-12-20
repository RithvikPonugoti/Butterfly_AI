import streamlit as st
from sensitivity import show_sensitivity
from explainable import show_explainable
from uncertainty import show_uncertainty
from scenarios import show_scenarios
from network import show_network
from simulator import show_simulator
from forecasting import show_forecasting
import pandas as pd
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="Butterfly AI",
    page_icon="🦋",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
[data-testid="stMetric"] {
    background-color: #111C30;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 12px;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv(
        ROOT / "data/processed/economic_indicators.csv",
        parse_dates=["date"]
    )

df = load_data()

st.sidebar.title("🦋 Butterfly AI")

st.sidebar.caption(
    "One Event. A Thousand Consequences."
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Economic Overview",
        "AI Forecasting",
        "Shock Simulator",
        "Ripple Network",
        "Scenario Comparison",
        "Uncertainty Analysis",
        "Explainable AI",
        "Sensitivity Matrix"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Economic Intelligence Platform"
)

st.sidebar.caption("Version 1.0 | Research Prototype")

if page == "Home":

    st.title("🦋 BUTTERFLY AI")

    st.subheader(
        "One Event. A Thousand Consequences."
    )

    st.write(
        "An economic intelligence platform exploring "
        "how hypothetical shocks propagate across "
        "interconnected economic indicators."
    )

    a, b, c, d = st.columns(4)

    a.metric("Economic Indicators", 6)
    b.metric("Monthly Observations", len(df))
    c.metric("Forecasting Methods", 6)
    d.metric("Crisis Scenarios", 6)

    st.divider()

    st.subheader("Economic Intelligence Overview")

    image = ROOT / "reports/figures/economic_overview.png"

    if image.exists():
        st.image(str(image), use_container_width=True)

    st.subheader("Platform Capabilities")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        - Automated FRED data collection
        - Hybrid machine learning forecasting
        - Economic shock propagation
        - Monte Carlo uncertainty estimation
        """)

    with right:
        st.markdown("""
        - Economic relationship networks
        - Global crisis scenario comparison
        - Explainable AI
        - Economic sensitivity analysis
        """)

    st.info(
        "Research prototype. Simulated responses "
        "represent statistical relationships, "
        "not established causal effects."
    )

elif page == "Economic Overview":

    st.title("Economic Overview")

    st.caption("Historical monthly economic indicators")

    indicators = [
        c for c in df.columns
        if c != "date"
    ]

    selected = st.selectbox(
        "Select economic indicator",
        indicators,
        format_func=lambda x:
            x.replace("_", " ").title()
    )

    years = st.slider(
        "Select year range",
        int(df["date"].dt.year.min()),
        int(df["date"].dt.year.max()),
        (
            int(df["date"].dt.year.min()),
            int(df["date"].dt.year.max())
        )
    )

    filtered = df[
        df["date"].dt.year.between(*years)
    ]

    units = {
        "crude_oil": "USD per barrel",
        "brent_oil": "USD per barrel",
        "usd_inr": "INR per USD",
        "consumer_price_index": "Index",
        "unemployment": "%",
        "interest_rate": "%"
    }

    values = filtered[selected].dropna()

    if values.empty:
        st.warning("No observations available.")
        st.stop()

    a, b, c, d = st.columns(4)

    a.metric("Latest", f"{values.iloc[-1]:.2f}")
    b.metric("Minimum", f"{values.min():.2f}")
    c.metric("Maximum", f"{values.max():.2f}")
    d.metric("Average", f"{values.mean():.2f}")

    fig = px.line(
        filtered,
        x="date",
        y=selected,
        template="plotly_dark",
        labels={
            "date": "Date",
            selected: units.get(selected, "Value")
        },
        title=selected.replace("_", " ").title()
    )

    fig.update_traces(
        line_color="#22D3EE",
        line_width=2
    )

    fig.update_layout(
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111C30",
        height=500,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Historical Data")

    st.dataframe(
        filtered[["date", selected]],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Economic Data",
        filtered[["date", selected]]
        .to_csv(index=False),
        file_name=f"{selected}.csv",
        mime="text/csv"
    )

elif page == "AI Forecasting":

    show_forecasting()

elif page == "Shock Simulator":

    show_simulator()

elif page == "Ripple Network":

    show_network()

elif page == "Scenario Comparison":

    show_scenarios()

elif page == "Uncertainty Analysis":

    show_uncertainty()

elif page == "Explainable AI":

    show_explainable()

elif page == "Sensitivity Matrix":

    show_sensitivity()

else:

    st.title(page)

    st.info(
        "This module will be connected "
        "in the upcoming development steps."
    )
