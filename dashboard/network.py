import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
import joblib

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@st.cache_resource
def load_model():
    return joblib.load(
        ROOT / "models/var_model.joblib"
    )

def show_network():

    st.title("🌐 Economic Ripple Network")

    st.caption(
        "Explore standardized lagged relationships "
        "between economic indicators."
    )

    model = load_model()

    indicators = list(model.names)

    std = np.asarray(model.endog).std(
        axis=0, ddof=1
    )

    threshold = st.slider(
        "Minimum Relationship Strength",
        0.0, 1.0, 0.10, 0.01
    )

    relationship = st.radio(
        "Relationship Type",
        ["All", "Positive", "Negative"],
        horizontal=True
    )

    graph = nx.DiGraph()

    graph.add_nodes_from(indicators)

    rows = []

    for i, target in enumerate(indicators):

        for j, source in enumerate(indicators):

            if source == target:
                continue

            value = (
                model.coefs[0, i, j]
                * std[j] / std[i]
            )

            if abs(value) < threshold or value == 0:
                continue

            if relationship == "Positive" and value < 0:
                continue

            if relationship == "Negative" and value > 0:
                continue

            graph.add_edge(
                source,
                target,
                coefficient=value,
                weight=abs(value)
            )

            rows.append({
                "Source": source,
                "Target": target,
                "Coefficient": value,
                "Strength": abs(value)
            })

    a, b, c = st.columns(3)

    a.metric("Economic Nodes", len(indicators))

    b.metric(
        "Active Relationships",
        graph.number_of_edges()
    )

    c.metric(
        "Network Density",
        f"{nx.density(graph):.2%}"
    )

    positions = nx.circular_layout(graph)

    fig = go.Figure()

    for source, target, attributes in graph.edges(data=True):

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        value = attributes["coefficient"]

        color = (
            "#2DD4BF" if value > 0
            else "#FF6384"
        )

        start = np.array([x0, y0])
        end = np.array([x1, y1])

        delta = end - start

        perpendicular = np.array(
            [-delta[1], delta[0]]
        )

        control = (
            (start + end) / 2
            + 0.15 * perpendicular
        )

        t = np.linspace(0.12, 0.88, 30)

        curve = np.array([
            (1-u)**2 * start
            + 2*(1-u)*u * control
            + u**2 * end
            for u in t
        ])

        fig.add_trace(go.Scatter(
            x=curve[:, 0],
            y=curve[:, 1],
            mode="lines",
            line=dict(
                color=color,
                width=1 + 5 * abs(value)
            ),
            hoverinfo="text",
            text=(
                f"{source} → {target}"
                f"<br>Coefficient: {value:.4f}"
            ),
            showlegend=False
        ))

        fig.add_annotation(
            x=curve[-1, 0],
            y=curve[-1, 1],
            ax=curve[-3, 0],
            ay=curve[-3, 1],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowcolor=color,
            arrowwidth=2
        )

    ranking = []

    for node in indicators:

        outgoing = sum(
            d["weight"]
            for _, _, d in graph.out_edges(
                node, data=True
            )
        )

        incoming = sum(
            d["weight"]
            for _, _, d in graph.in_edges(
                node, data=True
            )
        )

        ranking.append({
            "Indicator": node,
            "Outgoing Strength": outgoing,
            "Incoming Strength": incoming,
            "Outgoing Connections": graph.out_degree(node),
            "Incoming Connections": graph.in_degree(node)
        })

    ranking = pd.DataFrame(ranking)

    fig.add_trace(go.Scatter(
        x=[positions[n][0] for n in indicators],
        y=[positions[n][1] for n in indicators],
        mode="markers+text",
        text=[
            n.replace("_", " ").title()
            for n in indicators
        ],
        textposition="top center",
        marker=dict(
            size=[
                35 + 25 * v
                for v in ranking["Outgoing Strength"]
            ],
            color="#123B60",
            line=dict(
                color="#22D3EE",
                width=3
            )
        ),
        hovertext=[
            f"Outgoing strength: {v:.4f}"
            for v in ranking["Outgoing Strength"]
        ],
        hoverinfo="text",
        showlegend=False
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080F1E",
        plot_bgcolor="#080F1E",
        height=650,
        xaxis=dict(
            visible=False,
            range=[-1.5, 1.5]
        ),
        yaxis=dict(
            visible=False,
            range=[-1.5, 1.5],
            scaleanchor="x"
        ),
        margin=dict(l=30, r=30, t=30, b=30)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Green: Positive | Red: Negative | "
        "Edge thickness: Relationship strength | "
        "Node size: Outgoing strength"
    )

    st.subheader("Economic Influence Ranking")

    ranking = ranking.sort_values(
        "Outgoing Strength",
        ascending=False
    )

    st.dataframe(
        ranking.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Economic Relationships")

    report = pd.DataFrame(
        rows,
        columns=[
            "Source",
            "Target",
            "Coefficient",
            "Strength"
        ]
    ).sort_values(
        "Strength",
        ascending=False
    )

    st.dataframe(
        report.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Network Relationships",
        report.to_csv(index=False),
        file_name="economic_network.csv",
        mime="text/csv"
    )

    st.info(
        "Network connections represent standardized "
        "lag-one VAR coefficients, not proven "
        "causal relationships."
    )
