import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import joblib

model = joblib.load("models/var_model.joblib")

indicators = list(model.names)

data = np.asarray(model.endog)

std = data.std(axis=0, ddof=1)

if np.any(std == 0):
    raise ValueError("Constant economic indicator")

graph = nx.DiGraph()

graph.add_nodes_from(indicators)

relationships = []

threshold = 0.10

for i, target in enumerate(indicators):

    for j, source in enumerate(indicators):

        if source == target:
            continue

        coefficient = model.coefs[0, i, j]

        standardized = (
            coefficient * std[j] / std[i]
        )

        if abs(standardized) >= threshold:

            graph.add_edge(
                source,
                target,
                weight=abs(standardized),
                coefficient=standardized
            )

            relationships.append({
                "source": source,
                "target": target,
                "coefficient": coefficient,
                "standardized_coefficient": standardized,
                "strength": abs(standardized),
                "direction": (
                    "Positive"
                    if standardized > 0
                    else "Negative"
                )
            })

report = pd.DataFrame(
    relationships,
    columns=[
        "source",
        "target",
        "coefficient",
        "standardized_coefficient",
        "strength",
        "direction"
    ]
).sort_values("strength", ascending=False)

report.to_csv(
    "reports/ripple_relationships.csv",
    index=False
)

ranking = []

for node in graph.nodes():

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
        "indicator": node,
        "outgoing_connections": graph.out_degree(node),
        "incoming_connections": graph.in_degree(node),
        "outgoing_strength": outgoing,
        "incoming_strength": incoming
    })

ranking = pd.DataFrame(ranking)

ranking = ranking.sort_values(
    "outgoing_strength",
    ascending=False
)

ranking.to_csv(
    "reports/network_influence.csv",
    index=False
)

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(15, 12))

positions = nx.circular_layout(graph)

node_sizes = [
    4500 + 2500 * sum(
        d["weight"]
        for _, _, d in graph.out_edges(
            node, data=True
        )
    )
    for node in graph.nodes()
]

nx.draw_networkx_nodes(
    graph,
    positions,
    node_size=node_sizes,
    node_color="#123B60",
    edgecolors="#00D4FF",
    linewidths=2,
    ax=ax
)

labels = {
    node: node.replace("_", "\n").upper()
    for node in graph.nodes()
}

nx.draw_networkx_labels(
    graph,
    positions,
    labels=labels,
    font_size=11,
    font_weight="bold",
    font_color="white",
    ax=ax
)

for source, target, attributes in graph.edges(data=True):

    coefficient = attributes["coefficient"]

    color = (
        "#2DD4BF"
        if coefficient > 0
        else "#FF6384"
    )

    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=[(source, target)],
        edge_color=color,
        width=1 + 5 * abs(coefficient),
        arrows=True,
        arrowsize=22,
        connectionstyle="arc3,rad=0.15",
        node_size=node_sizes,
        alpha=0.8,
        ax=ax
    )

ax.set_title(
    "BUTTERFLY AI | Economic Ripple Network",
    fontsize=24,
    fontweight="bold",
    pad=30
)

ax.text(
    0.5, -0.04,
    "Green: Positive | Red: Negative | "
    "Thickness: Relationship strength",
    transform=ax.transAxes,
    ha="center",
    fontsize=12
)

ax.margins(0.2)
ax.axis("off")

fig.tight_layout()

fig.savefig(
    "reports/figures/ripple_network.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

nx.write_graphml(
    graph,
    "reports/economic_network.graphml"
)

print("\nBUTTERFLY AI - ECONOMIC RIPPLE NETWORK\n")

print("Economic nodes:", graph.number_of_nodes())
print("Directed relationships:", graph.number_of_edges())
print("Network density:", round(nx.density(graph), 4))

print("\nSTRONGEST ECONOMIC RELATIONSHIPS\n")

print(report.head(10).round(4).to_string(index=False))

print("\nECONOMIC INFLUENCE RANKING\n")

print(ranking.round(4).to_string(index=False))

print("\nEconomic ripple network completed successfully!")
