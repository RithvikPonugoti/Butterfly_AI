import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from shock_simulator import simulate_shock

model = joblib.load("models/var_model.joblib")

indicators = list(model.names)

std = pd.Series(
    np.asarray(model.endog).std(axis=0, ddof=1),
    index=indicators
)

if (std <= 0).any():
    raise ValueError("Invalid standard deviations")

multipliers = [-3, -2, -1, 1, 2, 3]

results = []
sensitivity = []

for source in indicators:

    print("Analyzing:", source, flush=True)

    for multiplier in multipliers:

        shock = multiplier * std[source]

        response = simulate_shock(
            source, shock, 12
        )

        for target in indicators:

            values = response[target]

            peak_month = values.abs().idxmax()

            results.append({
                "source": source,
                "target": target,
                "shock": shock,
                "shock_std": multiplier,
                "peak_response": values.loc[peak_month],
                "peak_month": peak_month,
                "cumulative_response": values.sum()
            })

    response = simulate_shock(
        source, std[source], 12
    )

    for target in indicators:

        standardized = (
            response[target].iloc[1:] / std[target]
        )

        sensitivity.append({
            "source": source,
            "target": target,
            "first_month_response":
                standardized.iloc[0],
            "cumulative_sensitivity":
                standardized.sum(),
            "absolute_sensitivity":
                standardized.abs().sum()
        })

report = pd.DataFrame(results)

matrix = pd.DataFrame(sensitivity)

report.to_csv(
    "reports/shock_sensitivity.csv",
    index=False
)

matrix.to_csv(
    "reports/sensitivity_matrix.csv",
    index=False
)

heatmap = matrix.pivot(
    index="source",
    columns="target",
    values="cumulative_sensitivity"
)

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(13, 10))

sns.heatmap(
    heatmap,
    annot=True,
    fmt=".3f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "BUTTERFLY AI | Economic Sensitivity Matrix",
    fontsize=22,
    fontweight="bold",
    pad=25
)

ax.set_xlabel("Affected indicator")
ax.set_ylabel("Shock source")

plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

fig.tight_layout()

fig.savefig(
    "reports/figures/sensitivity_matrix.png",
    dpi=200
)

plt.close(fig)

spillovers = matrix[
    matrix["source"] != matrix["target"]
]

ranking = (
    spillovers.groupby("source")[
        "absolute_sensitivity"
    ]
    .sum()
    .sort_values(ascending=False)
)

ranking.to_csv(
    "reports/shock_influence_ranking.csv"
)

print("\nBUTTERFLY AI - SENSITIVITY ANALYSIS\n")

print("Economic indicators:", len(indicators))
print("Shock magnitudes:", len(multipliers))
print("Scenarios evaluated:", len(indicators) * len(multipliers))
print("Sensitivity records:", len(report))

print("\nSTANDARDIZED SENSITIVITY MATRIX\n")
print(heatmap.round(4))

print("\nECONOMIC SHOCK INFLUENCE RANKING\n")
print(ranking.round(4))

print("\nSensitivity analysis completed successfully!")
