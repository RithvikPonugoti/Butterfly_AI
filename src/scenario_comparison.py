import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from shock_simulator import simulate_shock

scenarios = {
    "Global Energy Crisis": ("crude_oil", 30),
    "Oil Market Crash": ("crude_oil", -40),
    "Currency Crisis": ("usd_inr", 10),
    "Inflation Crisis": ("inflation", 2),
    "Employment Crisis": ("unemployment", 3),
    "Monetary Tightening": ("interest_rate", 1)
}

model = joblib.load("models/var_model.joblib")

indicators = list(model.names)

std = pd.Series(
    np.asarray(model.endog).std(axis=0, ddof=1),
    index=indicators
)

if (std <= 0).any():
    raise ValueError("Invalid standard deviations")

all_results = []
summary = []
ranking = []

for scenario, (source, shock) in scenarios.items():

    print("Simulating:", scenario, flush=True)

    result = simulate_shock(source, shock, 12)

    normalized = result.div(std, axis=1)

    spillovers = normalized.drop(columns=[source])

    score = spillovers.iloc[1:].abs().sum().sum()

    ranking.append({
        "scenario": scenario,
        "source": source,
        "shock": shock,
        "standardized_spillover_score": score
    })

    for indicator in result.columns:

        values = result[indicator]

        peak_month = values.abs().idxmax()

        summary.append({
            "scenario": scenario,
            "indicator": indicator,
            "peak_impact": values.loc[peak_month],
            "peak_month": peak_month,
            "cumulative_response": values.sum(),
            "final_impact": values.iloc[-1]
        })

        for month, value in values.items():

            all_results.append({
                "scenario": scenario,
                "source": source,
                "shock": shock,
                "month": month,
                "indicator": indicator,
                "response": value,
                "standardized_response":
                    normalized.loc[month, indicator]
            })

results = pd.DataFrame(all_results)

summary = pd.DataFrame(summary)

ranking = pd.DataFrame(ranking).sort_values(
    "standardized_spillover_score",
    ascending=False
)

results.to_csv(
    "reports/scenario_predictions.csv",
    index=False
)

summary.to_csv(
    "reports/scenario_summary.csv",
    index=False
)

ranking.to_csv(
    "reports/scenario_ranking.csv",
    index=False
)

plt.style.use("dark_background")

fig, axes = plt.subplots(3, 2, figsize=(18, 13))

for ax, indicator in zip(axes.flatten(), indicators):

    subset = results[
        results["indicator"] == indicator
    ]

    for scenario, group in subset.groupby("scenario"):

        ax.plot(
            group["month"],
            group["response"],
            linewidth=2,
            label=scenario
        )

    ax.axhline(
        0, color="white",
        linestyle="--", alpha=0.3
    )

    ax.set_title(
        indicator.replace("_", " ").upper()
    )

    ax.set_xlabel("Months after shock")
    ax.set_ylabel("Response (pp)")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=7)

fig.suptitle(
    "BUTTERFLY AI | Global Scenario Comparison",
    fontsize=24,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    "reports/figures/scenario_comparison.png",
    dpi=200
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(13, 7))

ordered = ranking.sort_values(
    "standardized_spillover_score"
)

bars = ax.barh(
    ordered["scenario"],
    ordered["standardized_spillover_score"],
    color="#00D4FF"
)

ax.bar_label(bars, fmt="%.2f", padding=5)

ax.set_title(
    "BUTTERFLY AI | Economic Spillover Ranking",
    fontsize=22,
    fontweight="bold"
)

ax.set_xlabel("Standardized cumulative spillover score")

ax.grid(axis="x", alpha=0.15)

ax.margins(x=0.15)

fig.tight_layout()

fig.savefig(
    "reports/figures/scenario_ranking.png",
    dpi=200
)

plt.close(fig)

print("\nBUTTERFLY AI - SCENARIO COMPARISON\n")

print("Scenarios simulated:", len(scenarios))
print("Economic indicators:", len(indicators))
print("Simulation records:", len(results))

print("\nECONOMIC SCENARIO RANKING\n")

print(ranking.round(4).to_string(index=False))

print("\nScenario comparison completed successfully!")
