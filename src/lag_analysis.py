import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv(
    "data/processed/monthly_changes.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

source = "crude_oil"
targets = [col for col in df.columns if col != source]

results = []

for target in targets:
    for lag in range(13):

        pair = pd.concat(
            [df[source].shift(lag), df[target]],
            axis=1
        ).dropna()

        correlation = pair.iloc[:, 0].corr(pair.iloc[:, 1])

        results.append({
            "source": source,
            "target": target,
            "lag_months": lag,
            "correlation": correlation,
            "observations": len(pair)
        })

results = pd.DataFrame(results)

matrix = results.pivot(
    index="target",
    columns="lag_months",
    values="correlation"
)

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(17, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    "BUTTERFLY AI | Economic Ripple Detection",
    fontsize=20,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Months After Oil Price Change")
ax.set_ylabel("Economic Indicator")

fig.tight_layout()

output = Path("reports/figures")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "lag_heatmap.png", dpi=200)
plt.close(fig)

results.to_csv("reports/lag_analysis.csv", index=False)

delayed = results[results["lag_months"] > 0].copy()

best = delayed.loc[
    delayed.groupby("target")["correlation"]
    .apply(lambda x: x.abs().idxmax())
]

print("\nBUTTERFLY AI - RIPPLE DETECTION\n")
print(matrix.round(3).to_string())

print("\nStrongest delayed relationships:\n")
print(best.round(3).to_string(index=False))

print("\nLag analysis completed successfully!")
