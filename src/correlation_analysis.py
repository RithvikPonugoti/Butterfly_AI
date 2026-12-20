import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv(
    "data/processed/economic_indicators.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

changes = pd.DataFrame(index=df.index)

for col in ["crude_oil", "brent_oil", "usd_inr"]:
    changes[col] = df[col].pct_change(fill_method=None) * 100

changes["inflation"] = (
    df["consumer_price_index"].pct_change(fill_method=None) * 100
)

changes["unemployment"] = df["unemployment"].diff()
changes["interest_rate"] = df["interest_rate"].diff()

correlation = changes.corr()

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    square=True,
    ax=ax
)

ax.set_title(
    "BUTTERFLY AI | Economic Correlation Matrix",
    fontsize=17,
    fontweight="bold",
    pad=20
)

fig.tight_layout()

output = Path("reports/figures")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "correlation_matrix.png", dpi=200)
plt.close(fig)

changes.to_csv("data/processed/monthly_changes.csv")
correlation.to_csv("reports/correlation_matrix.csv")

print("\nBUTTERFLY AI - CORRELATION ANALYSIS\n")
print(correlation.round(3).to_string())

print("\nRelationships with crude oil:")
print(correlation["crude_oil"].drop("crude_oil")
      .sort_values(ascending=False).to_string())

print("\nAnalysis completed successfully!")
