import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv(
    "data/processed/economic_indicators.csv",
    parse_dates=["date"],
    index_col="date"
)

plt.style.use("dark_background")

output = Path("reports/figures")
output.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(3, 2, figsize=(16, 12))

indicators = {
    "crude_oil": ("WTI Crude Oil", "USD / Barrel", "#00D4FF"),
    "brent_oil": ("Brent Crude Oil", "USD / Barrel", "#FFB347"),
    "usd_inr": ("USD / INR", "INR per USD", "#00FF9D"),
    "consumer_price_index": ("US Consumer Price Index", "Index", "#FF6B9D"),
    "unemployment": ("US Unemployment Rate", "Percentage", "#FF5555"),
    "interest_rate": ("US Federal Funds Rate", "Percentage", "#B388FF")
}

for ax, (column, config) in zip(axes.flatten(), indicators.items()):

    title, ylabel, color = config

    ax.plot(df.index, df[column], color=color, linewidth=1.5)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.15)

fig.suptitle(
    "BUTTERFLY AI | Global Economic Intelligence",
    fontsize=22,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    output / "economic_overview.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Economic overview generated successfully!")
print("\nDescriptive statistics:\n")
print(df.describe().round(2).to_string())

print("\nMissing observation dates:")
print(df[df.isna().any(axis=1)].to_string())

print("\nChart saved: reports/figures/economic_overview.png")
