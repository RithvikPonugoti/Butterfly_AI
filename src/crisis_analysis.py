import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv(
    "data/processed/economic_indicators.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

events = {
    "Dot-com Recession": ("2001-03", "2001-11"),
    "Financial Crisis": ("2007-12", "2009-06"),
    "Oil Price Collapse": ("2014-06", "2016-02"),
    "COVID-19 Shock": ("2020-02", "2020-06"),
    "Energy Crisis": ("2022-02", "2022-12")
}

results = []

for event, (start, end) in events.items():

    period = df.loc[start:end]
    first = period.iloc[0]
    last = period.iloc[-1]

    results.append({
        "event": event,
        "crude_oil": (last["crude_oil"] / first["crude_oil"] - 1) * 100,
        "brent_oil": (last["brent_oil"] / first["brent_oil"] - 1) * 100,
        "usd_inr": (last["usd_inr"] / first["usd_inr"] - 1) * 100,
        "cpi": (last["consumer_price_index"] / first["consumer_price_index"] - 1) * 100,
        "unemployment": last["unemployment"] - first["unemployment"],
        "interest_rate": last["interest_rate"] - first["interest_rate"]
    })

report = pd.DataFrame(results).set_index("event")

report.to_csv("reports/crisis_analysis.csv")

plt.style.use("dark_background")

fig, axes = plt.subplots(3, 2, figsize=(18, 13))

for ax, column in zip(axes.flatten(), report.columns):

    values = report[column]

    colors = [
        "#00FF9D" if value >= 0 else "#FF5555"
        for value in values
    ]

    ax.barh(values.index, values, color=colors)
    ax.axvline(0, color="white", alpha=0.4)

    unit = "Percentage points" if column in [
        "unemployment", "interest_rate"
    ] else "Percentage change"

    ax.set_title(column.replace("_", " ").upper())
    ax.set_xlabel(unit)
    ax.grid(axis="x", alpha=0.15)

fig.suptitle(
    "BUTTERFLY AI | Historical Crisis Intelligence",
    fontsize=24,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

output = Path("reports/figures")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "crisis_analysis.png", dpi=200)
plt.close(fig)

print("\nBUTTERFLY AI - HISTORICAL CRISIS INTELLIGENCE\n")
print(report.round(2).to_string())
print("\nCrisis analysis completed successfully!")
