import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv(
    "data/processed/monthly_changes.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

window = 24
threshold = 2.5

mean = df.shift(1).rolling(window, min_periods=18).mean()
std = df.shift(1).rolling(window, min_periods=18).std()

z_scores = (df - mean) / std.replace(0, float("nan"))

events = []

for column in df.columns:

    shocks = z_scores[column].abs() >= threshold

    for date in df.index[shocks]:

        events.append({
            "date": date,
            "indicator": column,
            "change": df.loc[date, column],
            "z_score": z_scores.loc[date, column],
            "direction": "Positive" if z_scores.loc[date, column] > 0 else "Negative"
        })

events = pd.DataFrame(events, columns=[
    "date", "indicator", "change", "z_score", "direction"
])

events["severity"] = events["z_score"].abs()

events = events.sort_values("severity", ascending=False)

events.to_csv("reports/economic_shocks.csv", index=False)
z_scores.to_csv("data/processed/z_scores.csv")

plt.style.use("dark_background")

fig, axes = plt.subplots(3, 2, figsize=(17, 12))

for ax, column in zip(axes.flatten(), df.columns):

    scores = z_scores[column]
    shocks = scores.abs() >= threshold

    ax.plot(scores.index, scores, color="#00D4FF", linewidth=1)

    ax.scatter(
        scores.index[shocks],
        scores[shocks],
        color="#FF4444",
        s=25,
        zorder=5
    )

    ax.axhline(threshold, color="red", linestyle="--", alpha=0.5)
    ax.axhline(-threshold, color="red", linestyle="--", alpha=0.5)
    ax.axhline(0, color="white", alpha=0.2)

    ax.set_title(column.replace("_", " ").title())
    ax.set_ylabel("Z-score")
    ax.grid(alpha=0.1)

fig.suptitle(
    "BUTTERFLY AI | Economic Shock Detection",
    fontsize=22,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

output = Path("reports/figures")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(output / "economic_shocks.png", dpi=200)
plt.close(fig)

print("\nBUTTERFLY AI - ECONOMIC SHOCK DETECTION")
print("\nTotal shocks detected:", len(events))

print("\nShocks by indicator:")
print(events["indicator"].value_counts().to_string())

print("\nTop 15 strongest economic shocks:")
print(events.head(15).round(3).to_string(index=False))

print("\nShock detection completed successfully!")
