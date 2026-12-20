import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("reports/baseline_results.csv")

plt.style.use("dark_background")

fig, axes = plt.subplots(3, 2, figsize=(16, 12))

for ax, indicator in zip(
    axes.flatten(), df["indicator"].unique()
):

    subset = df[df["indicator"] == indicator]

    ax.bar(
        subset["model"],
        subset["MAE"],
        color=["#00D4FF", "#FFB347", "#00FF9D"]
    )

    ax.set_title(indicator.replace("_", " ").upper())
    ax.set_ylabel("Mean Absolute Error")
    ax.grid(axis="y", alpha=0.15)

fig.suptitle(
    "BUTTERFLY AI | Baseline Model Benchmark",
    fontsize=22,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    "reports/figures/baseline_comparison.png",
    dpi=200
)

plt.close(fig)

print("Baseline visualization generated successfully!")
