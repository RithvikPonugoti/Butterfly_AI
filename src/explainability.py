import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv(
    "data/processed/ml_dataset_v2.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

targets = [
    c for c in df.columns
    if c.startswith("target_")
]

features = [
    c for c in df.columns
    if c not in targets
]

train = df.loc[:"2018-03-01"]

validation = df.loc[
    "2018-06-01":"2021-11-01"
]

models = {
    "crude_oil": Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10000))
    ]),

    "brent_oil": Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10000))
    ]),

    "inflation": RandomForestRegressor(
        n_estimators=100,
        max_depth=2,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=2
    )
}

results = []

for indicator, model in models.items():

    print("Explaining:", indicator, flush=True)

    target = f"target_{indicator}"

    model.fit(
        train[features],
        train[target]
    )

    importance = permutation_importance(
        model,
        validation[features],
        validation[target],
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=42,
        n_jobs=2
    )

    for feature, mean, std in zip(
        features,
        importance.importances_mean,
        importance.importances_std
    ):

        results.append({
            "indicator": indicator,
            "feature": feature,
            "importance": mean,
            "importance_std": std
        })

report = pd.DataFrame(results)

report = report.sort_values(
    ["indicator", "importance"],
    ascending=[True, False]
)

report.to_csv(
    "reports/explainable_ai.csv",
    index=False
)

plt.style.use("dark_background")

fig, axes = plt.subplots(
    1, 3, figsize=(22, 8)
)

for ax, (indicator, group) in zip(
    axes,
    report.groupby("indicator")
):

    top = group.head(10).sort_values(
        "importance"
    )

    colors = [
        "#00D4FF" if value >= 0
        else "#FF6384"
        for value in top["importance"]
    ]

    ax.barh(
        top["feature"],
        top["importance"],
        xerr=top["importance_std"],
        color=colors,
        alpha=0.85,
        capsize=3
    )

    ax.axvline(
        0,
        color="white",
        alpha=0.4
    )

    ax.set_title(
        indicator.replace("_", " ").upper(),
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Increase in validation MAE")

    ax.grid(axis="x", alpha=0.15)

fig.suptitle(
    "BUTTERFLY AI | Explainable Intelligence",
    fontsize=25,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

fig.savefig(
    "reports/figures/explainable_ai.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\nBUTTERFLY AI - EXPLAINABLE AI\n")

print("Models explained:", len(models))
print("Features per model:", len(features))
print("Permutation repetitions: 30")

for indicator, group in report.groupby("indicator"):

    print(f"\nTOP 5 FEATURES - {indicator.upper()}\n")

    print(
        group.head(5)
        .round(6)
        .to_string(index=False)
    )

print("\nExplainability analysis completed successfully!")
