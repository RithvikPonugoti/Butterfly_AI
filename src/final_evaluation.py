import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv(
    "data/processed/ml_dataset_v2.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

validation = pd.read_csv(
    "reports/walk_forward_results.csv"
)

winners = validation.loc[
    validation.groupby("indicator")["MAE"].idxmin()
].set_index("indicator")

baseline_names = [
    "Zero Change",
    "Persistence",
    "Historical Mean"
]

baseline_results = validation[
    validation["model"].isin(baseline_names)
]

baseline_winners = baseline_results.loc[
    baseline_results.groupby("indicator")["MAE"].idxmin()
].set_index("indicator")

targets = [c for c in df.columns if c.startswith("target_")]
features = [c for c in df.columns if c not in targets]

test = df.loc["2022-01-01":]

results = []

def build_model(name):

    if name == "Ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10000))
        ])

    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=2,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=2
        )

    return None

def predict(name, train, date, target):

    indicator = target.replace("target_", "")

    if name == "Zero Change":
        return 0.0

    if name == "Historical Mean":
        return train[target].mean()

    if name == "Persistence":
        return df.loc[date, f"{indicator}_lag_1"]

    model = build_model(name)

    model.fit(train[features], train[target])

    return model.predict(df.loc[[date], features])[0]

for date in test.index:

    train = df.loc[
        df.index < date - pd.DateOffset(months=2)
    ]

    print("Testing:", date.date(), flush=True)

    for target in targets:

        indicator = target.replace("target_", "")

        selected = winners.loc[indicator, "model"]

        baseline = baseline_winners.loc[
            indicator, "model"
        ]

        predicted = predict(
            selected, train, date, target
        )

        benchmark = predict(
            baseline, train, date, target
        )

        results.append({
            "date": date + pd.DateOffset(months=1),
            "indicator": indicator,
            "model": selected,
            "baseline": baseline,
            "actual": df.loc[date, target],
            "predicted": predicted,
            "baseline_prediction": benchmark
        })

predictions = pd.DataFrame(results)

predictions.to_csv(
    "reports/final_predictions.csv",
    index=False
)

metrics = []

for indicator, group in predictions.groupby("indicator"):

    actual = group["actual"]
    predicted = group["predicted"]

    mae = mean_absolute_error(actual, predicted)

    baseline_mae = mean_absolute_error(
        actual, group["baseline_prediction"]
    )

    metrics.append({
        "indicator": indicator,
        "model": group["model"].iloc[0],
        "MAE": mae,
        "RMSE": np.sqrt(mean_squared_error(
            actual, predicted
        )),
        "R2": r2_score(actual, predicted),
        "directional_accuracy": np.mean(
            np.sign(actual) == np.sign(predicted)
        ) * 100,
        "baseline_MAE": baseline_mae,
        "improvement_pct": (
            (1 - mae / baseline_mae) * 100
            if baseline_mae > 0 else np.nan
        )
    })

report = pd.DataFrame(metrics)

report.to_csv(
    "reports/final_test_results.csv",
    index=False
)

plt.style.use("dark_background")

fig, axes = plt.subplots(3, 2, figsize=(18, 12))

for ax, (indicator, group) in zip(
    axes.flatten(),
    predictions.groupby("indicator")
):

    ax.plot(
        group["date"],
        group["actual"],
        color="#00D4FF",
        label="Actual"
    )

    ax.plot(
        group["date"],
        group["predicted"],
        color="#FFB347",
        linestyle="--",
        label="Predicted"
    )

    ax.set_title(indicator.replace("_", " ").upper())
    ax.legend()
    ax.grid(alpha=0.15)

fig.suptitle(
    "BUTTERFLY AI | Unseen Test Performance",
    fontsize=23,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig(
    "reports/figures/final_test_performance.png",
    dpi=200
)

plt.close(fig)

registry = {}

for target in targets:

    indicator = target.replace("target_", "")
    name = winners.loc[indicator, "model"]

    registry[indicator] = {"model": name}

    model = build_model(name)

    if model is not None:

        model.fit(df[features], df[target])

        path = f"models/final_{indicator}.joblib"

        joblib.dump(model, path)

        registry[indicator]["path"] = path

with open("models/model_registry.json", "w") as f:
    json.dump(registry, f, indent=4)

print("\nBUTTERFLY AI - FINAL TEST EVALUATION\n")

print("Test observations:", len(test))

print("\nFINAL MODEL PERFORMANCE\n")
print(report.round(4).to_string(index=False))

print("\nFinal model registry:")
print(json.dumps(registry, indent=4))

print("\nFinal evaluation completed successfully!")
