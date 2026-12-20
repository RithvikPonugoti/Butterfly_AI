import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
from pathlib import Path
import joblib

df = pd.read_csv(
    "data/processed/ml_dataset.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

targets = [c for c in df.columns if c.startswith("target_")]
features = [c for c in df.columns if c not in targets]

X = df[features].shift(1)
y = df[targets]

dataset = pd.concat([X, y], axis=1).dropna()

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = dataset.loc[dataset.index < df.index[train_end]]

validation = dataset.loc[
    (dataset.index >= df.index[train_end]) &
    (dataset.index < df.index[val_end])
]

X_train = train[features]
X_val = validation[features]

alphas = [0.1, 1, 10, 100, 1000]

results = []

Path("models").mkdir(exist_ok=True)

for target in targets:

    indicator = target.replace("target_", "")

    best_mae = float("inf")
    best_model = None
    best_result = None

    for alpha in alphas:

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha))
        ])

        model.fit(X_train, train[target])

        predicted = model.predict(X_val)
        actual = validation[target]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        direction = np.mean(
            np.sign(actual.values) == np.sign(predicted)
        ) * 100

        if mae < best_mae:

            best_mae = mae
            best_model = model

            best_result = {
                "indicator": indicator,
                "model": "Ridge Regression",
                "alpha": alpha,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "directional_accuracy": direction
            }

    results.append(best_result)

    joblib.dump(
        best_model,
        f"models/ridge_{indicator}.joblib"
    )

report = pd.DataFrame(results)

report.to_csv("reports/ridge_results.csv", index=False)

baseline = pd.read_csv("reports/baseline_results.csv")

best_baseline = baseline.groupby("indicator")["MAE"].min()

report["baseline_MAE"] = report["indicator"].map(best_baseline)

report["improvement_pct"] = (
    1 - report["MAE"] / report["baseline_MAE"]
) * 100

report.to_csv("reports/ridge_comparison.csv", index=False)

print("\nBUTTERFLY AI - RIDGE REGRESSION\n")

print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Input features:", len(features))

print("\nMODEL PERFORMANCE\n")
print(report.round(4).to_string(index=False))

print("\nModels outperforming baseline:",
      (report["improvement_pct"] > 0).sum(),
      "/", len(targets))

print("\nRidge Regression completed successfully!")
