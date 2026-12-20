import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

old = pd.read_csv(
    "data/processed/ml_dataset.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

df = pd.read_csv(
    "data/processed/ml_dataset_v2.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

val_start = old.index[int(len(old) * 0.70)]
test_start = old.index[int(len(old) * 0.85)]

targets = [c for c in df.columns if c.startswith("target_")]
features = [c for c in df.columns if c not in targets]

train = df.loc[
    df.index < val_start - pd.DateOffset(months=1)
]

validation = df.loc[
    (df.index >= val_start) &
    (df.index < test_start - pd.DateOffset(months=1))
]

X_train = train[features]
X_val = validation[features]

alphas = [0.1, 1, 10, 100, 1000, 10000]

results = []

for target in targets:

    indicator = target.replace("target_", "")
    actual = validation[target]

    baselines = {
        "Zero Change": np.zeros(len(validation)),
        "Persistence": validation[f"{indicator}_lag_1"].values,
        "Historical Mean": np.full(
            len(validation), train[target].mean()
        )
    }

    baseline_errors = {
        name: mean_absolute_error(actual, pred)
        for name, pred in baselines.items()
    }

    best_baseline = min(
        baseline_errors, key=baseline_errors.get
    )

    baseline_mae = baseline_errors[best_baseline]

    best_mae = float("inf")
    best_model = None
    best_alpha = None
    best_prediction = None

    for alpha in alphas:

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha))
        ])

        model.fit(X_train, train[target])

        predicted = model.predict(X_val)

        mae = mean_absolute_error(actual, predicted)

        if mae < best_mae:

            best_mae = mae
            best_model = model
            best_alpha = alpha
            best_prediction = predicted

    improvement = (
        (1 - best_mae / baseline_mae) * 100
        if baseline_mae > 0 else np.nan
    )

    results.append({
        "indicator": indicator,
        "alpha": best_alpha,
        "MAE": best_mae,
        "RMSE": np.sqrt(mean_squared_error(
            actual, best_prediction
        )),
        "R2": r2_score(actual, best_prediction),
        "directional_accuracy": np.mean(
            np.sign(actual.values) ==
            np.sign(best_prediction)
        ) * 100,
        "best_baseline": best_baseline,
        "baseline_MAE": baseline_mae,
        "improvement_pct": improvement
    })

    joblib.dump(
        best_model,
        f"models/ridge_v2_{indicator}.joblib"
    )

report = pd.DataFrame(results)

report.to_csv(
    "reports/ridge_v2_results.csv",
    index=False
)

print("\nBUTTERFLY AI - RIDGE REGRESSION V2\n")

print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Validation start:", val_start.date())
print("Reserved test start:", test_start.date())
print("Input features:", len(features))

print("\nOPTIMIZED MODEL PERFORMANCE\n")
print(report.round(4).to_string(index=False))

print("\nModels outperforming baseline:",
      (report["improvement_pct"] > 0).sum(),
      "/", len(targets))

print("\nRidge Regression V2 completed successfully!")
