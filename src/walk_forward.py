import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

df = pd.read_csv(
    "data/processed/ml_dataset_v2.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

targets = [c for c in df.columns if c.startswith("target_")]
features = [c for c in df.columns if c not in targets]

validation = df.loc["2018-06-01":"2021-11-01"]

results = []

for date in validation.index:

    train = df.loc[
        df.index < date - pd.DateOffset(months=1)
    ]

    X_train = train[features]
    X_next = df.loc[[date], features]

    print("Evaluating:", date.date(), flush=True)

    for target in targets:

        indicator = target.replace("target_", "")

        y_train = train[target]
        actual = df.loc[date, target]

        predictions = {
            "Zero Change": 0.0,
            "Persistence": df.loc[
                date, f"{indicator}_lag_1"
            ],
            "Historical Mean": y_train.mean()
        }

        models = {
            "Ridge": Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10000))
            ]),

            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                max_depth=2,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=2
            ),

            "XGBoost": XGBRegressor(
                n_estimators=50,
                max_depth=2,
                learning_rate=0.01,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1,
                reg_lambda=10,
                min_child_weight=5,
                random_state=42,
                n_jobs=2,
                verbosity=0
            )
        }

        for name, model in models.items():

            model.fit(X_train, y_train)

            predictions[name] = model.predict(X_next)[0]

        for name, predicted in predictions.items():

            results.append({
                "date": date,
                "indicator": indicator,
                "model": name,
                "actual": actual,
                "predicted": predicted
            })

predictions = pd.DataFrame(results)

predictions.to_csv(
    "reports/walk_forward_predictions.csv",
    index=False
)

metrics = []

for (indicator, model), group in predictions.groupby(
    ["indicator", "model"]
):

    actual = group["actual"]
    predicted = group["predicted"]

    metrics.append({
        "indicator": indicator,
        "model": model,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(
            actual, predicted
        )),
        "R2": r2_score(actual, predicted),
        "directional_accuracy": np.mean(
            np.sign(actual) == np.sign(predicted)
        ) * 100
    })

report = pd.DataFrame(metrics)

report.to_csv(
    "reports/walk_forward_results.csv",
    index=False
)

best = report.loc[
    report.groupby("indicator")["MAE"].idxmin()
]

print("\nBUTTERFLY AI - WALK-FORWARD VALIDATION\n")

print(report.round(4).to_string(index=False))

print("\nBEST MODEL FOR EACH INDICATOR\n")

print(best.round(4).to_string(index=False))

print("\nWalk-forward validation completed successfully!")
