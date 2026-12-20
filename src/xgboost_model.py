import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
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

ridge = pd.read_csv(
    "reports/ridge_v2_results.csv"
).set_index("indicator")

forest = pd.read_csv(
    "reports/random_forest_results.csv"
).set_index("indicator")

results = []
importance = []

for target in targets:

    indicator = target.replace("target_", "")

    print("Training:", indicator, flush=True)

    actual = validation[target]

    best_mae = float("inf")
    best_model = None
    best_prediction = None
    best_params = None

    for trees in [50, 100, 200]:

        for depth in [1, 2, 3]:

            for rate in [0.01, 0.05, 0.1]:

                model = XGBRegressor(
                    n_estimators=trees,
                    max_depth=depth,
                    learning_rate=rate,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=1,
                    reg_lambda=10,
                    min_child_weight=5,
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=2,
                    verbosity=0
                )

                model.fit(X_train, train[target])

                predicted = model.predict(X_val)

                mae = mean_absolute_error(
                    actual, predicted
                )

                if mae < best_mae:

                    best_mae = mae
                    best_model = model
                    best_prediction = predicted
                    best_params = (trees, depth, rate)

    baseline_mae = ridge.loc[indicator, "baseline_MAE"]

    results.append({
        "indicator": indicator,
        "model": "XGBoost",
        "trees": best_params[0],
        "depth": best_params[1],
        "learning_rate": best_params[2],
        "MAE": best_mae,
        "RMSE": np.sqrt(mean_squared_error(
            actual, best_prediction
        )),
        "R2": r2_score(actual, best_prediction),
        "directional_accuracy": np.mean(
            np.sign(actual.values) ==
            np.sign(best_prediction)
        ) * 100,
        "baseline_MAE": baseline_mae,
        "ridge_MAE": ridge.loc[indicator, "MAE"],
        "forest_MAE": forest.loc[indicator, "MAE"],
        "improvement_pct": (
            (1 - best_mae / baseline_mae) * 100
            if baseline_mae > 0 else np.nan
        )
    })

    joblib.dump(
        best_model,
        f"models/xgboost_{indicator}.joblib"
    )

    for feature, score in zip(
        features, best_model.feature_importances_
    ):

        importance.append({
            "indicator": indicator,
            "feature": feature,
            "importance": score
        })

report = pd.DataFrame(results)

report.to_csv(
    "reports/xgboost_results.csv",
    index=False
)

pd.DataFrame(importance).to_csv(
    "reports/xgboost_importance.csv",
    index=False
)

print("\nBUTTERFLY AI - XGBOOST\n")

print("Training observations:", len(train))
print("Validation observations:", len(validation))

print("\nMODEL PERFORMANCE\n")
print(report.round(4).to_string(index=False))

print("\nModels outperforming baseline:",
      (report["improvement_pct"] > 0).sum(),
      "/", len(targets))

print("\nModels outperforming Ridge:",
      (report["MAE"] < report["ridge_MAE"]).sum(),
      "/", len(targets))

print("\nModels outperforming Random Forest:",
      (report["MAE"] < report["forest_MAE"]).sum(),
      "/", len(targets))

print("\nXGBoost completed successfully!")
