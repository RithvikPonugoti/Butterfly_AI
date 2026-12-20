import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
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

ridge = pd.read_csv("reports/ridge_v2_results.csv")
ridge = ridge.set_index("indicator")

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

    for trees in [100, 200]:

        for depth in [2, 4, 6]:

            for leaf in [5, 10, 20]:

                model = RandomForestRegressor(
                    n_estimators=trees,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    random_state=42,
                    n_jobs=-1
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
                    best_params = (trees, depth, leaf)

    baseline_mae = ridge.loc[indicator, "baseline_MAE"]

    results.append({
        "indicator": indicator,
        "model": "Random Forest",
        "trees": best_params[0],
        "depth": best_params[1],
        "min_samples_leaf": best_params[2],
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
        "improvement_pct": (
            (1 - best_mae / baseline_mae) * 100
            if baseline_mae > 0 else np.nan
        )
    })

    joblib.dump(
        best_model,
        f"models/random_forest_{indicator}.joblib"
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
    "reports/random_forest_results.csv",
    index=False
)

pd.DataFrame(importance).to_csv(
    "reports/random_forest_importance.csv",
    index=False
)

print("\nBUTTERFLY AI - RANDOM FOREST\n")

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

print("\nRandom Forest completed successfully!")
