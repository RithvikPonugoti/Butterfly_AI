import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv(
    "data/processed/ml_dataset.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

targets = [
    col for col in df.columns
    if col.startswith("target_")
]

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = df.iloc[:train_end]
validation = df.iloc[train_end:val_end]
test = df.iloc[val_end:]

results = []

for target in targets:

    indicator = target.replace("target_", "")
    actual = validation[target]

    predictions = {
        "Zero Change": np.zeros(len(validation)),
        "Persistence": validation[f"{indicator}_lag_1"].values,
        "Historical Mean": np.full(
            len(validation),
            train[target].mean()
        )
    }

    for model, predicted in predictions.items():

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(actual, predicted)

        direction = np.mean(
            np.sign(actual.values) == np.sign(predicted)
        ) * 100

        results.append({
            "indicator": indicator,
            "model": model,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "directional_accuracy": direction
        })

report = pd.DataFrame(results)

report.to_csv(
    "reports/baseline_results.csv",
    index=False
)

print("\nBUTTERFLY AI - BASELINE MODELS\n")

print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Testing observations:", len(test))

print("\nBASELINE PERFORMANCE\n")
print(report.round(4).to_string(index=False))

best = report.loc[
    report.groupby("indicator")["MAE"].idxmin()
]

print("\nBEST BASELINE FOR EACH INDICATOR\n")
print(best.round(4).to_string(index=False))

print("\nBaseline evaluation completed successfully!")
