import pandas as pd
import numpy as np
from pathlib import Path

df = pd.read_csv(
    "data/processed/monthly_changes.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index().asfreq("MS")

z_scores = pd.read_csv(
    "data/processed/z_scores.csv",
    parse_dates=["date"],
    index_col="date"
)

features = {}

lags = [1, 2, 3, 6, 12]
windows = [3, 6, 12]

for col in df.columns:

    series = df[col]

    features[f"{col}_current"] = series

    for lag in lags:
        features[f"{col}_lag_{lag}"] = series.shift(lag)

    for window in windows:
        features[f"{col}_mean_{window}"] = (
            series.rolling(window).mean()
        )

        features[f"{col}_volatility_{window}"] = (
            series.rolling(window).std()
        )

    features[f"{col}_shock"] = z_scores[col]

X = pd.DataFrame(features, index=df.index)

y = df.shift(-1).add_prefix("target_")

dataset = pd.concat([X, y], axis=1)

dataset = dataset.replace([np.inf, -np.inf], np.nan)

original_rows = len(dataset)

dataset = dataset.dropna()

output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

dataset.to_csv(output / "ml_dataset.csv")

print("\nBUTTERFLY AI - FEATURE ENGINEERING\n")

print("Original observations:", original_rows)
print("Usable observations:", len(dataset))
print("Removed observations:", original_rows - len(dataset))
print("Input features:", X.shape[1])
print("Prediction targets:", y.shape[1])
print("Final dataset shape:", dataset.shape)

print("\nFeature names:")
print(X.columns.tolist())

print("\nDataset preview:")
print(dataset.iloc[:5, :8].round(3).to_string())

print("\nML dataset saved successfully!")
