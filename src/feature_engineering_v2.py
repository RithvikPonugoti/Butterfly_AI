import pandas as pd
import numpy as np

df = pd.read_csv(
    "data/processed/monthly_changes.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index().asfreq("MS")

features = {}

for col in df.columns:

    series = df[col].shift(1)

    features[f"{col}_lag_1"] = series
    features[f"{col}_lag_2"] = series.shift(1)
    features[f"{col}_lag_3"] = series.shift(2)

    features[f"{col}_mean_3"] = series.rolling(3).mean()
    features[f"{col}_volatility_6"] = series.rolling(6).std()

X = pd.DataFrame(features, index=df.index)

y = df.shift(-1).add_prefix("target_")

dataset = pd.concat([X, y], axis=1)

dataset = dataset.replace(
    [np.inf, -np.inf], np.nan
).dropna()

dataset.to_csv("data/processed/ml_dataset_v2.csv")

print("\nBUTTERFLY AI - FEATURE ENGINEERING V2\n")

print("Input features:", X.shape[1])
print("Prediction targets:", y.shape[1])
print("Usable observations:", len(dataset))
print("Dataset shape:", dataset.shape)
print("Missing values:", dataset.isna().sum().sum())
print("Start date:", dataset.index.min())
print("End date:", dataset.index.max())

print("\nOptimized dataset saved successfully!")
