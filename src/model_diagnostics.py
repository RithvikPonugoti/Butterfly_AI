import pandas as pd

df = pd.read_csv(
    "data/processed/ml_dataset.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index()

targets = [c for c in df.columns if c.startswith("target_")]
features = [c for c in df.columns if c not in targets]

n = len(df)

train = df.iloc[:int(n * 0.70)]
validation = df.iloc[int(n * 0.70):int(n * 0.85)]
test = df.iloc[int(n * 0.85):]

expected_dates = pd.date_range(
    df.index.min(),
    df.index.max(),
    freq="MS"
)

missing_months = expected_dates.difference(df.index)

print("\nBUTTERFLY AI - MODEL DIAGNOSTICS\n")

print("Total observations:", n)
print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Testing observations:", len(test))
print("Total features:", len(features))

print("Training observations per feature:",
      round(len(train) / len(features), 2))

print("\nMissing calendar months:", len(missing_months))
print(missing_months.strftime("%Y-%m").tolist())

print("\nDATASET PERIODS")

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(name, part.index.min().date(),
          "to", part.index.max().date())

print("\nTARGET DISTRIBUTION COMPARISON")

report = pd.DataFrame({
    "train_mean": train[targets].mean(),
    "validation_mean": validation[targets].mean(),
    "train_std": train[targets].std(),
    "validation_std": validation[targets].std()
})

print(report.round(4).to_string())

report.to_csv("reports/model_diagnostics.csv")

print("\nCONSTANT TRAINING FEATURES:",
      (train[features].nunique() <= 1).sum())

print("\nDiagnostics completed successfully!")
