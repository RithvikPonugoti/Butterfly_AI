import pandas as pd
from pathlib import Path

daily_datasets = [
    "crude_oil",
    "brent_oil",
    "usd_inr"
]

monthly_datasets = [
    "consumer_price_index",
    "unemployment",
    "interest_rate"
]

frames = []

for name in daily_datasets:

    df = pd.read_csv(
        f"data/raw/{name}.csv",
        parse_dates=["date"]
    )

    df = df.set_index("date").sort_index()

    df = df.resample("MS").mean()

    frames.append(df)

    print(f"Processed {name}: {len(df)} months")

for name in monthly_datasets:

    df = pd.read_csv(
        f"data/raw/{name}.csv",
        parse_dates=["date"]
    )

    df = df.set_index("date").sort_index()

    df = df.asfreq("MS")

    frames.append(df)

    print(f"Processed {name}: {len(df)} months")

combined = pd.concat(frames, axis=1).sort_index()

current_month = pd.Timestamp.today().normalize().replace(day=1)

combined = combined[combined.index < current_month]

combined.index.name = "date"

output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

combined.to_csv(output / "economic_indicators.csv")

print("\nBUTTERFLY AI - PROCESSED DATASET")
print("\nShape:", combined.shape)
print("\nFirst 5 rows:")
print(combined.head().to_string())
print("\nLast 5 rows:")
print(combined.tail().to_string())
print("\nMissing values:")
print(combined.isna().sum())
print("\nDataset saved successfully!")
