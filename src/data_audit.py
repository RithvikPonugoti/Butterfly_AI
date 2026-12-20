import pandas as pd
from pathlib import Path

results = []

for file in sorted(Path("data/raw").glob("*.csv")):

    df = pd.read_csv(file, parse_dates=["date"])
    column = df.columns[1]

    results.append({
        "dataset": file.stem,
        "rows": len(df),
        "missing": df[column].isna().sum(),
        "missing_pct": round(df[column].isna().mean() * 100, 2),
        "duplicates": df["date"].duplicated().sum(),
        "start_date": df["date"].min().date(),
        "end_date": df["date"].max().date(),
        "minimum": df[column].min(),
        "maximum": df[column].max()
    })

report = pd.DataFrame(results)

Path("reports").mkdir(exist_ok=True)

report.to_csv("reports/data_quality_report.csv", index=False)

print("\nBUTTERFLY AI - DATA QUALITY REPORT\n")
print(report.to_string(index=False))
print("\nReport saved successfully!")
