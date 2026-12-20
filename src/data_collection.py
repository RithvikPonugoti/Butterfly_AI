import os
import time
import pandas as pd
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("FRED_API_KEY")

if not api_key:
    raise SystemExit("FRED API key is missing")

url = "https://api.stlouisfed.org/fred/series/observations"

datasets = {
    "crude_oil": "DCOILWTICO",
    "brent_oil": "DCOILBRENTEU",
    "consumer_price_index": "CPIAUCSL",
    "unemployment": "UNRATE",
    "interest_rate": "FEDFUNDS",
    "usd_inr": "DEXINUS",
    "gdp": "GDP",
    "gold_ppi": "WPU10210501"
}

output = Path("data/raw")
output.mkdir(parents=True, exist_ok=True)

successful = 0

for name, series_id in datasets.items():

    print(f"\nDownloading {name}...")

    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": "2000-01-01"
    }

    try:
        response = requests.get(
            url, params=params, timeout=60
        )

        if response.status_code != 200:
            print(f"Failed: HTTP {response.status_code}")
            continue

        data = response.json()

        df = pd.DataFrame(data["observations"])
        df = df[["date", "value"]]
        df.columns = ["date", name]

        df["date"] = pd.to_datetime(df["date"])
        df[name] = pd.to_numeric(
            df[name], errors="coerce"
        )

        df.to_csv(output / f"{name}.csv", index=False)

        print(f"Saved: {len(df)} rows")
        print(f"Missing: {df[name].isna().sum()}")

        successful += 1
        time.sleep(1)

    except requests.exceptions.RequestException:
        print(f"Connection failed for {name}")

print(f"\nDownloaded {successful}/{len(datasets)} datasets")
