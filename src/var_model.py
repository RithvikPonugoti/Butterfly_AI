import pandas as pd
import numpy as np
import joblib
from statsmodels.tsa.api import VAR

df = pd.read_csv(
    "data/processed/monthly_changes.csv",
    parse_dates=["date"],
    index_col="date"
).sort_index().asfreq("MS")

df = df.replace([np.inf, -np.inf], np.nan)

train = df.loc[:"2021-11-01"]

groups = train.isna().any(axis=1).cumsum()

complete = train.dropna()

blocks = [
    block for _, block in complete.groupby(
        groups.loc[complete.index]
    )
]

data = max(blocks, key=len).asfreq("MS")

assert not data.isna().any().any()

model = VAR(data)

selection = model.select_order(maxlags=6)

print("\nBUTTERFLY AI - VAR MODEL\n")

print("Training observations:", len(data))
print("Training start:", data.index.min())
print("Training end:", data.index.max())

print("\nLAG ORDER SELECTION\n")
print(selection.summary())

lag = max(1, int(selection.bic))

results = model.fit(lag)

print("\nSelected lag:", lag)
print("Stable model:", results.is_stable())

if not results.is_stable():
    raise RuntimeError("VAR model is unstable")

joblib.dump(results, "models/var_model.joblib")

results.coefs

coefficients = []

for k, matrix in enumerate(results.coefs):

    for i, target in enumerate(data.columns):

        for j, source in enumerate(data.columns):

            coefficients.append({
                "source": source,
                "target": target,
                "lag": k + 1,
                "coefficient": matrix[i, j]
            })

pd.DataFrame(coefficients).to_csv(
    "reports/var_coefficients.csv",
    index=False
)

print("\nResidual correlation matrix:\n")
print(results.resid.corr().round(3))

print("\nVAR model saved successfully!")
