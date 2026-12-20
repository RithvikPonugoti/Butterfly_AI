import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import argparse

from statsmodels.tsa.api import VAR

def estimate_uncertainty(
    source="crude_oil",
    magnitude=30,
    horizon=12,
    simulations=1000
):

    model = joblib.load("models/var_model.joblib")

    names = list(model.names)
    lag = model.k_ar

    if source not in names:
        raise ValueError("Invalid indicator")

    if horizon < 1 or simulations < 1:
        raise ValueError("Invalid simulation settings")

    if not np.isfinite(magnitude):
        raise ValueError("Shock must be finite")

    original = np.asarray(model.endog)

    residuals = np.asarray(model.resid)

    residuals = residuals - residuals.mean(axis=0)

    rng = np.random.default_rng(42)

    shock = np.zeros(len(names))
    shock[names.index(source)] = magnitude

    responses = []

    for run in range(simulations):

        synthetic = np.zeros_like(original)

        synthetic[:lag] = original[:lag]

        sampled = residuals[
            rng.integers(
                0,
                len(residuals),
                size=len(original) - lag
            )
        ]

        for t in range(lag, len(original)):

            value = model.intercept.copy()

            for k in range(lag):

                value += (
                    model.coefs[k] @
                    synthetic[t - k - 1]
                )

            synthetic[t] = value + sampled[t - lag]

        try:

            fitted = VAR(synthetic).fit(lag)

            if not fitted.is_stable():
                continue

            matrices = fitted.ma_rep(maxn=horizon)

            response = matrices @ shock

            if np.isfinite(response).all():
                responses.append(response)

        except (ValueError, np.linalg.LinAlgError):
            continue

        if (run + 1) % 100 == 0:

            print(
                f"Simulation {run + 1}/{simulations}",
                flush=True
            )

    if len(responses) < max(1, simulations * 0.8):

        raise RuntimeError(
            "Too few stable bootstrap simulations"
        )

    responses = np.asarray(responses)

    lower = np.percentile(responses, 2.5, axis=0)
    median = np.percentile(responses, 50, axis=0)
    upper = np.percentile(responses, 97.5, axis=0)

    point = model.ma_rep(maxn=horizon) @ shock

    rows = []

    for month in range(horizon + 1):

        for i, indicator in enumerate(names):

            rows.append({
                "month": month,
                "indicator": indicator,
                "point_estimate": point[month, i],
                "lower_95": lower[month, i],
                "median": median[month, i],
                "upper_95": upper[month, i]
            })

    return pd.DataFrame(rows), len(responses)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--source", default="crude_oil")
    parser.add_argument("--shock", type=float, default=30)
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--simulations", type=int, default=1000)

    args = parser.parse_args()

    report, successful = estimate_uncertainty(
        args.source,
        args.shock,
        args.months,
        args.simulations
    )

    report.to_csv(
        "reports/shock_uncertainty.csv",
        index=False
    )

    plt.style.use("dark_background")

    fig, axes = plt.subplots(
        3, 2, figsize=(16, 11)
    )

    for ax, (indicator, group) in zip(
        axes.flatten(),
        report.groupby("indicator")
    ):

        ax.fill_between(
            group["month"],
            group["lower_95"],
            group["upper_95"],
            color="#00D4FF",
            alpha=0.2,
            label="95% bootstrap interval"
        )

        ax.plot(
            group["month"],
            group["median"],
            color="#00D4FF",
            linewidth=2,
            label="Median response"
        )

        ax.plot(
            group["month"],
            group["point_estimate"],
            color="#FFB347",
            linestyle="--",
            label="Original estimate"
        )

        ax.axhline(0, color="white", alpha=0.3)

        ax.set_title(
            indicator.replace("_", " ").upper()
        )

        ax.set_xlabel("Months after shock")
        ax.set_ylabel("Response (pp)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)

    fig.suptitle(
        "BUTTERFLY AI | Monte Carlo Uncertainty",
        fontsize=23,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(
        "reports/figures/shock_uncertainty.png",
        dpi=200
    )

    plt.close(fig)

    print("\nBUTTERFLY AI - UNCERTAINTY ANALYSIS\n")

    print("Requested simulations:", args.simulations)
    print("Successful simulations:", successful)
    print("Rejected simulations:", args.simulations - successful)
    print("Uncertainty interval: 95%")

    print("\nFIRST MONTH RIPPLE EFFECTS\n")

    print(
        report[report["month"] == 1]
        .round(4)
        .to_string(index=False)
    )

    print("\nUncertainty analysis completed successfully!")
