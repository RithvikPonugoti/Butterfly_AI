import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import argparse

def simulate_shock(source, magnitude, horizon=12):

    model = joblib.load("models/var_model.joblib")

    indicators = list(model.names)

    if source not in indicators:
        raise ValueError("Invalid economic indicator")

    if horizon < 1:
        raise ValueError("Horizon must be positive")

    if not np.isfinite(magnitude):
        raise ValueError("Shock must be finite")

    shock = np.zeros(len(indicators))

    shock[indicators.index(source)] = magnitude

    responses = model.ma_rep(maxn=horizon)

    impact = np.array([
        matrix @ shock
        for matrix in responses
    ])

    result = pd.DataFrame(
        impact,
        columns=indicators,
        index=range(horizon + 1)
    )

    result.index.name = "month"

    return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default="crude_oil"
    )

    parser.add_argument(
        "--shock",
        type=float,
        default=30
    )

    parser.add_argument(
        "--months",
        type=int,
        default=12
    )

    args = parser.parse_args()

    result = simulate_shock(
        args.source,
        args.shock,
        args.months
    )

    result.to_csv("reports/shock_simulation.csv")

    print("\nBUTTERFLY AI - SHOCK SIMULATION\n")

    print("Shock source:", args.source)
    print("Shock magnitude:", args.shock)
    print("Forecast horizon:", args.months, "months")

    print("\nMONTHLY RIPPLE EFFECTS\n")
    print(result.round(4).to_string())

    summary = []

    for indicator in result.columns:

        peak_month = result[indicator].abs().idxmax()

        summary.append({
            "indicator": indicator,
            "peak_impact": result.loc[
                peak_month, indicator
            ],
            "peak_month": peak_month,
            "cumulative_response": result[
                indicator
            ].sum(),
            "final_impact": result[
                indicator
            ].iloc[-1]
        })

    summary = pd.DataFrame(summary)

    summary.to_csv(
        "reports/shock_impact_summary.csv",
        index=False
    )

    print("\nSHOCK IMPACT SUMMARY\n")
    print(summary.round(4).to_string(index=False))

    plt.style.use("dark_background")

    fig, axes = plt.subplots(
        3, 2, figsize=(16, 11)
    )

    colors = [
        "#FFB347",
        "#00D4FF",
        "#A78BFA",
        "#FF6384",
        "#2DD4BF",
        "#60A5FA"
    ]

    for ax, indicator, color in zip(
        axes.flatten(),
        result.columns,
        colors
    ):

        values = result[indicator]

        ax.plot(
            result.index,
            values,
            marker="o",
            color=color,
            linewidth=2
        )

        ax.fill_between(
            result.index,
            values,
            0,
            color=color,
            alpha=0.15
        )

        ax.axhline(
            0,
            color="white",
            linestyle="--",
            alpha=0.4
        )

        ax.set_title(
            indicator.replace("_", " ").upper()
        )

        ax.set_xlabel("Months after shock")

        ax.set_ylabel(
            "Growth deviation (pp)"
            if indicator in [
                "crude_oil", "brent_oil",
                "usd_inr", "inflation"
            ]
            else "Rate-change deviation (pp)"
        )

        ax.grid(alpha=0.15)

    fig.suptitle(
        f"BUTTERFLY AI | {args.source.upper()} "
        f"{args.shock:+g} pp SHOCK",
        fontsize=22,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(
        "reports/figures/shock_simulation.png",
        dpi=200
    )

    plt.close(fig)

    print("\nShock simulation completed successfully!")
