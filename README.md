# 🦋 Butterfly AI

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-red)](https://butterflyaiapp.streamlit.app)

### One Event. A Thousand Consequences.

An interactive economic intelligence and scenario simulation
platform that explores how hypothetical economic shocks
propagate across interconnected economic indicators.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-blue)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange)

## Project Overview

Butterfly AI combines machine learning, time-series analysis,
econometrics, network science and interactive visualization
to investigate economic interdependencies.

The platform allows users to simulate hypothetical economic
shocks and explore their statistical ripple effects.

## Project Highlights

- 323 monthly economic observations
- 6 interconnected economic indicators
- 6 forecasting methods
- 30 machine learning input features
- 6 predefined economic crisis scenarios
- 36 standardized shock scenarios
- 36 sensitivity relationships
- Residual bootstrap uncertainty estimation
- Permutation-based model explainability
- 9 interactive dashboard pages

## Economic Indicators

| Indicator | Data Source |
|---|---|
| WTI Crude Oil | FRED |
| Brent Crude Oil | FRED |
| USD/INR Exchange Rate | FRED |
| US Consumer Price Index | FRED |
| US Unemployment Rate | FRED |
| US Federal Funds Rate | FRED |

## System Architecture

```mermaid
flowchart TD
    A[FRED Economic Data] --> B[Data Collection]
    B --> C[Data Cleaning and Preprocessing]
    C --> D[Exploratory Data Analysis]
    C --> E[Feature Engineering]
    E --> F[Machine Learning Models]
    F --> G[Walk Forward Validation]
    G --> H[Final Model Evaluation]
    C --> I[Vector Autoregression]
    I --> J[Economic Shock Simulator]
    J --> K[Monte Carlo Uncertainty]
    J --> L[Scenario Comparison]
    I --> M[Economic Ripple Network]
    I --> N[Sensitivity Analysis]
    F --> O[Explainable AI]
    H --> P[Streamlit Dashboard]
    K --> P
    L --> P
    M --> P
    N --> P
    O --> P
```

## Machine Learning

Forecasting methods evaluated:

- Zero Change Baseline
- Persistence Baseline
- Historical Mean Baseline
- Ridge Regression
- Random Forest
- XGBoost

Chronological validation and walk-forward evaluation
were used to respect the temporal structure of the data.

## Final Out-of-Sample Results

| Indicator | Model | MAE | RMSE | R2 | Baseline Improvement |
|---|---|---:|---:|---:|---:|
| Brent Oil | Ridge | 6.8295 | 8.6320 | 0.0054 | +0.85% |
| Crude Oil | Ridge | 6.2036 | 7.2569 | -0.0059 | +0.81% |
| Inflation | Random Forest | 0.2033 | 0.2857 | -0.1566 | -7.25% |
| Interest Rate | Zero Change | 0.1349 | 0.2251 | -0.1882 | 0.00% |
| Unemployment | Zero Change | 0.0898 | 0.1143 | -0.0013 | 0.00% |
| USD/INR | Zero Change | 0.6396 | 0.8723 | -0.1610 | 0.00% |

Two selected models marginally outperformed their
comparison baselines on the final test set.

The results highlight the difficulty of forecasting
volatile macroeconomic time series.

## Economic Shock Simulation

The platform uses a stable Vector Autoregression
(VAR) model to simulate isolated hypothetical shocks.

Supported scenarios include:

- Global Energy Crisis
- Oil Market Crash
- Currency Crisis
- Inflation Crisis
- Employment Crisis
- Monetary Tightening

Responses represent deviations from a no-shock
trajectory rather than absolute future economic levels.

## Interactive Dashboard

The Streamlit application includes:

1. Home
2. Economic Overview
3. AI Forecasting
4. Economic Shock Simulator
5. Economic Ripple Network
6. Global Crisis Scenario Comparison
7. Monte Carlo Uncertainty Analysis
8. Explainable AI
9. Economic Sensitivity Matrix

## Economic Data Visualization

![Economic Overview](reports/figures/economic_overview.png)

## Forecasting Performance

![Forecasting Results](reports/figures/final_test_performance.png)

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Statsmodels
- Matplotlib
- Seaborn
- Plotly
- NetworkX
- Streamlit
- Joblib
- Pytest
- FRED API
- Git

## Project Structure

```text
Butterfly-AI/
├── .streamlit/
├── dashboard/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
├── src/
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

## Local Installation

Create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost may require:

```bash
brew install libomp
```

For data collection, obtain a FRED API key and create
a local .env file containing:

```text
FRED_API_KEY=your_api_key_here
```

Never commit API credentials.

Raw and processed datasets are excluded from version
control. They must be regenerated before running
data-dependent tests and dashboard features.

## Running the Dashboard

After preparing the required data and model artifacts:

```bash
python -m streamlit run dashboard/app.py
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Research Limitations

- Statistical relationships do not establish causality.
- Forecasting improvements are limited.
- Historical data may contain revisions.
- Exact historical publication delays are not fully modeled.
- Linear VAR models cannot capture every nonlinear crisis.
- Bootstrap intervals estimate model-parameter uncertainty.
- Extreme hypothetical shocks may exceed historical experience.
- Feature importance does not establish economic causality.

## Future Improvements

- Real-time economic data integration
- Historical data vintage analysis
- Nonlinear economic simulation models
- Expanded international economic indicators
- Improved forecasting and uncertainty calibration
- Natural language scenario configuration

## Author

**P. Rithvik Rao**

Data Science | Machine Learning | Artificial Intelligence

LinkedIn:
https://www.linkedin.com/in/rithvik-rao-a9b1982a7/

---

### 🦋 Butterfly AI

**One Event. A Thousand Consequences.**

Built as an independent data science research and portfolio project.
