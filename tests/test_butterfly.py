import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from shock_simulator import simulate_shock

def test_economic_data():
    df = pd.read_csv(
        ROOT / "data/processed/economic_indicators.csv"
    )
    assert len(df) > 250
    assert df.shape[1] == 7
    assert not df["date"].duplicated().any()

def test_ml_dataset():
    df = pd.read_csv(
        ROOT / "data/processed/ml_dataset_v2.csv"
    )
    assert df.shape[1] == 37
    assert df.isna().sum().sum() == 0
    assert np.isfinite(df.drop(columns="date")).all().all()

def test_var_stability():
    model = joblib.load(
        ROOT / "models/var_model.joblib"
    )
    assert model.is_stable()
    assert len(model.names) == 6

def test_simulation_dimensions():
    result = simulate_shock("crude_oil", 30, 12)
    assert result.shape == (13, 6)

def test_initial_shock():
    result = simulate_shock("crude_oil", 30, 12)
    assert np.isclose(result.iloc[0]["crude_oil"], 30)
    assert np.allclose(
        result.iloc[0].drop("crude_oil"), 0
    )

def test_zero_shock():
    result = simulate_shock("crude_oil", 0, 12)
    assert np.allclose(result.values, 0)

def test_negative_shock():
    positive = simulate_shock("crude_oil", 30, 12)
    negative = simulate_shock("crude_oil", -30, 12)
    assert np.allclose(positive.values, -negative.values)

def test_shock_linearity():
    small = simulate_shock("crude_oil", 10, 12)
    large = simulate_shock("crude_oil", 20, 12)
    assert np.allclose(large.values, 2 * small.values)

def test_all_indicators():
    model = joblib.load(
        ROOT / "models/var_model.joblib"
    )
    for indicator in model.names:
        result = simulate_shock(indicator, 1, 12)
        assert np.isfinite(result.values).all()

def test_long_term_stability():
    result = simulate_shock("crude_oil", 30, 240)
    assert np.allclose(result.iloc[-1], 0, atol=1e-6)

def test_sensitivity_matrix():
    df = pd.read_csv(
        ROOT / "reports/sensitivity_matrix.csv"
    )
    assert len(df) == 36
    assert df["source"].nunique() == 6
    assert df["target"].nunique() == 6
    assert not df.duplicated(["source", "target"]).any()

def test_forecasting_results():
    df = pd.read_csv(
        ROOT / "reports/final_test_results.csv"
    )
    assert len(df) == 6
    assert (df["MAE"] >= 0).all()
    assert (df["RMSE"] >= df["MAE"] - 1e-9).all()

def test_dashboard_files():
    modules = [
        "app.py",
        "simulator.py",
        "network.py",
        "scenarios.py",
        "uncertainty.py",
        "explainable.py",
        "sensitivity.py"
    ]
    for module in modules:
        path = ROOT / "dashboard" / module
        assert path.exists()
        compile(path.read_text(), str(path), "exec")
