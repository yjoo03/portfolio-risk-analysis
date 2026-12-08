import numpy as np
import pandas as pd

from src import portfolio as pf, simulate as sim


def test_two_asset_closed_form_known_value():
    # Stock A: sd 3%, Stock B: sd 12%, correlation -0.3.
    # w_A = (0.0144 + 0.00108) / (0.0009 + 0.0144 + 0.00216) = 0.01548 / 0.01746
    w_a = pf.two_asset_min_variance_weight(0.03, 0.12, -0.3)
    assert abs(w_a - 0.01548 / 0.01746) < 1e-12
    assert abs(1000 * w_a - 886.60) < 0.01


def test_optimizer_agrees_with_closed_form():
    sd = np.array([0.03, 0.12])
    rho = -0.3
    cov = np.array([[sd[0] ** 2, rho * sd[0] * sd[1]],
                    [rho * sd[0] * sd[1], sd[1] ** 2]])
    mu = np.array([0.04, 0.15])
    numeric = pf.min_variance(mu, cov).weights[0]
    assert abs(numeric - pf.two_asset_min_variance_weight(*sd, rho)) < 1e-5


def test_weights_sum_to_one_and_long_only():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(5, 5))
    cov = a @ a.T / 10 + np.eye(5) * 0.01
    mu = rng.uniform(0.02, 0.2, 5)
    for p in (pf.min_variance(mu, cov), pf.max_sharpe(mu, cov, rf=0.01)):
        assert abs(p.weights.sum() - 1) < 1e-6
        assert (p.weights > -1e-8).all()


def test_max_drawdown():
    s = pd.Series([100, 120, 90, 130, 65])
    assert abs(sim.max_drawdown(s) - (65 / 130 - 1)) < 1e-12


def test_risk_metrics_signs():
    finals = np.array([8_000, 9_000, 10_500, 11_000, 12_000] * 100)
    m = sim.risk_metrics(finals, 10_000)
    assert 0 < m["prob_loss"] < 1
    assert m["CVaR_95"] >= m["VaR_95"] > 0
