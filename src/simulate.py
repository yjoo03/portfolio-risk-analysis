"""Monte Carlo simulation of one-year portfolio outcomes and tail risk."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def simulate_paths(returns: pd.DataFrame, weights: np.ndarray, initial: float = 10_000,
                   days: int = TRADING_DAYS, n_sims: int = 10_000, method: str = "bootstrap",
                   seed: int = 340) -> np.ndarray:
    """Simulate portfolio value paths with daily rebalancing to fixed weights.

    method="normal":    daily asset returns ~ multivariate normal with the sample mean
                        and covariance (assumes normality).
    method="bootstrap": resample whole historical days with replacement. Keeps fat
                        tails and the cross-asset correlation of each real day.

    Returns an array of shape (n_sims, days + 1).
    """
    rng = np.random.default_rng(seed)
    r = returns.to_numpy()
    w = np.asarray(weights)

    if method == "normal":
        draws = rng.multivariate_normal(r.mean(axis=0), np.cov(r, rowvar=False), size=(n_sims, days))
    elif method == "bootstrap":
        idx = rng.integers(0, len(r), size=(n_sims, days))
        draws = r[idx]
    else:
        raise ValueError("method must be 'normal' or 'bootstrap'")

    port_daily = draws @ w                          # (n_sims, days)
    growth = np.cumprod(1 + port_daily, axis=1)
    paths = np.hstack([np.ones((n_sims, 1)), growth]) * initial
    return paths


def risk_metrics(final_values: np.ndarray, initial: float = 10_000, level: float = 0.95) -> dict:
    """Value at Risk, Conditional VaR (expected shortfall) and loss probability.

    VaR:  the loss you exceed only (1 - level) of the time.
    CVaR: the average loss in that worst (1 - level) tail.
    """
    pnl = final_values - initial
    cutoff = np.quantile(pnl, 1 - level)
    return {
        "expected_value": float(final_values.mean()),
        "median_value": float(np.median(final_values)),
        "prob_loss": float((pnl < 0).mean()),
        f"VaR_{int(level*100)}": float(-cutoff),
        f"CVaR_{int(level*100)}": float(-pnl[pnl <= cutoff].mean()),
        "p05_value": float(np.quantile(final_values, 0.05)),
        "p95_value": float(np.quantile(final_values, 0.95)),
    }


def max_drawdown(prices: pd.Series) -> float:
    """Largest peak-to-trough drop, as a fraction of the peak."""
    running_peak = prices.cummax()
    return float((prices / running_peak - 1).min())
