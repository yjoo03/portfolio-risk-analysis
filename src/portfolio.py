"""Mean-variance portfolio math (Markowitz)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns."""
    return prices.pct_change().dropna()


def annualize(returns: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Annualized mean return vector and covariance matrix."""
    return returns.mean() * TRADING_DAYS, returns.cov() * TRADING_DAYS


@dataclass
class PortfolioStats:
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe: float


def portfolio_stats(w: np.ndarray, mu: np.ndarray, cov: np.ndarray,
                    rf: float = 0.0) -> PortfolioStats:
    """Expected return, volatility and Sharpe ratio of weights `w`.

    Var(w'R) = w' Cov w  (the matrix form of Var(aX+bY) = a^2VarX + 2abCov + b^2VarY)
    """
    w = np.asarray(w, dtype=float)
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    sharpe = (ret - rf) / vol if vol > 0 else np.nan
    return PortfolioStats(w, ret, vol, sharpe)


def two_asset_min_variance_weight(sd_a: float, sd_b: float, rho: float) -> float:
    """Closed-form weight on asset A that minimizes two-asset variance.

    w_A = (sd_b^2 - cov) / (sd_a^2 + sd_b^2 - 2 cov)
    Used as an analytical check on the numerical optimizer.
    """
    cov = rho * sd_a * sd_b
    return (sd_b**2 - cov) / (sd_a**2 + sd_b**2 - 2 * cov)


def _optimize(objective, n: int, long_only: bool, extra_constraints=()) -> np.ndarray:
    bounds = [(0.0, 1.0)] * n if long_only else [(-1.0, 2.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra_constraints]
    w0 = np.full(n, 1.0 / n)
    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints,
                   options={"ftol": 1e-12, "maxiter": 1000})
    if not res.success:
        raise RuntimeError(f"Optimization failed: {res.message}")
    return res.x


def min_variance(mu, cov, long_only: bool = True, rf: float = 0.0) -> PortfolioStats:
    """Global minimum-variance portfolio."""
    cov = np.asarray(cov)
    w = _optimize(lambda w: w @ cov @ w, len(mu), long_only)
    return portfolio_stats(w, np.asarray(mu), cov, rf)


def max_sharpe(mu, cov, rf: float = 0.0, long_only: bool = True) -> PortfolioStats:
    """Tangency portfolio: highest return per unit of risk."""
    mu, cov = np.asarray(mu), np.asarray(cov)

    def neg_sharpe(w):
        vol = np.sqrt(w @ cov @ w)
        return -(w @ mu - rf) / vol

    w = _optimize(neg_sharpe, len(mu), long_only)
    return portfolio_stats(w, mu, cov, rf)


def efficient_frontier(mu, cov, n_points: int = 40, long_only: bool = True) -> pd.DataFrame:
    """Minimum volatility for each target return between the min-variance and max-return portfolios."""
    mu, cov = np.asarray(mu), np.asarray(cov)
    low = min_variance(mu, cov, long_only).expected_return
    high = mu.max()
    rows = []
    for target in np.linspace(low, high, n_points):
        cons = ({"type": "eq", "fun": lambda w, t=target: w @ mu - t},)
        try:
            w = _optimize(lambda w: w @ cov @ w, len(mu), long_only, cons)
        except RuntimeError:
            continue
        s = portfolio_stats(w, mu, cov)
        rows.append({"return": s.expected_return, "volatility": s.volatility})
    return pd.DataFrame(rows)


def random_portfolios(mu, cov, n: int = 5000, rf: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Random long-only portfolios (Dirichlet weights) to show the feasible region."""
    rng = np.random.default_rng(seed)
    mu, cov = np.asarray(mu), np.asarray(cov)
    w = rng.dirichlet(np.ones(len(mu)), n)
    rets = w @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    return pd.DataFrame({"return": rets, "volatility": vols, "sharpe": (rets - rf) / vols})
