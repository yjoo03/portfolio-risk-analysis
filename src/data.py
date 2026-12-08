"""Price data loading.

Real data comes from Yahoo Finance through the `yfinance` package and is cached
as a CSV so later runs work offline. A synthetic generator is included so the
whole pipeline can be tested without an internet connection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_TICKERS = [
    "005930.KS",  # Samsung Electronics
    "000660.KS",  # SK Hynix
    "TSLA",       # Tesla
    "AAPL",       # Apple
    "NVDA",       # NVIDIA
    "SPY",        # S&P 500 ETF
    "TLT",        # 20+ year US Treasury bond ETF
]


def download_prices(tickers: list[str], start: str, end: str | None = None,
                    cache_path: str | Path = "data/prices.csv") -> pd.DataFrame:
    """Download daily adjusted close prices and cache them to CSV."""
    import yfinance as yf  # imported here so offline/demo runs don't need it

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices[tickers]

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    return prices


def load_prices(cache_path: str | Path = "data/prices.csv") -> pd.DataFrame:
    """Load cached prices from CSV."""
    return pd.read_csv(cache_path, index_col=0, parse_dates=True)


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Align markets with different holidays (e.g. Korea vs. US).

    Forward-fill a missing day with the last known close, then drop the rows
    before every asset has started trading.
    """
    return prices.sort_index().ffill().dropna()


def synthetic_prices(tickers: list[str], n_days: int = 252 * 5,
                     seed: int = 340) -> pd.DataFrame:
    """Generate realistic-looking correlated prices for offline testing.

    Annual drifts and volatilities are drawn from plausible ranges and the
    assets share a common market factor so they are positively correlated.
    """
    rng = np.random.default_rng(seed)
    k = len(tickers)
    mu = rng.uniform(0.03, 0.25, k) / 252
    vol = rng.uniform(0.15, 0.55, k) / np.sqrt(252)
    beta = rng.uniform(0.3, 1.0, k)

    market = rng.normal(0, 1, n_days)
    idio = rng.normal(0, 1, (n_days, k))
    shocks = beta * market[:, None] + np.sqrt(1 - beta**2) * idio
    log_ret = mu - 0.5 * vol**2 + vol * shocks

    dates = pd.bdate_range("2021-01-04", periods=n_days)
    prices = 100 * np.exp(np.cumsum(log_ret, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)
