"""Portfolio risk analysis: efficient frontier + Monte Carlo tail risk.

Usage
-----
    python main.py                      # download real prices (needs internet + yfinance)
    python main.py --tickers AAPL MSFT  # choose your own assets
    python main.py --cached             # reuse data/prices.csv
    python main.py --demo               # synthetic prices, no internet needed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data, portfolio as pf, simulate as sim

OUT = Path("output")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=data.DEFAULT_TICKERS)
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--rf", type=float, default=0.04, help="annual risk-free rate (default 4%%)")
    p.add_argument("--initial", type=float, default=10_000, help="initial investment in USD")
    p.add_argument("--sims", type=int, default=10_000)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--cached", action="store_true", help="load data/prices.csv instead of downloading")
    g.add_argument("--demo", action="store_true", help="use synthetic prices (offline)")
    return p.parse_args()


def get_prices(args) -> tuple[pd.DataFrame, str]:
    if args.demo:
        return data.synthetic_prices(args.tickers), "synthetic demo data"
    if args.cached:
        prices = data.load_prices()
    else:
        prices = data.download_prices(args.tickers, args.start, args.end)
    return data.clean_prices(prices), "Yahoo Finance (adjusted close)"


def fmt_pct(x: float) -> str:
    return f"{x:.1%}"


def main():
    args = parse_args()
    OUT.mkdir(exist_ok=True)
    prices, source = get_prices(args)
    rets = pf.daily_returns(prices)
    mu, cov = pf.annualize(rets)
    tickers = list(prices.columns)

    # ---- per-asset summary -------------------------------------------------
    asset_tbl = pd.DataFrame({
        "annual_return": mu,
        "annual_volatility": np.sqrt(np.diag(cov)),
        "max_drawdown": [sim.max_drawdown(prices[t]) for t in tickers],
    })
    asset_tbl["sharpe"] = (asset_tbl.annual_return - args.rf) / asset_tbl.annual_volatility

    # ---- three portfolios to compare ---------------------------------------
    n = len(tickers)
    ports = {
        "Equal weight": pf.portfolio_stats(np.full(n, 1 / n), mu.values, cov.values, args.rf),
        "Minimum variance": pf.min_variance(mu.values, cov.values, rf=args.rf),
        "Maximum Sharpe": pf.max_sharpe(mu.values, cov.values, rf=args.rf),
    }
    weights_tbl = pd.DataFrame({k: v.weights for k, v in ports.items()}, index=tickers)

    # ---- Monte Carlo: one year ahead ---------------------------------------
    mc_rows, finals = [], {}
    for name, p in ports.items():
        for method in ("bootstrap", "normal"):
            paths = sim.simulate_paths(rets, p.weights, args.initial, n_sims=args.sims, method=method)
            m = sim.risk_metrics(paths[:, -1], args.initial)
            mc_rows.append({"portfolio": name, "method": method, **m})
            if method == "bootstrap":
                finals[name] = paths[:, -1]
    mc_tbl = pd.DataFrame(mc_rows)

    # ---- historical backtest -----------------------------------------------
    growth = pd.DataFrame({name: (1 + rets @ p.weights).cumprod() * args.initial
                           for name, p in ports.items()})
    backtest_dd = {name: sim.max_drawdown(growth[name]) for name in growth}

    # ---- figures -----------------------------------------------------------
    cloud = pf.random_portfolios(mu.values, cov.values, rf=args.rf)
    frontier = pf.efficient_frontier(mu.values, cov.values)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sc = ax.scatter(cloud.volatility, cloud["return"], c=cloud.sharpe, s=4, cmap="viridis", alpha=0.6)
    fig.colorbar(sc, label="Sharpe ratio")
    ax.plot(frontier.volatility, frontier["return"], color="black", lw=2, label="Efficient frontier")
    for t in tickers:
        ax.scatter(np.sqrt(cov.loc[t, t]), mu[t], marker="x", color="gray")
        ax.annotate(t, (np.sqrt(cov.loc[t, t]), mu[t]), fontsize=8, xytext=(4, 2), textcoords="offset points")
    markers = {"Equal weight": "o", "Minimum variance": "s", "Maximum Sharpe": "*"}
    for name, p in ports.items():
        ax.scatter(p.volatility, p.expected_return, marker=markers[name], s=140, edgecolor="black",
                   color="crimson", label=name, zorder=5)
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Annual expected return")
    ax.set_title("Efficient frontier and 5,000 random portfolios")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "efficient_frontier.png", dpi=150); plt.close(fig)

    corr = rets.corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), tickers, rotation=45, ha="right"); ax.set_yticks(range(n), tickers)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Correlation of daily returns")
    ax.set_title("Return correlations")
    fig.tight_layout(); fig.savefig(OUT / "correlation.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, v in finals.items():
        ax.hist(v, bins=80, alpha=0.45, label=name, density=True)
    allv = np.concatenate(list(finals.values()))
    ax.set_xlim(np.quantile(allv, 0.002), np.quantile(allv, 0.995))
    ax.axvline(args.initial, color="black", ls="--", lw=1, label="Initial investment")
    ax.set_xlabel("Portfolio value after 1 year (USD)")
    ax.set_ylabel("Density")
    ax.set_title(f"Monte Carlo: {args.sims:,} one-year scenarios (bootstrap)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "monte_carlo.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    growth.plot(ax=ax)
    ax.set_ylabel("Value (USD)"); ax.set_xlabel("")
    ax.set_title("Historical growth of the three portfolios (daily rebalanced)")
    fig.tight_layout(); fig.savefig(OUT / "backtest.png", dpi=150); plt.close(fig)

    # ---- report ------------------------------------------------------------
    a = asset_tbl.copy()
    for c in ["annual_return", "annual_volatility", "max_drawdown"]:
        a[c] = a[c].map(fmt_pct)
    a["sharpe"] = a["sharpe"].map("{:.2f}".format)

    p_tbl = pd.DataFrame({
        name: {"Expected return": fmt_pct(p.expected_return), "Volatility": fmt_pct(p.volatility),
               "Sharpe": f"{p.sharpe:.2f}", "Backtest max drawdown": fmt_pct(backtest_dd[name])}
        for name, p in ports.items()}).T

    m = mc_tbl.copy()
    m["prob_loss"] = m["prob_loss"].map(fmt_pct)
    for c in ["expected_value", "median_value", "VaR_95", "CVaR_95", "p05_value", "p95_value"]:
        m[c] = m[c].map("${:,.0f}".format)

    w = weights_tbl.map(fmt_pct)

    report = f"""# Portfolio Risk Report

Data: {source}, {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} ({len(prices):,} trading days).
Risk-free rate {args.rf:.0%}. Initial investment ${args.initial:,.0f}.

## Assets
{a.to_markdown()}

## Portfolio weights
{w.to_markdown()}

## Portfolio comparison
{p_tbl.to_markdown()}

## One-year Monte Carlo ({args.sims:,} scenarios)
VaR/CVaR are 95% one-year losses in USD. "bootstrap" resamples real trading days
(keeps fat tails); "normal" assumes multivariate normal returns.

{m.to_markdown(index=False)}

![Efficient frontier](efficient_frontier.png)
![Correlation](correlation.png)
![Monte Carlo](monte_carlo.png)
![Backtest](backtest.png)
"""
    (OUT / "report.md").write_text(report)
    asset_tbl.to_csv(OUT / "assets.csv"); weights_tbl.to_csv(OUT / "weights.csv"); mc_tbl.to_csv(OUT / "monte_carlo.csv", index=False)
    print(report)


if __name__ == "__main__":
    main()
