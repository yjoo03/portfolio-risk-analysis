# Portfolio Risk Analysis

**English** | [한국어](README.ko.md)

How much risk do you take for each unit of return, and how bad can a year get?
This project builds mean-variance (Markowitz) portfolios from real stock data and
stress-tests them with Monte Carlo simulation.

**Assets (default):** Samsung Electronics, SK Hynix, Tesla, Apple, NVIDIA, S&P 500 ETF (SPY),
US Treasury bond ETF (TLT), daily prices since 2021. Any Yahoo Finance tickers work.

## What it does

1. **Data:** downloads adjusted daily closes with `yfinance`, aligns Korean and US trading
   calendars, caches to CSV.
2. **Asset profile:** annualized return, volatility, Sharpe ratio, maximum drawdown,
   correlation matrix.
3. **Optimization:** compares three long-only portfolios with SciPy (SLSQP):
   - equal weight
   - global minimum variance
   - maximum Sharpe ratio (tangency portfolio)

   It also traces the efficient frontier against 5,000 random portfolios.
4. **Monte Carlo (10,000 one-year scenarios):** simulates each portfolio two ways and
   reports probability of loss, 95% Value at Risk and Conditional VaR (expected shortfall).
   - *bootstrap:* resamples real trading days, which keeps fat tails and same-day correlations
   - *normal:* multivariate normal returns, the textbook assumption
5. **Backtest:** historical growth and drawdown of each portfolio.
6. **Validation:** unit tests check the optimizer against the closed-form two-asset
   minimum-variance solution.

## Run it

```bash
pip install -r requirements.txt
python main.py                          # real data (internet needed)
python main.py --tickers AAPL MSFT JPM  # your own assets
python main.py --cached                 # reuse data/prices.csv
python main.py --demo                   # synthetic data, offline
pytest                                  # tests
```

Results go to `output/`: `report.md`, four charts, and CSV tables.

## Results

`python main.py` writes the report, charts and tables to `output/` (not committed).
The report compares the three portfolios on return, volatility, Sharpe ratio, drawdown,
and bootstrap versus normal-model VaR/CVaR.

> Numbers produced with `--demo` are synthetic and are not market results.

## Methods in one line each

- Portfolio variance: `w' Σ w`, the matrix form of Var(aX + bY) = a²Var X + 2ab Cov(X,Y) + b²Var Y.
- Sharpe ratio: (expected return − risk-free rate) / volatility; risk-free rate defaults to 4%.
- VaR 95%: the one-year loss exceeded in only 5% of scenarios. CVaR 95%: the average loss in that worst 5%.
- Maximum drawdown: the largest peak-to-trough fall.

## Limitations

- Expected returns estimated from five years of history are noisy; optimizers amplify that noise.
- Covariances are assumed stable over time.
- No transaction costs, taxes or currency effects (Korean stocks are in KRW).
- Not investment advice.

## Background

A personal project that applies ideas from my statistics coursework (Monte Carlo simulation,
variance of linear combinations, quantiles) to real market data.
