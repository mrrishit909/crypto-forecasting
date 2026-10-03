# Can anyone forecast Bitcoin?

Daily prices of Bitcoin and Ether, tested the way a forecaster would be: every forecast for a day uses only what came before it, and is scored on 3,065 days from 1 January 2018 to 23 May 2026. Five questions:
- do daily returns have any structure a time-series model can use, and is there any in their size;
- can a model forecast the size or the direction of the next day's return better than "no change";
- can the size of the swings (volatility) be forecast, and by how much;
- does a risk limit built on that forecast (value at risk) hold up;
- how do the answers differ between Bitcoin and Ether.

The questions follow GeeksforGeeks' "Time Series Analysis with Cryptocurrency Data", with its usual steps (returns, autocorrelation, forecasts) made into tests that can fail. The data is real, not a course file.

Build log: https://mrrishit909.github.io/projects/crypto-forecasting/

## Data

Coin Metrics community data (https://github.com/coinmetrics/data), the daily reference price `PriceUSD` of Bitcoin (from 2010-07-18) and Ether (from 2015-08-08), to 2026-05-23, with no missing days. Free for non-commercial use under CC BY-NC 4.0; attribution: Coin Metrics (coinmetrics.io). The two full files are
4 MB, so only the date and price columns are committed; `results/pull.json` has the checksums of the originals and of the kept tables. Log returns are computed from 1 January 2016.

```
./venv/bin/pip install pandas numpy scipy matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/*.csv
./venv/bin/python analyze.py     # results/*
./venv/bin/python check.py
./venv/bin/python charts.py
```

## Steps

1. **Download** the two price series.
2. **Describe the returns** from 2018: mean, spread, skew, tails, the autocorrelation of returns, absolute returns and squared returns, and Ljung-Box tests. Returns are log returns (the log of each day's price ratio); the worst and best days and the days beyond 10% are quoted as price changes, since the two differ most on the biggest days.
3. **Forecast the return,** walking forward: no change (zero), the expanding mean, and an AR(1) fitted on all returns so far. Scored by squared error against zero, with a Diebold-Mariano test (Newey-West, 5 lags); and the direction (AR(1)'s, yesterday's, always up) against the hit rate chance would give.
4. **Forecast volatility** one day ahead with the expanding mean of squared returns ("constant"), the mean over 30 days and an exponentially weighted average (RiskMetrics, weight 0.94 on the past), scored by QLIKE and by how well each ranks the next day's absolute return. **Backtest value at risk** at 95% and 99%
   (the normal quantile times the forecast volatility) with Kupiec's test of the frequency of exceptions and Christoffersen's test that they are independent.
5. **Check.** `check.py` writes out every statistic and test in plain Python from the two price files, with no pandas, numpy or scipy: the returns and Ljung-Box tests, every walk-forward forecast, the Diebold-Mariano tests, the exact binomial tests, QLIKE, the correlations and both value-at-risk tests: 218 numbers.
   Changing the weight, the Newey-West lags or the 99% quantile makes it fail.
6. **Charts.**

## Results

- **Wild returns.** Since 2018 Bitcoin's daily return has a standard deviation of 3.42% and Ether's 4.49%, with excess kurtosis 14.7 and 11.2 (a normal distribution has 0) and skew -0.95 and -0.81. The worst day for both was 12 March 2020 (the price fell 37.5% and 43.2%); the best were 2 April 2019 (+18.5%) for Bitcoin and 3 January 2021 (+27.7%) for Ether.
  Bitcoin's price rose or fell by more than 10% on 62 of 3,065 days and Ether's on 128.
- **Returns: almost no structure.** The first autocorrelation of daily returns is -0.057 for Bitcoin and -0.050 for Ether (Ljung-Box p = 0.0075 and 0.0001): a small reversal. The autocorrelation of absolute returns is 0.170 and 0.165 at one day, 0.139 and 0.130 at five and 0.071 and 0.049 at twenty: big days follow big days.
- **No model beat "no change."** Against the forecast of zero, the expanding mean has a root-mean-square error 0.16% worse for Bitcoin (p = 0.19) and 0.40% worse for Ether (p = 0.031), and AR(1) 0.13% worse (p = 0.38) and 0.41% worse (p = 0.030): out-of-sample R squared of -0.33%, -0.26%, -0.80% and -0.81%.
- **The direction was no better than a coin.** AR(1) called the direction right on 52.0% of days for Bitcoin (chance 51.6%, p = 0.63) and 50.6% for Ether (chance 50.7%, p = 0.96); "always up" is right on 51.7% and 50.7%. Betting on yesterday's direction was right on only 46.9% and 46.7% of days (chance 50.1% and 50.0%, p = 0.0005 and 0.0002):
  the small reversal is real in sign, and too small to improve the size forecast.
- **Volatility can be forecast, a little.** The exponentially weighted forecast explains 8.5% of the variation in next-day absolute returns for Bitcoin and 6.7% for Ether, against 2.6% and 2.8% for the constant, and its rank correlation with the next day's absolute return is 0.288 and 0.245 against 0.153 and 0.149. By QLIKE it beats the constant for Ether (gain 0.196, p < 0.0001) but not
  clearly for Bitcoin (gain 0.072, p = 0.23); the 30-day mean is worse than the constant for Bitcoin (p = 0.80) and better for Ether (p = 0.0007).
- **Value at risk with normal quantiles fails in the tails.** At 95% the adaptive forecasts are about right (exceptions on 4.9% of days for Bitcoin with either; 5.4% and 5.3% for Ether, against 5% expected), but at 99% they are exceeded on 2.1% to 2.6% of days (Kupiec p < 0.0001), two to two and a half times too often. The constant forecast is exceeded on 1.4% of days for Bitcoin
  (p = 0.051) and 0.8% for Ether, and on 2.9% and 2.1% at 95%; its exceptions cluster for Bitcoin at 99% (independence p = 0.021).

## Not done, and caveats

- Forecast skill is not trading profit: there are no costs, no positions, and no strategy was tested. The tests are of forecasts only.
- Several models and tests are reported for two assets and one period (2018 to 2026), with no correction for how many were tried, so the p-values are nominal. Bitcoin and Ether move together, so they are not independent evidence.
- `PriceUSD` is a daily reference price (a snapshot at 00:00 UTC), not a closing price on one exchange.
- Volatility forecasts are scored by QLIKE, which a handful of extreme days dominate (12 March 2020 above all); that is why the Bitcoin result is less clear by QLIKE than by correlation. The direction test uses the hit rate expected if forecast and outcome were independent, with an exact binomial test that is approximate for rules that call both ways.
- Value at risk uses normal quantiles on purpose, to show where they fail; a fat-tailed distribution (a Student t, or the empirical quantiles of standardised returns) and a GARCH model would do better and were not fitted. The "constant" forecast uses all returns since 2016, including the volatile early years, so it overstates later volatility.
- Free for non-commercial use only (CC BY-NC 4.0); this is a portfolio project.
