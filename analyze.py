"""Steps 2-4: describe the returns, then test whether returns, volatility and tail risk can be forecast one day ahead, walking forward through 2018 to 2026.

    ./venv/bin/python analyze.py
        -> results/audit.csv  stats.csv  return_models.csv  vol_models.csv  var_backtest.csv  summary.csv

Daily log returns of Bitcoin and Ether from 1 January 2016. Every forecast for a day uses only the returns before it, with an expanding window (or the last 30 days, or an exponential average), and is scored on the days from
1 January 2018 on. Return forecasts are compared with the forecast of no change (zero) by squared error, with a Diebold-Mariano test (Newey-West, 5 lags), and by how often the direction is right against what chance would give.
Volatility forecasts are the expanding mean of squared returns ("constant"), the mean over 30 days, and an exponentially weighted average (RiskMetrics, weight 0.94 on the past), scored by QLIKE = ln(forecast variance) + r^2 / forecast variance.
Value at risk at 95% and 99% is the normal quantile times the forecast volatility; exceptions are counted and tested with Kupiec's test (right frequency) and Christoffersen's (independent in time).
The worst and best days and the days beyond 10% are quoted as price changes (e^r - 1), not log returns: a log return of -47% is a price fall of 38%.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
R = HERE / "results"
START, TEST = "2016-01-01", "2018-01-01"
LAM, ROLL, NW = 0.94, 30, 5
Z = {0.95: 1.6448536269514722, 0.99: 2.3263478740408408}


def acf(x, k):
    x = np.asarray(x); m = x.mean(); return float(((x[:-k] - m) * (x[k:] - m)).sum() / ((x - m) ** 2).sum())


def ljung_box(x, m=10):
    n = len(x); q = n * (n + 2) * sum(acf(x, k) ** 2 / (n - k) for k in range(1, m + 1)); return q, float(stats.chi2.sf(q, m))


def dm(d, lags=NW):
    d = np.asarray(d, float); n = len(d); e = d - d.mean(); g = lambda l: float((e[l:] * e[:n - l]).sum() / n)
    var = (g(0) + 2 * sum((1 - l / (lags + 1)) * g(l) for l in range(1, lags + 1))) / n; t = d.mean() / np.sqrt(var); return float(t), float(2 * stats.norm.sf(abs(t)))


def kupiec(x, n, p):
    ll = lambda q: (n - x) * np.log(1 - q) + (x * np.log(q) if x else 0.0)
    lr = -2 * (ll(p) - ll(x / n)); return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(h):
    h = np.asarray(h, int); n00 = int(((h[:-1] == 0) & (h[1:] == 0)).sum()); n01 = int(((h[:-1] == 0) & (h[1:] == 1)).sum()); n10 = int(((h[:-1] == 1) & (h[1:] == 0)).sum()); n11 = int(((h[:-1] == 1) & (h[1:] == 1)).sum())
    xlogx = lambda a, b: a * np.log(b) if a > 0 else 0.0
    pi01, pi11, pi = n01 / (n00 + n01), (n11 / (n10 + n11) if n10 + n11 else 0.0), (n01 + n11) / (n00 + n01 + n10 + n11)
    lr = -2 * (xlogx(n00 + n10, 1 - pi) + xlogx(n01 + n11, pi) - xlogx(n00, 1 - pi01) - xlogx(n01, pi01) - xlogx(n10, 1 - pi11) - xlogx(n11, pi11)); return float(lr), float(stats.chi2.sf(lr, 1))


def binom_p(k, n, p):
    return float(stats.binomtest(int(k), int(n), p).pvalue)


def main():
    R.mkdir(exist_ok=True)
    audit, st_rows, rm_rows, vm_rows, vb_rows, summ = [], [], [], [], [], {}
    for a in ("btc", "eth"):
        pr = pd.read_csv(HERE / "data" / f"{a}_price.csv", parse_dates=["date"]).set_index("date")["price_usd"]; p = pr[START:]; r = np.log(p / p.shift(1)).dropna(); x = r.to_numpy(); dates = r.index; n = len(x)
        test = np.flatnonzero(dates >= pd.Timestamp(TEST)); xt = x[test]; nt = len(xt)
        full = pd.date_range(pr.index.min(), pr.index.max())
        audit += [(f"{a}: price rows", len(pr)), (f"{a}: missing calendar days", len(full) - len(pr)), (f"{a}: returns from {START}", n), (f"{a}: returns scored (from {TEST})", nt), (f"{a}: scored days with a price change beyond 10% up or down", int((np.abs(np.expm1(xt)) > 0.10).sum())),
                  (f"{a}: scored days with a return of exactly zero", int((xt == 0).sum()))]
        up = float((xt > 0).mean()); q, pq = ljung_box(xt); q2, pq2 = ljung_box(xt ** 2)
        st_rows.append({"asset": a, "days": nt, "mean_pct": 100 * xt.mean(), "sd_pct": 100 * xt.std(ddof=1), "skew": float(stats.skew(xt)), "excess_kurtosis": float(stats.kurtosis(xt)), "up_share": up, "worst_pct": 100 * np.expm1(xt.min()), "worst_date": dates[test][xt.argmin()].strftime("%Y-%m-%d"),
                        "best_pct": 100 * np.expm1(xt.max()), "best_date": dates[test][xt.argmax()].strftime("%Y-%m-%d"), "acf_r_1": acf(xt, 1), "acf_r_2": acf(xt, 2), "acf_abs_1": acf(np.abs(xt), 1), "acf_abs_5": acf(np.abs(xt), 5), "acf_abs_20": acf(np.abs(xt), 20),
                        "acf_sq_1": acf(xt ** 2, 1), "ljung_box_returns_p": pq, "ljung_box_squared_p": pq2})

        # return forecasts, made from the returns before each day
        f = {"zero": np.zeros(n), "expanding mean": np.full(n, np.nan), "AR(1)": np.full(n, np.nan)}; sx = sy = sxy = sxx = 0.0
        for i in range(2, n):
            j = i - 1; sx += x[j - 1]; sy += x[j]; sxy += x[j - 1] * x[j]; sxx += x[j - 1] ** 2; m = j                     # pairs (x[j-1], x[j]) for j = 1 .. i-1
            f["expanding mean"][i] = x[:i].mean(); b = (m * sxy - sx * sy) / (m * sxx - sx ** 2); c = (sy - b * sx) / m; f["AR(1)"][i] = c + b * x[i - 1]
        e0 = xt - f["zero"][test]
        for name in ("zero", "expanding mean", "AR(1)"):
            e = xt - f[name][test]; row = {"asset": a, "model": name, "rmse_pct": 100 * float(np.sqrt((e ** 2).mean())), "rmse_ratio_vs_zero": float(np.sqrt((e ** 2).mean() / (e0 ** 2).mean())), "oos_r2_vs_zero": 1 - float((e ** 2).sum() / (e0 ** 2).sum())}
            if name != "zero":
                t, pv = dm(e0 ** 2 - e ** 2); row.update({"dm_t": t, "dm_p": pv})
            rm_rows.append(row)
        for name, pred in (("AR(1) direction", f["AR(1)"][test] > 0), ("yesterday's direction", x[test - 1] > 0), ("always up", np.ones(nt, bool))):
            hit = int(((xt > 0) == pred).sum()); qh = float(pred.mean()); null = up * qh + (1 - up) * (1 - qh)
            rm_rows.append({"asset": a, "model": name, "hit_rate": hit / nt, "predicts_up_share": qh, "chance_hit_rate": null, "binomial_p": binom_p(hit, nt, null) if name != "always up" else float("nan")})

        # volatility forecasts and value at risk
        s2 = {"constant": np.full(n, np.nan), f"rolling {ROLL} days": np.full(n, np.nan), "exponential (0.94)": np.full(n, np.nan)}; ew = np.mean(x[:ROLL] ** 2)
        for i in range(ROLL, n):
            ew = LAM * ew + (1 - LAM) * x[i - 1] ** 2 if i > ROLL else ew
            s2["constant"][i] = np.mean(x[:i] ** 2); s2[f"rolling {ROLL} days"][i] = np.mean(x[i - ROLL:i] ** 2); s2["exponential (0.94)"][i] = ew
        ql = {k: np.log(v[test]) + xt ** 2 / v[test] for k, v in s2.items()}
        for k, v in s2.items():
            row = {"asset": a, "model": k, "mean_qlike": float(ql[k].mean()), "mean_volatility_pct": 100 * float(np.sqrt(v[test]).mean()), "spearman_vs_abs_return": float(stats.spearmanr(np.sqrt(v[test]), np.abs(xt)).statistic),
                   "r2_vs_abs_return": float(np.corrcoef(np.sqrt(v[test]), np.abs(xt))[0, 1] ** 2)}
            if k != "constant":
                t, pv = dm(ql["constant"] - ql[k]); row.update({"qlike_gain_vs_constant": float(ql["constant"].mean() - ql[k].mean()), "dm_t": t, "dm_p": pv})
            vm_rows.append(row)
            for lev, z in Z.items():
                h = (xt < -z * np.sqrt(v[test])).astype(int); k_ex = int(h.sum()); lk, pk = kupiec(k_ex, nt, 1 - lev); lc, pc = christoffersen(h)
                vb_rows.append({"asset": a, "model": k, "level": lev, "exceptions": k_ex, "expected": (1 - lev) * nt, "rate_pct": 100 * k_ex / nt, "kupiec_lr": lk, "kupiec_p": pk, "independence_lr": lc, "independence_p": pc})
    pd.DataFrame(audit, columns=["check", "value"]).to_csv(R / "audit.csv", index=False); pd.DataFrame(st_rows).to_csv(R / "stats.csv", index=False); pd.DataFrame(rm_rows).to_csv(R / "return_models.csv", index=False)
    pd.DataFrame(vm_rows).to_csv(R / "vol_models.csv", index=False); pd.DataFrame(vb_rows).to_csv(R / "var_backtest.csv", index=False)
    for f_ in ("audit", "stats", "return_models", "vol_models", "var_backtest"):
        print("==", f_); print(pd.read_csv(R / f"{f_}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
