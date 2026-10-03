"""Step 5: the project's check. Recompute with different code, in plain Python straight from the two price files (the csv module, math and loops: no pandas, numpy or scipy): the returns and their statistics,
the Ljung-Box tests, every walk-forward forecast (expanding mean, AR(1) from running sums, constant, 30-day and exponential variance), the Diebold-Mariano tests with a Newey-West variance, the exact binomial
tests, QLIKE, the rank and linear correlations, and the Kupiec and Christoffersen tests of the value-at-risk exceptions.

    ./venv/bin/python check.py
"""
import csv
import math
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
R = HERE / "results"
START, TEST = "2016-01-01", "2018-01-01"
LAM, ROLL, NW = 0.94, 30, 5
Z = {0.95: 1.6448536269514722, 0.99: 2.3263478740408408}
n_ok = 0


def same(label, got, want, rel=1e-8):
    global n_ok
    n_ok += 1
    want = float(want) if want not in ("", "nan") else float("nan")
    if math.isnan(want):
        assert math.isnan(got), f"{label}: recount {got} != results nan"
    else:
        assert abs(got - want) <= rel * max(1.0, abs(want)), f"{label}: recount {got} != results {want}"


def eq(label, got, want):
    global n_ok
    n_ok += 1
    assert got == want, f"{label}: recount {got!r} != results {want!r}"


def table(name):
    return list(csv.DictReader(open(R / f"{name}.csv")))


def mean(v):
    return sum(v) / len(v)


def acf(x, k):
    m = mean(x); return sum((x[i] - m) * (x[i + k] - m) for i in range(len(x) - k)) / sum((u - m) ** 2 for u in x)


def chi2_sf_even(q, df):                              # survival function of a chi-squared with an even number of degrees of freedom
    h = q / 2; return math.exp(-h) * sum(h ** k / math.factorial(k) for k in range(df // 2))


def chi2_sf_1(q):
    return math.erfc(math.sqrt(q / 2))


def ljung_box(x, m=10):
    n = len(x); q = n * (n + 2) * sum(acf(x, k) ** 2 / (n - k) for k in range(1, m + 1)); return chi2_sf_even(q, m)


def dm(d):
    n = len(d); m = mean(d); e = [v - m for v in d]; g = lambda l: sum(e[i] * e[i - l] for i in range(l, n)) / n
    var = (g(0) + 2 * sum((1 - l / (NW + 1)) * g(l) for l in range(1, NW + 1))) / n; t = m / math.sqrt(var); return t, math.erfc(abs(t) / math.sqrt(2))


def binom_p(k, n, p):                                 # exact two-sided: all outcomes no more likely than the observed one
    lp = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log(1 - p); lo = lp(k)
    return min(1.0, sum(math.exp(lp(i)) for i in range(n + 1) if lp(i) <= lo + 1e-7))


def kupiec(x, n, p):
    ll = lambda q: (n - x) * math.log(1 - q) + (x * math.log(q) if x else 0.0)
    lr = -2 * (ll(p) - ll(x / n)); return lr, chi2_sf_1(lr)


def christoffersen(h):
    n00 = sum(1 for a, b in zip(h, h[1:]) if a == 0 and b == 0); n01 = sum(1 for a, b in zip(h, h[1:]) if a == 0 and b == 1); n10 = sum(1 for a, b in zip(h, h[1:]) if a == 1 and b == 0); n11 = sum(1 for a, b in zip(h, h[1:]) if a == 1 and b == 1)
    xl = lambda a, b: a * math.log(b) if a > 0 else 0.0
    p01, p11, pi = n01 / (n00 + n01), (n11 / (n10 + n11) if n10 + n11 else 0.0), (n01 + n11) / (n00 + n01 + n10 + n11)
    lr = -2 * (xl(n00 + n10, 1 - pi) + xl(n01 + n11, pi) - xl(n00, 1 - p01) - xl(n01, p01) - xl(n10, 1 - p11) - xl(n11, p11)); return lr, chi2_sf_1(lr)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = mean(a), mean(b); return sum((u - ma) * (v - mb) for u, v in zip(a, b)) / math.sqrt(sum((u - ma) ** 2 for u in a) * sum((v - mb) ** 2 for v in b))


def main():
    aud = {r["check"]: float(r["value"]) for r in table("audit")}; st = {r["asset"]: r for r in table("stats")}; rm = table("return_models"); vm = table("vol_models"); vb = table("var_backtest")
    for a in ("btc", "eth"):
        rows = list(csv.DictReader(open(HERE / "data" / f"{a}_price.csv"))); ds = [date.fromisoformat(r["date"]) for r in rows]; pr = [float(r["price_usd"]) for r in rows]
        eq(f"{a} contiguous days", [(ds[i + 1] - ds[i]).days for i in range(len(ds) - 1)] == [1] * (len(ds) - 1), True)
        same(f"{a} price rows", len(pr), aud[f"{a}: price rows"]); same(f"{a} missing days", (ds[-1] - ds[0]).days + 1 - len(ds), aud[f"{a}: missing calendar days"])
        k0 = ds.index(date.fromisoformat(START)); p = pr[k0:]; dd = ds[k0:]; x = [math.log(p[i] / p[i - 1]) for i in range(1, len(p))]; dates = dd[1:]; n = len(x)
        test = [i for i in range(n) if dates[i] >= date.fromisoformat(TEST)]; xt = [x[i] for i in test]; nt = len(xt)
        same(f"{a} returns", n, aud[f"{a}: returns from {START}"]); same(f"{a} scored", nt, aud[f"{a}: returns scored (from {TEST})"]); same(f"{a} >10%", sum(abs(math.expm1(v)) > 0.10 for v in xt), aud[f"{a}: scored days with a price change beyond 10% up or down"]); same("zero days", sum(v == 0 for v in xt), aud[f"{a}: scored days with a return of exactly zero"])
        m = mean(xt); m2 = mean([(v - m) ** 2 for v in xt]); s = st[a]; up = sum(v > 0 for v in xt) / nt
        for key, got in (("days", nt), ("mean_pct", 100 * m), ("sd_pct", 100 * math.sqrt(sum((v - m) ** 2 for v in xt) / (nt - 1))), ("skew", mean([(v - m) ** 3 for v in xt]) / m2 ** 1.5), ("excess_kurtosis", mean([(v - m) ** 4 for v in xt]) / m2 ** 2 - 3), ("up_share", up),
                         ("worst_pct", 100 * math.expm1(min(xt))), ("best_pct", 100 * math.expm1(max(xt))), ("acf_r_1", acf(xt, 1)), ("acf_r_2", acf(xt, 2)), ("acf_abs_1", acf([abs(v) for v in xt], 1)), ("acf_abs_5", acf([abs(v) for v in xt], 5)), ("acf_abs_20", acf([abs(v) for v in xt], 20)),
                         ("acf_sq_1", acf([v * v for v in xt], 1)), ("ljung_box_returns_p", ljung_box(xt)), ("ljung_box_squared_p", ljung_box([v * v for v in xt]))):
            same(f"{a} stats {key}", got, s[key], 1e-8)
        eq(f"{a} worst date", s["worst_date"], dates[test[xt.index(min(xt))]].isoformat()); eq(f"{a} best date", s["best_date"], dates[test[xt.index(max(xt))]].isoformat())

        # return forecasts
        fm, far = [None] * n, [None] * n; sx = sy = sxy = sxx = 0.0
        for i in range(2, n):
            j = i - 1; sx += x[j - 1]; sy += x[j]; sxy += x[j - 1] * x[j]; sxx += x[j - 1] ** 2
            fm[i] = sum(x[:i]) / i
            if i >= 3:
                b = (j * sxy - sx * sy) / (j * sxx - sx ** 2); far[i] = (sy - b * sx) / j + b * x[i - 1]
        e0 = [v for v in xt]; sse0 = sum(v * v for v in e0); res = {(r["asset"], r["model"]): r for r in rm}
        for name, f in (("zero", [0.0] * n), ("expanding mean", fm), ("AR(1)", far)):
            e = [x[i] - f[i] for i in test]; sse = sum(v * v for v in e); r = res[(a, name)]
            same(f"{a} {name} rmse", 100 * math.sqrt(sse / nt), r["rmse_pct"]); same("ratio", math.sqrt(sse / sse0), r["rmse_ratio_vs_zero"]); same("oos r2", 1 - sse / sse0, r["oos_r2_vs_zero"])
            if name != "zero":
                t, pv = dm([u * u - v * v for u, v in zip(e0, e)]); same("dm t", t, r["dm_t"], 1e-7); same("dm p", pv, r["dm_p"], 1e-6)
        for name, pred in (("AR(1) direction", [far[i] > 0 for i in test]), ("yesterday's direction", [x[i - 1] > 0 for i in test]), ("always up", [True] * nt)):
            hit = sum((xt[k] > 0) == pred[k] for k in range(nt)); qh = sum(pred) / nt; null = up * qh + (1 - up) * (1 - qh); r = res[(a, name)]
            same(f"{a} {name} hit", hit / nt, r["hit_rate"]); same("predicts up", qh, r["predicts_up_share"]); same("chance", null, r["chance_hit_rate"])
            if name != "always up":
                same("binomial p", binom_p(hit, nt, null), r["binomial_p"], 1e-6)

        # volatility forecasts and value at risk
        const, roll, ew = [None] * n, [None] * n, [None] * n; e = mean([v * v for v in x[:ROLL]]); ss = sum(v * v for v in x[:ROLL])
        for i in range(ROLL, n):
            if i > ROLL:
                e = LAM * e + (1 - LAM) * x[i - 1] ** 2; ss += x[i - 1] ** 2
            const[i] = ss / i; roll[i] = sum(v * v for v in x[i - ROLL:i]) / ROLL; ew[i] = e
        vres = {(r["asset"], r["model"]): r for r in vm}; models = {"constant": const, f"rolling {ROLL} days": roll, "exponential (0.94)": ew}
        ql = {k: [math.log(v[i]) + x[i] ** 2 / v[i] for i in test] for k, v in models.items()}; absr = [abs(v) for v in xt]
        for k, v in models.items():
            r = vres[(a, k)]; sd = [math.sqrt(v[i]) for i in test]
            same(f"{a} {k} qlike", mean(ql[k]), r["mean_qlike"]); same("mean vol", 100 * mean(sd), r["mean_volatility_pct"]); same("spearman", pearson(ranks(sd), ranks(absr)), r["spearman_vs_abs_return"], 1e-7); same("r2", pearson(sd, absr) ** 2, r["r2_vs_abs_return"], 1e-7)
            if k != "constant":
                same("gain", mean(ql["constant"]) - mean(ql[k]), r["qlike_gain_vs_constant"]); t, pv = dm([c - u for c, u in zip(ql["constant"], ql[k])]); same("dm t", t, r["dm_t"], 1e-7); same("dm p", pv, r["dm_p"], 1e-6)
            for lev, z in Z.items():
                h = [1 if xt[j] < -z * sd[j] else 0 for j in range(nt)]; ex = sum(h); row = [q for q in vb if q["asset"] == a and q["model"] == k and float(q["level"]) == lev][0]
                same(f"{a} {k} {lev} exceptions", ex, row["exceptions"]); same("expected", (1 - lev) * nt, row["expected"]); same("rate", 100 * ex / nt, row["rate_pct"])
                lk, pk = kupiec(ex, nt, 1 - lev); lc, pc = christoffersen(h); same("kupiec lr", lk, row["kupiec_lr"], 1e-7); same("kupiec p", pk, row["kupiec_p"], 1e-6); same("indep lr", lc, row["independence_lr"], 1e-7); same("indep p", pc, row["independence_p"], 1e-6)
    print(f"check.py: {n_ok} recomputed numbers agree with results/ (every statistic and test written out in plain Python)")


if __name__ == "__main__":
    main()
