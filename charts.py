"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_prices.png, 02_clustering.png, 03_autocorrelation.png, 04_forecasts.png, 05_var.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
START, TEST, LAM, ROLL = "2016-01-01", "2018-01-01", 0.94, 30
PRICE = {a: pd.read_csv(HERE / "data" / f"{a}_price.csv", parse_dates=["date"]).set_index("date")["price_usd"] for a in ("btc", "eth")}
RM = pd.read_csv(R / "return_models.csv"); VB = pd.read_csv(R / "var_backtest.csv")


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def returns(a):
    p = PRICE[a][START:]; return np.log(p / p.shift(1)).dropna()


def ewma_sd(r):
    x = r.to_numpy(); s2 = np.full(len(x), np.nan); e = np.mean(x[:ROLL] ** 2)
    for i in range(ROLL, len(x)):
        e = LAM * e + (1 - LAM) * x[i - 1] ** 2 if i > ROLL else e; s2[i] = e
    return pd.Series(np.sqrt(s2), index=r.index)


def prices(ax):
    for a, c, lab in (("btc", ORANGE, "Bitcoin"), ("eth", BLUE, "Ether")):
        p = PRICE[a]["2016-01-01":]; ax.plot(p.index, p, color=c, linewidth=1.6, label=lab)
    ax.set_yscale("log"); ax.set_yticks([10, 100, 1000, 10000, 100000]); ax.set_yticklabels(["10", "100", "1,000", "10,000", "100,000"]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.axvline(pd.Timestamp(TEST), color=DIM, linestyle=":", linewidth=1); ax.text(pd.Timestamp(TEST), 14, "  forecasts scored from here", color=DIM, fontsize=9)
    ax.set_ylabel("USD (log scale)"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left"); ax.set_title("Daily price of Bitcoin and Ether")


def clustering(ax):
    r = np.expm1(returns("btc")[TEST:]); sd = ewma_sd(returns("btc"))[TEST:]                       # the daily price change, not the log return
    ax.vlines(r.index, 0, 100 * r.abs(), color="#5a5a58", linewidth=0.8); ax.plot(sd.index, 100 * sd, color=ORANGE, linewidth=1.8, label="exponentially weighted forecast of the day's volatility")
    ax.set_ylim(0, 22); ax.set_ylabel("% per day"); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right"); ax.set_title("Bitcoin: absolute daily return (grey) and the volatility forecast made the day before")
    m = r.abs().idxmax(); ax.annotate(f"{m:%d %b %Y}: {100 * r[m]:.0f}%", (m, 100 * abs(r[m]) if 100 * abs(r[m]) < 21 else 21), xytext=(30, -2), textcoords="offset points", color=INK, fontsize=9)


def autocorr(axes):
    r = returns("btc")[TEST:].to_numpy(); n = len(r); band = 1.96 / np.sqrt(n)
    def acf(x, k):
        m = x.mean(); return ((x[:-k] - m) * (x[k:] - m)).sum() / ((x - m) ** 2).sum()
    for ax, x, col, ttl in ((axes[0], r, BLUE, "Daily returns"), (axes[1], np.abs(r), ORANGE, "Absolute daily returns")):
        ax.bar(range(1, 31), [acf(x, k) for k in range(1, 31)], color=col, width=0.7); ax.axhspan(-band, band, color="#2a2a2a", alpha=0.8, linewidth=0); ax.axhline(0, color=DIM, linewidth=0.8)
        ax.set_xlabel("lag in days"); ax.set_title(ttl, fontsize=12); ax.set_ylim(-0.1, 0.2); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("autocorrelation (grey band: what chance gives)")


def forecasts(axes):
    ax = axes[0]; t = RM[RM["model"].isin(["expanding mean", "AR(1)"])]; y = 0
    for a, c in (("btc", ORANGE), ("eth", BLUE)):
        for m in ("expanding mean", "AR(1)"):
            r = t[(t["asset"] == a) & (t["model"] == m)].iloc[0]; ax.scatter(r["rmse_ratio_vs_zero"], y, s=70, color=c, zorder=4); ax.text(r["rmse_ratio_vs_zero"] + 0.0004, y, f"p = {r['dm_p']:.2f}", va="center", fontsize=8.5, color=INK); y += 1
    ax.axvline(1, color=DIM, linestyle="--", linewidth=1); ax.set_yticks(range(4)); ax.set_yticklabels(["Bitcoin: expanding mean", "Bitcoin: AR(1)", "Ether: expanding mean", "Ether: AR(1)"]); ax.set_ylim(-0.6, 3.6); ax.invert_yaxis()
    ax.set_xlim(0.998, 1.008); ax.set_xlabel("forecast error relative to 'no change' (1 = equal; above 1 = worse)"); ax.set_title("Predicting the size of the move", fontsize=12); ax.grid(axis="y", visible=False)
    ax = axes[1]; d = RM[RM["model"].isin(["AR(1) direction", "yesterday's direction", "always up"])]; x = np.arange(3); w = 0.36
    for dx, a, c in ((-w / 2, "btc", ORANGE), (w / 2, "eth", BLUE)):
        v = [100 * d[(d["asset"] == a) & (d["model"] == m)].iloc[0]["hit_rate"] for m in ("AR(1) direction", "yesterday's direction", "always up")]; ax.bar(x + dx, v, width=w * 0.92, color=c, label="Bitcoin" if a == "btc" else "Ether")
        for xi, vi in zip(x + dx, v):
            ax.text(xi, vi + 0.3, f"{vi:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(50, color=DIM, linestyle="--", linewidth=1); ax.set_ylim(40, 56); ax.set_xticks(x); ax.set_xticklabels(["AR(1)\ndirection", "yesterday's\ndirection", "always\nup"]); ax.set_ylabel("% of days the direction was right")
    ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right"); ax.set_title("Predicting up or down", fontsize=12); ax.grid(axis="x", visible=False)


def var(axes):
    names = ["constant", "rolling 30 days", "exponential (0.94)"]
    for ax, lev in zip(axes, (0.95, 0.99)):
        x = np.arange(3); w = 0.36
        for dx, a, c in ((-w / 2, "btc", ORANGE), (w / 2, "eth", BLUE)):
            v = [VB[(VB["asset"] == a) & (VB["model"] == m) & (VB["level"] == lev)].iloc[0]["rate_pct"] for m in names]; ax.bar(x + dx, v, width=w * 0.92, color=c, label="Bitcoin" if a == "btc" else "Ether")
            for xi, vi in zip(x + dx, v):
                ax.text(xi, vi + 0.06 * (6 if lev == 0.95 else 1), f"{vi:.1f}%", ha="center", fontsize=8.5, color=INK)
        ax.axhline(100 * (1 - lev), color=GREEN, linestyle="--", linewidth=1.2, label="expected frequency (5% left, 1% right)" if lev == 0.99 else None)
        ax.set_xticks(x); ax.set_xticklabels(["constant", "30 days", "exponential"]); ax.set_title(f"{int(100 * lev)}% value at risk: days the loss was worse", fontsize=12); ax.grid(axis="x", visible=False); ax.set_ylabel("% of days")
    axes[0].set_ylim(0, 6.5); axes[1].set_ylim(0, 3.2); axes[1].legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.9))


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14, 8)); g = fig.add_gridspec(1, 2, width_ratios=[1.35, 1]); a = fig.add_subplot(g[0]); b = fig.add_subplot(g[1])
    clustering(a); a.set_title("Bitcoin's daily move (grey) and the forecast of its size (orange)", fontsize=14)
    d = RM[RM["model"].isin(["AR(1) direction", "yesterday's direction", "always up"])]; x = np.arange(3); w = 0.36
    for dx, asset, c in ((-w / 2, "btc", ORANGE), (w / 2, "eth", BLUE)):
        v = [100 * d[(d["asset"] == asset) & (d["model"] == m)].iloc[0]["hit_rate"] for m in ("AR(1) direction", "yesterday's direction", "always up")]; b.bar(x + dx, v, width=w * 0.92, color=c, label="Bitcoin" if asset == "btc" else "Ether")
        for xi, vi in zip(x + dx, v):
            b.text(xi, vi + 0.3, f"{vi:.1f}", ha="center", fontsize=10, color=INK)
    b.axhline(50, color=DIM, linestyle="--", linewidth=1); b.set_ylim(40, 56); b.set_xticks(x); b.set_xticklabels(["AR(1)\ndirection", "yesterday's\ndirection", "always\nup"]); b.set_ylabel("% of days the direction was right"); b.legend(frameon=False, labelcolor=INK, loc="upper right"); b.grid(axis="x", visible=False)
    b.set_title("Calling up or down: no better than a coin", fontsize=14)
    fig.suptitle("Can anyone forecast Bitcoin? The direction of the next day, no. The size of the swings, a little", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.8)); prices(ax); save(fig, "01_prices.png")
    fig, ax = plt.subplots(figsize=(10, 3.8)); clustering(ax); save(fig, "02_clustering.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True); autocorr(axes); save(fig, "03_autocorrelation.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.15, 1]}); forecasts(axes); save(fig, "04_forecasts.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8)); var(axes); save(fig, "05_var.png")


if __name__ == "__main__":
    main()
