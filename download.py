"""Step 1: daily USD prices of Bitcoin and Ether from the Coin Metrics community data.

    ./venv/bin/python download.py   -> data/btc_price.csv, data/eth_price.csv, results/pull.json

Coin Metrics community data (https://github.com/coinmetrics/data, csv/btc.csv and csv/eth.csv), column PriceUSD (their daily reference price). Free for non-commercial use under CC BY-NC 4.0; attribution:
Coin Metrics (coinmetrics.io). The full files are 4 MB; only the date and PriceUSD columns are kept, and the checksums of the original downloads and of the kept tables are recorded.
"""
import csv
import hashlib
import io
import json
import ssl
import urllib.request
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
URL = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/{}.csv"
CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    info = {"pulled": date.today().isoformat(), "files": {}}
    for a in ("btc", "eth"):
        blob = urllib.request.urlopen(urllib.request.Request(URL.format(a), headers={"User-Agent": "research-portfolio (Rishit Raj Mathur)"}), context=CTX, timeout=180).read()
        rows = [(r["time"], r["PriceUSD"]) for r in csv.DictReader(io.StringIO(blob.decode("utf-8"))) if r["PriceUSD"] != ""]
        with open(HERE / "data" / f"{a}_price.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["date", "price_usd"]); w.writerows(rows)
        kept = (HERE / "data" / f"{a}_price.csv").read_bytes()
        info["files"][a] = {"url": URL.format(a), "original_bytes": len(blob), "original_sha256": hashlib.sha256(blob).hexdigest(), "kept_rows": len(rows), "kept_first": rows[0][0], "kept_last": rows[-1][0], "kept_sha256": hashlib.sha256(kept).hexdigest()}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n"); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
