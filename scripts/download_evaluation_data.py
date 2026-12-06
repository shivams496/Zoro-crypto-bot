"""Rebuild the public hourly Binance spot CSVs used by the recorded experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ARCHIVE = "https://data.binance.vision/data/spot/monthly/klines"
COINS = ("BTC", "ETH", "SOL", "BNB", "ADA")
MONTHS = tuple(f"2025-{month:02}" for month in range(1, 7))


def download(pair):
    coin, month = pair
    ticker = f"{coin}USDT"
    filename = f"{ticker}-1h-{month}"
    url = f"{ARCHIVE}/{ticker}/1h/{filename}.zip"
    with urlopen(url, timeout=30) as response:
        data = response.read()
    with urlopen(url + ".CHECKSUM", timeout=30) as response:
        expected = response.read().decode("ascii").split()[0]
    if hashlib.sha256(data).hexdigest() != expected.lower():
        raise ValueError(f"Checksum mismatch for {filename}")
    with ZipFile(BytesIO(data)) as archive:
        with archive.open(filename + ".csv") as csv:
            bars = pd.read_csv(csv, header=None, usecols=range(6))
    bars.columns = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
    bars["Timestamp"] = pd.to_datetime(bars["Timestamp"], unit="us", utc=True)
    return coin, bars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="A new directory for the CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=6) as pool:
        downloaded = list(pool.map(download, [(coin, month) for coin in COINS for month in MONTHS]))
    for coin in COINS:
        frame = pd.concat([bars for asset, bars in downloaded if asset == coin])
        frame.to_csv(args.output_dir / f"{coin}-USD.csv", index=False)
        print(f"{coin}/USDT: {len(frame)} hourly candles")


if __name__ == "__main__":
    main()
