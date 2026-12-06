"""Hourly market data and causal technical features shared by all entry points."""
from datetime import timedelta
import logging
from threading import Lock

from .artifacts import YAHOO_USD

import numpy as np
import pandas as pd

from .config import config

log = logging.getLogger(__name__)
_DOWNLOAD_LOCK = Lock()
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
HOUR = pd.Timedelta(hours=1)
PPO_FEATURES = (
    "rsi_norm", "macd_norm", "bb_position", "trend", "volume_ratio",
    "sentiment", "momentum_norm", "lstm_centred", "daily_return", "atr_norm",
)


def normalize_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize a single ticker's closed candles and retain its latest continuous run."""
    bars = raw.copy()
    if isinstance(bars.columns, pd.MultiIndex):
        bars.columns = bars.columns.get_level_values(0)
    if not bars.columns.is_unique:
        raise ValueError("Expected exactly one ticker")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError("Expected hourly timestamp index")
    bars.index = pd.to_datetime(bars.index, utc=True)
    bars = bars.loc[~bars.index.duplicated(keep="last"), OHLCV].sort_index().astype(float)
    bars = bars.loc[bars.index < pd.Timestamp.now(tz="UTC").floor("h")]
    valid = (
        np.isfinite(bars).all(axis=1)
        & bars[OHLCV[:4]].gt(0).all(axis=1)
        & bars["High"].ge(bars[["Open", "Close", "Low"]].max(axis=1))
        & bars["Low"].le(bars[["Open", "Close"]].min(axis=1))
        & bars["Volume"].ge(0)
        & (bars.index == bars.index.floor("h"))
    )
    if len(bars) and not valid.iloc[-1]:
        raise ValueError("Latest closed candle is invalid")
    bars = bars.loc[valid]
    gaps = np.flatnonzero(bars.index.to_series().diff().iloc[1:].ne(HOUR))
    return bars.iloc[gaps[-1] + 1:] if len(gaps) else bars


def download_hourly(symbol: str, period: str) -> pd.DataFrame:
    import yfinance as yf

    with _DOWNLOAD_LOCK:
        raw = yf.download(symbol, period=period, interval="1h", auto_adjust=False,
                          progress=False, threads=False, timeout=10)
    if raw.empty:
        raise ValueError("Provider returned no candles")
    bars = normalize_hourly(raw)
    bars.attrs["market_source"] = YAHOO_USD
    return bars


def fetch_crypto_data(symbol: str) -> pd.DataFrame | None:
    """Fetch recent closed candles and keep indicator warm-up rows for model parity."""
    try:
        bars = download_hourly(symbol, config.PERIOD)
        if len(bars) < 50 or pd.Timestamp.now(tz="UTC") - bars.index[-1] > timedelta(hours=3):
            raise ValueError("Insufficient or stale hourly candles")
        return compute_indicators(bars)
    except Exception as exc:
        log.warning("Market data unavailable for %s (%s)", symbol, type(exc).__name__)
        return None


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators in place using current and earlier bars only."""
    close = df["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = (100 * gain / (gain + loss)).mask((gain == 0) & (loss == 0), 50)

    df["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    middle = close.rolling(20).mean()
    band = 2 * close.rolling(20).std()
    df["BB_Middle"] = df["SMA_20"] = middle
    df["BB_Upper"] = middle + band
    df["BB_Lower"] = middle - band
    df["BB_Width"] = 2 * band / middle
    df["BB_Position"] = ((close - df["BB_Lower"]) / (2 * band)).mask(band == 0, 0.5)

    previous_close = close.shift()
    ranges = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs(),
    ], axis=1)
    df["ATR"] = ranges.max(axis=1).rolling(14).mean()
    df["SMA_50"] = close.rolling(50).mean()
    df["Momentum"] = close.pct_change(12, fill_method=None)
    volume_mean = df["Volume"].rolling(20).mean()
    df["Volume_Ratio"] = (df["Volume"] / volume_mean).mask(volume_mean == 0, 1)
    df["Daily_Return"] = close.pct_change(24, fill_method=None)
    return df


def ppo_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Shared ten-column PPO schema with neutral historical sentiment and LSTM slots."""
    price = df["Close"]
    features = pd.DataFrame({
        "rsi_norm": (df["RSI"] - 50) / 50,
        "macd_norm": df["MACD"] / price,
        "bb_position": df["BB_Position"],
        "trend": np.sign(df["SMA_20"] - df["SMA_50"]),
        "volume_ratio": df["Volume_Ratio"] - 1,
        "sentiment": 0.0,
        "momentum_norm": df["Momentum"],
        "lstm_centred": 0.0,
        "daily_return": df["Daily_Return"],
        "atr_norm": df["ATR"] / price,
    }, index=df.index)
    return features.loc[:, list(PPO_FEATURES)].clip(-3, 3).astype(np.float32)


def latest_scalars(df: pd.DataFrame) -> dict:
    return ppo_market_features(df.iloc[[-1]]).iloc[0].to_dict()
