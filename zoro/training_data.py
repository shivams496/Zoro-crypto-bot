"""Reproducible input and shared calendar splits for offline model training."""
import hashlib
from pathlib import Path

import pandas as pd

from .config import config
from .data import compute_indicators, download_hourly, normalize_hourly


def load_training_data(data_dir: Path | None, period: str):
    frames = {}
    sources = {}
    for symbol in config.COINS:
        if data_dir is None:
            bars = download_hourly(symbol, period)
            sources[symbol] = "Yahoo Finance"
        else:
            path = data_dir / f"{symbol}.csv"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            raw = pd.read_csv(path, parse_dates=["Timestamp"], index_col="Timestamp")
            bars = normalize_hourly(raw)
            if len(raw) != len(bars):
                raise ValueError(f"{symbol}: CSV needs complete, unique, closed hourly candles")
            sources[symbol] = f"{path.name} sha256={digest}"
        if bars.empty:
            raise ValueError(f"{symbol}: no usable candles")
        frames[symbol] = bars

    start = max(frame.index[0] for frame in frames.values())
    end = min(frame.index[-1] for frame in frames.values())
    aligned = {symbol: compute_indicators(frame.loc[start:end].copy()).dropna()
               for symbol, frame in frames.items()}
    if end < start or any(frame.empty for frame in aligned.values()):
        raise ValueError("No shared history after indicator warm-up")
    return aligned, sources


def calendar_splits(frames: dict[str, pd.DataFrame], *fractions: float):
    """Split all coins at the same timestamps and retain earlier indicator history."""
    indices = [frame.index for frame in frames.values()]
    index = indices[0]
    if any(not index.equals(other) for other in indices[1:]):
        raise ValueError("Training frames need matching hourly calendars")
    cuts = [0, *(int(len(index) * fraction) for fraction in fractions), len(index)]
    return tuple(
        {symbol: frame.iloc[start:end] for symbol, frame in frames.items()}
        for start, end in zip(cuts, cuts[1:])
    )


def describe_partition(frames):
    index = next(iter(frames.values())).index
    return {"start": index[0].isoformat(), "end": index[-1].isoformat(), "bars_per_coin": len(index)}
