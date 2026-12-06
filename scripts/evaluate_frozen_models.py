"""Compare the published artifacts on matching, post-training calendars from two feeds."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retrain_lstm import FEATURES, HORIZON, SEQUENCE_LEN
from train_rl_agent import evaluate_on_coin
from zoro.artifacts import BINANCE_USDT, YAHOO_USD, LSTM_SCHEMA, PPO_SCHEMA, verify_artifact
from zoro.config import config
from zoro.data import HOUR, OHLCV, compute_indicators, normalize_hourly

MARKETS = (BINANCE_USDT, YAHOO_USD)
SLIPPAGE_BPS = (0, 5, 15)


def common_index(indices):
    index = indices[0]
    for other in indices[1:]:
        index = index.intersection(other)
    if index.empty:
        raise ValueError("The feeds have no shared timestamps")
    gaps = np.flatnonzero(index.to_series().diff().iloc[1:].ne(HOUR)) + 1
    starts = np.r_[0, gaps]
    ends = np.r_[gaps, len(index)]
    longest = int(np.argmax(ends - starts))
    return index[starts[longest]:ends[longest]]


def read_snapshots(paths):
    feeds, hashes = {}, {}
    for market, directory in zip(MARKETS, paths):
        feeds[market], hashes[market] = {}, {}
        for symbol in config.COINS:
            path = directory / f"{symbol}.csv"
            with path.open("rb") as csv:
                hashes[market][symbol] = file_digest(csv, "sha256").hexdigest()
            frame = pd.read_csv(path, parse_dates=["Timestamp"], index_col="Timestamp")
            frame = frame[OHLCV].sort_index()
            frame.index = pd.to_datetime(frame.index, utc=True)
            if not frame.index.is_unique or frame.empty:
                raise ValueError(f"{market} {symbol} requires nonempty, unique hourly candles")
            feeds[market][symbol] = frame
    shared = common_index([df.index for feed in feeds.values() for df in feed.values()])
    inputs = {market: {symbol: compute_indicators(normalize_hourly(df.loc[shared])).dropna()
                       for symbol, df in feed.items()} for market, feed in feeds.items()}
    if len(shared) < 49 + SEQUENCE_LEN + HORIZON + 24:
        raise ValueError("Shared continuous calendar is too short")
    if any(not df.index.equals(shared[49:]) for feed in inputs.values() for df in feed.values()):
        raise ValueError("Unexpected invalid candles inside the shared continuous calendar")
    return inputs, hashes, shared


def probability_series(model, frame):
    features = frame[FEATURES].to_numpy(dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(features, SEQUENCE_LEN, axis=0).swapaxes(1, 2)
    probabilities = np.concatenate([
        np.asarray(model(windows[i:i + 256], training=False)).ravel()
        for i in range(0, len(windows), 256)
    ])
    if not (np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()):
        raise ValueError("Invalid LSTM probabilities")
    return pd.Series(probabilities, index=frame.index[SEQUENCE_LEN - 1:])


def classification(probability, future_up, persistence, majority):
    actual = future_up.to_numpy(dtype=bool)
    predicted = probability.to_numpy() > 0.5
    return {
        "samples": len(actual),
        "accuracy": float(np.mean(predicted == actual)),
        "balanced_accuracy": float((predicted[actual].mean() + (~predicted[~actual]).mean()) / 2)
        if actual.any() and not actual.all() else None,
        "training_majority_accuracy": float(np.mean(actual == majority)),
        "trailing_four_hour_direction_accuracy": float(np.mean(actual == persistence.to_numpy())),
        "brier": float(np.mean((probability.to_numpy() - actual) ** 2)),
        "constant_half_brier": 0.25,
    }


def trade_benchmarks(agent, frame, probabilities):
    def ppo(observation):
        action, _ = agent.predict(observation, deterministic=True)
        return np.asarray(action).item()

    def rsi(observation):
        value = observation[0] * 50 + 50
        if value < config.RSI_OVERSOLD:
            return 1
        if value > config.RSI_OVERBOUGHT:
            return 2
        return 0

    results = {}
    for cost in SLIPPAGE_BPS:
        # One score per decision candle. The final close liquidates the open position.
        signals = iter(probabilities.iloc[:-1])
        policies = {"cash": lambda obs: 0, "buy_hold": lambda obs: 1, "rsi": rsi,
                    "lstm_threshold": lambda obs: 1 if next(signals) > 0.5 else 2, "ppo": ppo}
        results[str(cost)] = {
            name: evaluate_on_coin(policy, frame, slippage_bps=cost) for name, policy in policies.items()
        }
    return results


def evaluate(paths, model_dir):
    from stable_baselines3 import PPO
    from tensorflow.keras.models import load_model

    feeds, hashes, shared = read_snapshots(paths)
    lstm = verify_artifact(model_dir / "lstm-hourly-v1.keras", LSTM_SCHEMA)
    ppo = verify_artifact(model_dir / "ppo-hourly-v1.zip", PPO_SCHEMA)
    lstm_original = json.loads((model_dir / "lstm-report.json").read_text())
    ppo_original = json.loads((model_dir / "ppo-report.json").read_text())
    last_seen = max(pd.Timestamp(lstm_original["partitions"]["test"]["end"]), pd.Timestamp(ppo_original["test"]["end"]))
    if shared[0] <= last_seen:
        raise ValueError("Benchmark begins before the published experiment ends")
    lstm_model = load_model(lstm.path, safe_mode=True, compile=False)
    ppo_model = PPO.load(ppo.path, device="cpu")

    report = {
        "first_shared_bar_open_utc": shared[0].isoformat(), "last_shared_bar_open_utc": shared[-1].isoformat(),
        "shared_bars_per_asset": len(shared), "fee_bps_per_side": config.FEE_RATE * 10000,
        "slippage_bps_per_side": SLIPPAGE_BPS, "csv_sha256": hashes,
        "artifact_sha256": {"lstm": lstm.sha256, "ppo": ppo.sha256},
        "markets": {}, "feed_comparison": {},
    }
    for market, feed in feeds.items():
        assets = {}
        pooled = []
        for symbol, frame in feed.items():
            scores = probability_series(lstm_model, frame)
            labels = (frame.Close.shift(-HORIZON) > frame.Close).loc[scores.index[:-HORIZON]]
            recent = (frame.Close > frame.Close.shift(HORIZON)).loc[labels.index]
            evaluated = scores.loc[labels.index]
            pooled.append((evaluated, labels, recent))
            assets[symbol] = {
                "direction": classification(evaluated, labels, recent, lstm_original["training_majority_label"]),
                "trading": trade_benchmarks(ppo_model, frame.loc[scores.index], scores),
            }
        report["markets"][market] = {
            "pooled_direction": classification(
                *(pd.concat(series) for series in zip(*pooled)), lstm_original["training_majority_label"],
            ),
            "assets": assets,
        }
    for symbol in config.COINS:
        binance, yahoo = (feeds[market][symbol].Close for market in MARKETS)
        report["feed_comparison"][symbol] = {
            "median_absolute_close_difference_bps_relative_to_yahoo": float((binance / yahoo - 1).abs().median() * 10000),
            "hourly_return_correlation": float(binance.pct_change().corr(yahoo.pct_change())),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binance-dir", type=Path, required=True)
    parser.add_argument("--yahoo-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate((args.binance_dir, args.yahoo_dir), args.models)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
