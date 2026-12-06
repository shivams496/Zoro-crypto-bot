import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from gym_env import ZoroCryptoEnv
from train_rl_agent import evaluate_on_coin
from zoro.backtest import _compute_metrics, _simulate
from zoro.config import config
from zoro.data import compute_indicators, latest_scalars, normalize_hourly
from zoro.lstm_model import FEATURES, SEQUENCE_LEN, get_lstm_prob, latest_input
from zoro.rl_agent import build_obs_vector
from zoro.signals import run_signal_engine
from zoro.training_data import calendar_splits


def candles(size=180):
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, size)))
    return pd.DataFrame({
        "Open": close * .99, "Close": close, "High": close * 1.02, "Low": close * .98,
        "Volume": rng.integers(10, 200, size),
    }, index=pd.date_range("2025-01-01", periods=size, freq="h", tz="UTC"))


class MarketPipelineTests(unittest.TestCase):
    def test_provider_normalization_keeps_only_closed_continuous_bars(self):
        current = pd.Timestamp.now(tz="UTC").floor("h")
        raw = candles(10)
        raw.index = pd.date_range(end=current, periods=10, freq="h")
        raw = raw.drop(raw.index[3])
        raw.columns = pd.MultiIndex.from_product([raw.columns, ["BTC-USD"]])
        clean = normalize_hourly(raw)
        self.assertEqual(len(clean), 5)
        self.assertEqual(clean.index[-1], current - pd.Timedelta(hours=1))
        self.assertEqual(clean.index[0], current - pd.Timedelta(hours=5))

    def test_features_are_causal_and_share_the_inference_schema(self):
        raw = candles()
        features = compute_indicators(raw.copy())
        changed_future = raw.copy()
        changed_future.iloc[140:] *= 3
        modified = compute_indicators(changed_future)
        pd.testing.assert_frame_equal(features.iloc[:140], modified.iloc[:140])
        expected = features[FEATURES].iloc[140 - SEQUENCE_LEN:140].to_numpy(dtype=np.float32)
        np.testing.assert_array_equal(latest_input(raw.iloc[:140])[0], expected)
        np.testing.assert_array_equal(latest_input(raw, offset=40)[0], expected)

        env = ZoroCryptoEnv(features.iloc[139:].dropna(), window_size=len(features) - 139)
        observed, _ = env.reset(seed=42)
        inferred = build_obs_vector(latest_scalars(features.iloc[:140]), lstm_prob=0.99, sentiment_score=0.9)
        np.testing.assert_array_equal(observed, inferred)
        self.assertTrue(env.observation_space.contains(observed))
        self.assertEqual(observed[5], 0)
        self.assertEqual(observed[7], 0)
        self.assertAlmostEqual(float(observed[8]), raw.Close.iloc[139] / raw.Close.iloc[115] - 1, places=7)

    def test_neutral_lstm_fallback_for_gaps_or_invalid_inputs(self):
        bars = candles()
        gapped = bars.drop(bars.index[-3])
        self.assertIsNone(latest_input(gapped))
        with patch("zoro.lstm_model.load_model", return_value=None):
            self.assertEqual(get_lstm_prob(bars), 0.5)
        self.assertEqual(get_lstm_prob(bars.Close), 0.5)

    def test_shared_calendar_boundaries(self):
        bars = candles()
        train, validation, test = calendar_splits({"A": bars, "B": bars.copy()}, .70, .85)
        self.assertLess(train["A"].index[-1], validation["B"].index[0])
        self.assertLess(validation["A"].index[-1], test["B"].index[0])
        with self.assertRaises(ValueError):
            calendar_splits({"A": bars, "B": bars.iloc[1:]}, .70, .85)

    def test_rsi_handles_all_gains_and_flat_markets(self):
        bars = candles()
        bars["Close"] = np.arange(len(bars)) + 100
        self.assertEqual(compute_indicators(bars.copy()).RSI.iloc[-1], 100)
        bars[["Close", "High", "Low", "Open"]] = 100
        bars["Volume"] = 0
        indicators = compute_indicators(bars)
        self.assertEqual(indicators.RSI.iloc[-1], 50)
        self.assertEqual(indicators.BB_Position.iloc[-1], 0.5)
        self.assertEqual(indicators.Volume_Ratio.iloc[-1], 1)

    def test_bearish_sentiment_supports_short_signal(self):
        bars = compute_indicators(candles())
        bars.loc[bars.index[-1], "RSI"] = 90
        with patch("zoro.signals.get_rl_prediction", return_value=("HOLD", "disabled")):
            bullish = run_signal_engine("BTC-USD", bars, sentiment_score=0.6)
            bearish = run_signal_engine("BTC-USD", bars, sentiment_score=-0.6)
        self.assertEqual(bearish.direction, "SHORT")
        self.assertEqual(bearish.gate_points["FinBERT"], 6)
        self.assertEqual(bullish.gate_points["FinBERT"], -6)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.bars = compute_indicators(candles()).iloc[-4:].copy()
        self.bars["Open"] = [100, 120, 150, 160]
        self.bars["Close"] = [100, 130, 145, 170]
        self.bars["RSI"] = [10, 90, 50, 50]

    def test_ppo_next_open_execution_and_both_fees(self):
        env = ZoroCryptoEnv(self.bars, 4, fee_rate=.01)
        env.reset(seed=4)
        _, reward1, done, _, _ = env.step(1)
        self.assertFalse(done)
        _, reward2, _, _, _ = env.step(2)
        expected_equity = 1000 * .99 * 150 / 120 * .99
        self.assertAlmostEqual(env.equity_curve[-1], expected_equity)
        self.assertAlmostEqual(env.trade_returns[0], expected_equity / 1000 - 1)
        self.assertAlmostEqual(reward1 + reward2, np.log(expected_equity / 1000))
        _, _, done, _, _ = env.step(0)
        self.assertTrue(done)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_evaluation_covers_full_period_and_liquidates(self):
        result = evaluate_on_coin(lambda obs: 1, self.bars)
        self.assertEqual(result["closed_trades"], 1)
        self.assertAlmostEqual(result["total_return"], (1 - config.FEE_RATE) ** 2 * 170 / 120 - 1)
        cash = evaluate_on_coin(lambda obs: 0, self.bars)
        self.assertEqual(cash["total_return"], 0)
        self.assertIsNone(cash["hourly_sharpe_annualized"])

    def test_backtest_does_not_double_count_invested_cash(self):
        trades, equity = _simulate(self.bars, "rsi")
        self.assertAlmostEqual(equity.iloc[1], 10_000 * (1 - config.FEE_RATE) * 130 / 120)
        self.assertAlmostEqual(equity.iloc[-1], 10_000 * (1 - config.FEE_RATE) ** 2 * 150 / 120)
        self.assertEqual(trades[0]["entry"], 120)
        self.assertEqual(trades[0]["exit"], 150)
        self.assertEqual(_compute_metrics(trades, equity, "BTC-USD", "rsi").n_trades, 1)

    def test_random_windows_respect_gym_seed(self):
        bars = compute_indicators(candles()).dropna()
        env = ZoroCryptoEnv(bars, 25)
        first, _ = env.reset(seed=42)
        start = env.start_step
        second, _ = env.reset(seed=42)
        self.assertEqual(start, env.start_step)
        np.testing.assert_array_equal(first, second)
