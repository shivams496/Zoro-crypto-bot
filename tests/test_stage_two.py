from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
import os
from uuid import uuid4

import pandas as pd

from gym_env import ZoroCryptoEnv
from scripts.evaluate_frozen_models import common_index
from zoro.artifacts import BINANCE_USDT, LSTM_SCHEMA, YAHOO_USD, verify_artifact, write_manifest
from zoro.data import compute_indicators
from zoro.database import fetch_open_positions, fetch_trades, get_engine, init_db, process_candle
from zoro.lstm_model import get_lstm_prediction
from test_market_pipeline import candles


class _ScannerContract:
    def setUp(self):
        self.base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        settings = patch.dict(os.environ, {"DATABASE_URL": self.database_url()})
        settings.start()
        self.addCleanup(settings.stop)
        get_engine.cache_clear()
        self.addCleanup(get_engine.cache_clear)
        self.addCleanup(get_engine().dispose)
        init_db()

    def signal(self, time):
        return {"symbol": "BTC-USD", "timestamp": time, "direction": "LONG", "confidence": 80}

    def trade_for(self, position):
        action = "LONG" if position is None else "CLOSE"
        return {"symbol": "BTC-USD", "timestamp": self.base, "action": action,
                "price": 100, "qty": 1, "take_profit": 102}

    def test_concurrent_candles_use_committed_position(self):
        locked, release = Event(), Event()

        def hold(position):
            locked.set()
            if not release.wait(5):
                self.fail("Scanner transaction did not get released")
            return self.trade_for(position)

        next_bar = self.base + timedelta(hours=1)
        with ThreadPoolExecutor(2) as workers:
            first = workers.submit(process_candle, self.signal(self.base), self.base, hold)
            self.assertTrue(locked.wait(5))
            second = workers.submit(process_candle, self.signal(next_bar), next_bar, self.trade_for)
            release.set()
            self.assertEqual(first.result(timeout=8)["action"], "LONG")
            self.assertEqual(second.result(timeout=8)["action"], "CLOSE")
        self.assertEqual(fetch_open_positions(), {})

    def test_old_or_duplicate_candle_cannot_mutate_position(self):
        later = self.base + timedelta(hours=1)
        process_candle(self.signal(later), later, self.trade_for)
        def fail(_):
            self.fail("Out-of-order or duplicate candle ran the strategy")
        self.assertIsNone(process_candle(self.signal(self.base), self.base, fail))
        self.assertIsNone(process_candle(self.signal(later), later, fail))
        self.assertEqual(len(fetch_trades()), 1)
        self.assertIn("BTC-USD", fetch_open_positions())


class SQLiteScannerTests(_ScannerContract, unittest.TestCase):
    def database_url(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        return f"sqlite:///{storage.name}/scanner.db"


@unittest.skipUnless(os.getenv("ZORO_TEST_POSTGRES_URL"), "Set the URL for an isolated PostgreSQL test database")
class PostgresScannerTests(_ScannerContract, unittest.TestCase):
    def database_url(self):
        url = make_url(os.environ["ZORO_TEST_POSTGRES_URL"])
        schema = f"zoro_test_{uuid4().hex}"
        engine = create_engine(url)

        def cleanup():
            with engine.begin() as conn:
                conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
            engine.dispose()

        with engine.begin() as conn:
            conn.execute(text(f"CREATE SCHEMA {schema}"))
        self.addCleanup(cleanup)
        return url.update_query_dict({"options": f"-csearch_path={schema}"}).render_as_string(hide_password=False)


class BenchmarkAndArtifactTests(unittest.TestCase):
    def test_source_mismatch_and_tampered_file_fail_before_deserialization(self):
        with TemporaryDirectory() as temporary:
            artifact = Path(temporary) / "test.keras"
            artifact.write_bytes(b"trusted test file")
            write_manifest(artifact, LSTM_SCHEMA, BINANCE_USDT)
            approved = verify_artifact(artifact, LSTM_SCHEMA)
            frame = candles()
            frame.attrs["market_source"] = YAHOO_USD
            with (patch("zoro.lstm_model.config.LSTM_MODEL_PATH", str(artifact)),
                  patch("zoro.lstm_model.config.ALLOW_CROSS_SOURCE_MODELS", False),
                  patch("zoro.lstm_model._artifact", return_value=approved),
                  patch("zoro.lstm_model.load_model") as load):
                self.assertEqual(get_lstm_prediction(frame), (0.5, "source_mismatch"))
                load.assert_not_called()
            artifact.write_bytes(b"changed file")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify_artifact(artifact, LSTM_SCHEMA)

    def test_calendar_does_not_bridge_missing_bars(self):
        index = pd.date_range("2026-01-01", periods=10, freq="h", tz="UTC")
        self.assertTrue(common_index([index, index.delete(3)]).equals(index[4:]))

    def test_slippage_applies_on_both_entry_and_final_liquidation(self):
        bars = compute_indicators(candles()).dropna().iloc[-3:].copy()
        bars[["Open", "Close"]] = 100
        env = ZoroCryptoEnv(bars, window_size=3, slippage_bps=10, fee_rate=.001)
        env.reset()
        env.step(1)
        _, _, done, _, info = env.step(0)
        self.assertTrue(done)
        self.assertAlmostEqual(info["equity"], 1000 * .999 ** 3 / 1.001)


class SentimentTests(unittest.TestCase):
    def test_fresh_news_only_and_duplicate_titles(self):
        from time import gmtime
        from unittest.mock import MagicMock
        from zoro.sentiment import _fetch_headlines

        now = 1785590000
        feed = MagicMock()
        feed.entries = [
            {"title": "Latest", "published_parsed": gmtime(now - 10)},
            {"title": "latest", "published_parsed": gmtime(now - 20)},
            {"title": "Older", "updated_parsed": gmtime(now - 300)},
            {"title": "Stale", "published_parsed": gmtime(now - 90000)},
            {"title": "Unknown date"},
            {"title": "Future", "published_parsed": gmtime(now + 7200)},
        ]
        with (patch("zoro.sentiment.time.time", return_value=now),
              patch("zoro.sentiment.requests.get"),
              patch("feedparser.parse", return_value=feed)):
            self.assertEqual(_fetch_headlines(), ["Latest", "Older"])
