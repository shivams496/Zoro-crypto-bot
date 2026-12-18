from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from threading import Event
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import requests
from sqlalchemy.exc import SQLAlchemyError
from streamlit import cache_data
from streamlit.testing.v1 import AppTest

import api
from api import app
from zoro.public_work import MarketWork
from zoro.config import config
from trader import run_loop
from zoro.alerts import send_telegram
from zoro.data import compute_indicators
from zoro.database import (
    fetch_latest_signals, fetch_scan_watermarks, fetch_trades, get_engine, init_db, record_scan,
)
from zoro.signals import SignalResult

from test_market_pipeline import candles


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        db = Path(temporary.name) / "test.db"
        log = Path(temporary.name) / "trades.json"
        env = patch.dict(os.environ, {"DATABASE_URL": f"sqlite:///{db}", "ZORO_TRADE_LOG": str(log)})
        env.start()
        self.addCleanup(env.stop)
        get_engine.cache_clear()
        gate = patch("api._explanation_work", MarketWork(config.COINS, ttl=60, failure_ttl=30, cooldown=5))
        gate.start()
        self.addCleanup(gate.stop)

        def dispose():
            get_engine().dispose()
            get_engine.cache_clear()

        self.addCleanup(dispose)

    def test_trader_restart_api_state_and_close(self):
        client = TestClient(app)
        bars = compute_indicators(candles())
        result = SignalResult("BTC-USD", 100, 20, "LONG", 80, atr=2, stop_loss=97)

        def one_scan(frame, signal):
            stop = Event()
            stop.wait = lambda _: stop.set()
            clock = frame.index[-1].to_pydatetime() + timedelta(hours=1, minutes=1)
            with (patch("trader.datetime") as scanner_clock,
                  patch("trader.config.COINS", {"BTC-USD": "BTCUSDT"}),
                  patch("trader.fetch_crypto_data", return_value=frame),
                  patch("trader.run_signal_engine", return_value=signal),
                  patch("trader.send_telegram"), patch("trader.send_email")):
                scanner_clock.now.return_value = clock
                run_loop(stop)

        with client:
            self.assertEqual(client.get("/status").json()["scanner_status"], "awaiting_data")
            one_scan(bars.iloc[:-1], result)
            one_scan(bars.iloc[:-1], result)
            self.assertIn("BTC-USD", fetch_scan_watermarks())
            signal_data = client.get("/signal", params={"symbol": "BTC-USD"}).json()
            self.assertEqual(len(signal_data), 1)
            self.assertEqual(signal_data[0]["direction"], "LONG")
            self.assertEqual(len(fetch_trades()), 1)
            self.assertEqual(client.get("/status").json()["open_positions"], 1)

            one_scan(bars, SignalResult("BTC-USD", 108, 55, "FLAT", 50))
            trades = client.get("/trades", params={"limit": 1}).json()
            self.assertEqual(trades[0]["action"], "CLOSE")
            self.assertAlmostEqual(trades[0]["pnl"], 7.792)
            self.assertEqual(client.get("/status").json()["open_positions"], 0)
            summary = client.get("/backtest").json()["coins"][0]
            self.assertAlmostEqual(summary["total_pnl"], trades[0]["pnl"])
            self.assertEqual(summary["total_trades"], 1)

    def test_stale_candle_cannot_trigger_a_late_fill(self):
        frame = compute_indicators(candles())
        stop = Event()
        stop.wait = lambda _: stop.set()
        with (patch("trader.config.COINS", {"BTC-USD": "BTCUSDT"}),
              patch("trader.fetch_crypto_data", return_value=frame),
              patch("trader.run_signal_engine") as strategy):
            run_loop(stop)
            strategy.assert_not_called()
        with TestClient(app) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
            market = next(row for row in client.get("/status").json()["markets"] if row["symbol"] == "BTC-USD")
            self.assertEqual(market["status"], "stale")
            self.assertIsNone(market["last_candle_at"])

    def test_explanation_backpressure_skips_market_work(self):
        with (TestClient(app) as client, api._explanation_work._lock,
              patch("api.fetch_crypto_data") as download):
            result = client.get("/explain?symbol=BTC-USD")
            self.assertEqual(result.status_code, 429)
            self.assertEqual(result.headers["Retry-After"], "5")
            download.assert_not_called()

    def test_database_startup_failure_does_not_echo_connection_string(self):
        with patch.dict(os.environ, {"DATABASE_URL": "malformed-connection-with-private-detail"}):
            with self.assertRaisesRegex(RuntimeError, "Database initialization failed") as failure:
                init_db()
        self.assertNotIn("private-detail", str(failure.exception))
        self.assertTrue(failure.exception.__suppress_context__)

    def test_failed_fill_rolls_back_candle_claim_and_signal(self):
        init_db()
        candle = datetime(2025, 1, 1, tzinfo=timezone.utc)
        signal = {"symbol": "BTC-USD", "timestamp": candle, "direction": "LONG", "confidence": 70}
        invalid_fill = {"symbol": "BTC-USD", "timestamp": candle}
        with self.assertRaises(SQLAlchemyError):
            record_scan(signal, invalid_fill)
        self.assertEqual(fetch_latest_signals(), [])
        self.assertEqual(fetch_scan_watermarks(), {})
        self.assertTrue(record_scan(signal))
        self.assertFalse(record_scan(signal))
        self.assertEqual(fetch_scan_watermarks(), {"BTC-USD": candle})

    def test_read_only_explanation_and_errors(self):
        bars = compute_indicators(candles())
        with (TestClient(app) as client, patch("api.fetch_crypto_data", return_value=bars) as fetch,
              patch("api.run_signal_engine", return_value=SignalResult("ETH-USD", 100, 50, "FLAT", 50))):
            self.assertEqual(client.get("/explain", params={"symbol": "../bad"}).status_code, 404)
            fetch.assert_not_called()
            response = client.get("/explain", params={"symbol": "ETH-USD"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["feature_contributions"], [])
            self.assertEqual(client.get("/explain", params={"symbol": "ETH-USD"}).json(), response.json())
            self.assertEqual(client.get("/explain", params={"symbol": "BTC-USD"}).status_code, 429)
            fetch.assert_called_once_with("ETH-USD")
            self.assertEqual(client.get("/trades", params={"limit": 900}).status_code, 422)
            with patch("api.fetch_trades", side_effect=SQLAlchemyError("private detail")):
                response = client.get("/trades")
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("private detail", response.text)

    def test_alert_network_failure_never_logs_url_or_token(self):
        out = io.StringIO()
        with (patch("zoro.alerts.config.TELEGRAM_TOKEN", "redact-me"),
              patch("zoro.alerts.config.TELEGRAM_CHAT_ID", "test-chat"),
              patch("zoro.alerts.requests.post", side_effect=requests.ConnectionError("redact-me")),
              patch("sys.stdout", out)):
            self.assertFalse(send_telegram("test message"))
        self.assertNotIn("redact-me", out.getvalue())

    def test_dashboard_renders_with_and_without_market_data(self):
        for bars in (None, compute_indicators(candles())):
            with self.subTest(market_data=bars is not None):
                cache_data.clear()
                with (patch("zoro.data.fetch_crypto_data", return_value=bars),
                      patch("requests.get", side_effect=requests.ConnectionError)):
                    page = AppTest.from_file(Path(__file__).resolve().parents[1] / "dashboard.py", default_timeout=20).run()
                self.assertEqual(len(page.exception), 0, page.exception)
                self.assertEqual(len(page.tabs), 6)


    def test_overview_shows_chart_and_trades_when_eth_candles_are_unavailable(self):
        cache_data.clear()
        bars = compute_indicators(candles())
        trade = {"timestamp": "2026-01-01T00:00:00Z", "symbol": "BTC-USD", "action": "LONG",
                 "price": 100, "rsi": None}
        status = {"scanner_status": "degraded", "open_positions": 1, "markets": []}
        responses = {"/status": status, "/trades": [trade]}

        def fake_api(url, **kwargs):
            payload = responses.get("/" + url.rsplit("/", 1)[-1], {})
            return SimpleNamespace(ok=True, json=lambda: payload)

        with (patch("zoro.data.fetch_crypto_data", side_effect=lambda symbol: None if symbol == "ETH-USD" else bars),
              patch("requests.get", side_effect=fake_api)):
            page = AppTest.from_file(Path(__file__).resolve().parents[1] / "dashboard.py").run()
            overview = page.tabs[0]
            self.assertEqual(len(page.exception), 0, page.exception)
            self.assertEqual(overview.selectbox(key="overview_market").value, "BTC-USD")
            self.assertEqual(page.tabs[2].selectbox(key="chart_coin").value, "BTC-USD")
            self.assertEqual(self._metric_value(overview, "Markets with quotes"), "4 of 5")
            self.assertEqual(self._metric_value(overview, "Scanner status"), "degraded")
            self.assertEqual(len(overview.get("vega_lite_chart")), 1)
            self.assertEqual(overview.dataframe[0].value.iloc[0]["Market"], "BTC-USD")
            first_hero = next(m.value for m in page.markdown if '<section class="zoro-header"' in m.value)
            self.assertIn('class="hero-reveal"', first_hero)
            overview.selectbox(key="overview_market").set_value("ETH-USD").run()
            rerun_hero = next(m.value for m in page.markdown if '<section class="zoro-header"' in m.value)
            self.assertNotIn('class="hero-reveal"', rerun_hero)
            self.assertIn("Paper trading only", rerun_hero)
            self.assertIn("ETH candles are currently unavailable", page.tabs[0].info[0].value)
            self.assertEqual(len(page.tabs[0].get("vega_lite_chart")), 0)

    @staticmethod
    def _metric_value(tab, label):
        return next(metric.value for metric in tab.metric if metric.label == label)
