"""Exercise resource controls without doing network requests."""

from unittest import TestCase
from unittest.mock import Mock, patch


from zoro.public_work import MarketWork, WorkBusy
from zoro.backtest import run_backtests
from test_market_pipeline import candles


class PublicWorkTests(TestCase):
    def setUp(self):
        self.now = 100
        self.gate = MarketWork(("BTC-USD", "ETH-USD"), ttl=60,
                               failure_ttl=30, cooldown=5, clock=lambda: self.now)

    def test_shared_cache_and_bounded_markets(self):
        compute = Mock(return_value={"result": 1})
        self.assertEqual(self.gate.get("BTC-USD", compute), {"result": 1})
        self.now += 1
        self.assertEqual(self.gate.get("BTC-USD", compute), {"result": 1})
        with self.assertRaises(WorkBusy) as error:
            self.gate.get("ETH-USD", compute)
        self.assertEqual(error.exception.retry_after, 4)
        with self.assertRaises(ValueError):
            self.gate.get("unbounded-cache-key", compute)
        compute.assert_called_once()
        self.now += 60
        self.gate.get("BTC-USD", compute)
        self.assertEqual(compute.call_count, 2)

    def test_unavailable_results_are_cached_for_shorter_interval(self):
        compute = Mock(return_value=None)
        self.assertIsNone(self.gate.get("BTC-USD", compute))
        self.now += 10
        self.assertIsNone(self.gate.get("BTC-USD", compute))
        compute.assert_called_once()
        self.now += 20
        self.gate.get("BTC-USD", compute)
        self.assertEqual(compute.call_count, 2)

    def test_failure_releases_lock_but_cannot_bypass_cooldown(self):
        compute = Mock(side_effect=RuntimeError("test failure"))
        with self.assertRaises(RuntimeError):
            self.gate.get("BTC-USD", compute)
        with self.assertRaises(WorkBusy):
            self.gate.get("ETH-USD", compute)
        self.now += 5
        self.assertEqual(self.gate.get("ETH-USD", lambda: "ok"), "ok")

    def test_concurrent_work_rejected_without_running_callback(self):
        compute = Mock()
        with self.gate._lock:
            with self.assertRaises(WorkBusy):
                self.gate.get("BTC-USD", compute)
        compute.assert_not_called()

    def test_both_backtest_strategies_share_one_download(self):
        with patch("zoro.backtest.download_hourly", return_value=candles()) as download:
            results = run_backtests("BTC-USD", ("rsi", "buy_hold"))
        self.assertEqual([row.strategy for row in results], ["rsi", "buy_hold"])
        download.assert_called_once()
