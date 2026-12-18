"""Regression tests for the terminal's pure presentation functions."""
from unittest import TestCase
import pandas as pd

from zoro.data import HOUR
from zoro.ui import ASSETS, hero, market_card, terminal_style


class TerminalPresentationTests(TestCase):
    def frame(self, closes, rsi=50):
        return pd.DataFrame({"Close": closes, "RSI": rsi}, index=pd.date_range(
            "2026-01-01", periods=len(closes), freq="h", tz="UTC"))

    def test_hero_uses_truthful_scanner_state_and_paper_label(self):
        for state, label in (("recent", "Scanner recent"), ("degraded", "Scanner degraded"),
                             ("awaiting_data", "Awaiting scanner data"), (None, "Scanner unavailable")):
            markup = hero(state, "18 Dec 2026, 07:00 UTC")
            self.assertIn(label, markup)
            self.assertIn("Paper trading only", markup)
            self.assertEqual('scanner-pill good' in markup, state == "recent")
        self.assertIn("&lt;script&gt;", hero(None, "<script>"))

    def test_energy_cut_is_optional_and_decorative(self):
        animated = hero("recent", "now", animate=True)
        static = hero("recent", "now", animate=False)
        self.assertIn('<h1 class="zoro-logo">ZORO</h1>', animated)
        self.assertIn("Crypto market intelligence", animated)
        self.assertNotIn("KATANA", animated)
        self.assertIn('class="hero-reveal" aria-hidden="true"', animated)
        for part in ("stone-upper", "stone-lower", "energy-trace"):
            self.assertIn(part, animated)
            self.assertNotIn(part, static)
        self.assertIn("Paper trading only", static)

    def test_market_cards_display_actual_candle_change(self):
        positive = market_card("BTC", self.frame([100, 102]), HOUR)
        self.assertIn("$102.00", positive)
        self.assertIn("+2.00% · 1h", positive)
        self.assertIn("02:00 UTC", positive)
        self.assertIn('class="microchart g"', positive)
        negative = market_card("ADA", self.frame([.5, .49]), HOUR)
        self.assertIn("$0.4900", negative)
        self.assertIn("-2.00% · 1h", negative)
        self.assertIn('class="microchart r"', negative)

    def test_no_missing_or_invalid_market_data_is_invented(self):
        for frame in (None, self.frame([5]), self.frame([2, float("nan")])):
            markup = market_card("ETH", frame, HOUR)
            self.assertIn("Candles unavailable", markup)
            self.assertNotIn("microchart", markup)
            self.assertNotIn('class="coin-price"', markup)

    def test_local_artwork_and_accessibility_styles_are_packaged(self):
        self.assertTrue((ASSETS / "terminal-hero.webp").is_file())
        css = terminal_style()
        self.assertTrue((ASSETS / "terminal-obsidian.webp").is_file())
        self.assertEqual(css.count("data:image/webp;base64,"), 2)
        self.assertIn("--stone-image", css)
        self.assertIn("perspective: 850px", css)
        self.assertIn(".hero-reveal, .hero-reveal *", css)
        self.assertIn("prefers-reduced-motion", css)
        self.assertIn("focus-visible", css)
        self.assertNotIn("fonts.googleapis.com", css)


class InteractiveMarketTests(TestCase):
    def test_time_range_and_missing_markets(self):
        from zoro.overview import market_rows
        frame = pd.DataFrame({"Close": range(1, 401)}, index=pd.date_range(
            "2026-01-01", periods=400, freq="h", tz="UTC"))
        btc, eth = market_rows({"ETH-USD": "ETH", "BTC-USD": "BTC"}, {"BTC-USD": frame})
        self.assertEqual(btc["ticker"], "BTC")
        self.assertEqual(len(btc["bars"]), 337)
        self.assertEqual(btc["bars"][-1], [int((frame.index[-1] + HOUR).timestamp()),
                                          None, None, None, 400, None])
        self.assertEqual(eth["bars"], [])

    def test_invalid_quotes_never_become_zero_or_bridge_a_gap(self):
        from zoro.overview import market_rows
        for value in (float('nan'), float('inf'), -1, 0):
            frame = pd.DataFrame({"Close": [90, 100, value, 120]}, index=pd.date_range(
                "2026-01-01", periods=4, freq="h", tz="UTC"))
            self.assertEqual(market_rows({"BTC-USD": "BTC"}, {"BTC-USD": frame})[0]["bars"], [])
