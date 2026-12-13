from datetime import datetime, timezone, timedelta
import unittest

import pandas as pd

from zoro.dashboard_view import (
    candle_table, candle_range, candle_figure, candle_summary, scanner_check_label,
    BG, PANEL, TEXT, MUTED, GREEN, RED,
)


class DashboardViewTests(unittest.TestCase):
    def setUp(self):
        self.bars = pd.DataFrame({
            "Open": [100, 102], "High": [104, 103], "Low": [99, 100],
            "Close": [102, 101],
        }, index=pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC"))

    def test_candles_are_unmodified_and_timestamp_is_close(self):
        rows = candle_table(self.bars)
        self.assertEqual(rows.index[0], self.bars.index[0] + pd.Timedelta(hours=1))
        fig = candle_figure(rows, "BTC")
        self.assertEqual(fig.data[0].type, "candlestick")
        for name in ("Open", "High", "Low", "Close"):
            self.assertEqual(list(getattr(fig.data[0], name.lower())), list(self.bars[name]))
        low, high = fig.layout.yaxis.range
        self.assertGreater(low, 90)
        self.assertLess(low, 99)
        self.assertGreater(high, 104)
        self.assertIn("down", candle_summary(rows, "BTC"))

    def test_flat_range_has_padding(self):
        flat = self.bars.assign(Open=100, High=100, Low=100, Close=100)
        low, high = candle_range(candle_table(flat))
        self.assertLess(low, 100)
        self.assertGreater(high, 100)

    def test_timestamp_only_comes_from_scanner(self):
        old = datetime.now(timezone.utc) - timedelta(hours=2)
        recent = old + timedelta(minutes=1)
        status = {"timestamp": datetime.now(timezone.utc).isoformat(),
                  "markets": [{"last_check_at": old.isoformat()}, {"last_check_at": recent.isoformat()},
                              {"last_check_at": "bad"}, {"last_check_at": None}]}
        self.assertEqual(scanner_check_label(status), f"Last scanner check: {recent:%d %b %Y, %H:%M UTC}")
        self.assertEqual(scanner_check_label({"timestamp": "now"}), "Last scanner check: unavailable")

    def test_palette_contrast(self):
        def luminance(color):
            values = [int(color[i:i+2], 16)/255 for i in (1, 3, 5)]
            rgb = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in values]
            return sum(v*w for v,w in zip(rgb, (.2126,.7152,.0722)))
        for foreground in (TEXT, MUTED, RED, GREEN, "#F0B90B"):
            for background in (BG, PANEL):
                self.assertGreaterEqual((luminance(foreground)+.05)/(luminance(background)+.05), 4.5)
