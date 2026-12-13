"""Presentation helpers; never generate or substitute market observations."""
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go

BG = "#0B0E14"
PANEL = "#151B26"
TEXT = "#E2E8F0"
MUTED = "#AAB8CC"
GREEN = "#5FD98F"
RED = "#F87171"
GRID = "#344155"


def scanner_check_label(status):
    """Report the latest persisted scanner heartbeat, not API response time."""
    checks = []
    for market in (status or {}).get("markets", []):
        try:
            raw = market.get("last_check_at")
            value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if value.tzinfo is not None and value <= datetime.now(timezone.utc):
                checks.append(value.astimezone(timezone.utc))
        except (AttributeError, ValueError, TypeError):
            continue
    if not checks:
        return "Last scanner check: unavailable"
    return f"Last scanner check: {max(checks):%d %b %Y, %H:%M UTC}"


def candle_table(frame, count=24):
    """Actual closed hourly OHLC data; index is the end of each candle."""
    rows = frame.loc[:, ["Open", "High", "Low", "Close"]].tail(count).copy()
    rows.index = rows.index + pd.Timedelta(hours=1)
    rows.index.name = "Candle close (UTC)"
    return rows


def candle_range(rows):
    low, high = float(rows.Low.min()), float(rows.High.max())
    padding = max((high - low) * 0.08, high * 0.0005)
    return [max(0, low - padding), high + padding]


def candle_figure(rows, ticker):
    fig = go.Figure(go.Candlestick(
        x=rows.index, open=rows.Open, high=rows.High, low=rows.Low, close=rows.Close,
        increasing_line_color=GREEN, increasing_fillcolor=BG,
        decreasing_line_color=RED, decreasing_fillcolor=RED,
        name=ticker,
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL,
        font=dict(family="Arial, sans-serif", color=TEXT, size=13),
        height=330, margin=dict(l=12, r=16, t=12, b=12),
        showlegend=False, xaxis_rangeslider_visible=False,
        xaxis=dict(title="Candle close (UTC)", gridcolor=GRID, automargin=True),
        yaxis=dict(title="Price (USD)", range=candle_range(rows), gridcolor=GRID,
                   tickprefix="$", automargin=True, zeroline=False),
    )
    return fig


def candle_summary(rows, ticker):
    first, last = float(rows.Close.iloc[0]), float(rows.Close.iloc[-1])
    pct = (last / first - 1) * 100
    direction = "up" if pct > 0 else "down" if pct < 0 else "unchanged"
    return (f"{ticker} · {len(rows)} closed hourly candles. "
            f"Latest close ${last:,.4f}; range ${rows.Low.min():,.4f}–${rows.High.max():,.4f}. "
            f"Close-to-close change: {direction} ({pct:+.2f}%).")
