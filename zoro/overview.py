"""Presentation-only adapter for the interactive market overview."""
from functools import lru_cache
from math import isfinite
from .ui import ASSETS, MARKETS
from .data import HOUR


def number(value):
    try:
        n = float(value)
        return n if isfinite(n) else None
    except (ValueError, TypeError, OverflowError):
        return None


def market_rows(coins, available):
    rows = []
    for symbol, ticker in coins.items():
        frame = available.get(symbol)
        bars = []
        if frame is not None:
            for time, record in frame.tail(337).iterrows():
                values = [number(record.get(key)) for key in ("Open", "High", "Low", "Close", "RSI")]
                if not values[3] or values[3] <= 0:
                    bars.clear()
                    continue
                bars.append([int((time + HOUR).timestamp()), *values])
        rows.append({"ticker": ticker, "name": MARKETS.get(ticker, (ticker,))[0],
                     "bars": bars if len(bars) >= 2 else []})
    return sorted(rows, key=lambda row: row["ticker"] != "BTC")


@lru_cache(maxsize=1)
def market_component():
    import streamlit as st
    return st.components.v2.component(
        "zoro_market",
        html='<div id="zoro-mount"></div>',
        css=(ASSETS / "market.css").read_text(encoding="utf-8"),
        js=(ASSETS / "market.js").read_text(encoding="utf-8"),
    )


def overview(coins, available, trades, live, status):
    fills = [{"time": str(t.get("timestamp") or ""), "market": str(t.get("symbol") or "—"),
              "action": str(t.get("action") or "—"), "price": number(t.get("price")),
              "pnl": number(t.get("pnl"))} for t in trades[:20]]
    market_component()(key="zoro_market_view", data={
        "markets": market_rows(coins, available), "trades": fills, "live": live,
        "positions": number((status or {}).get("open_positions")),
    })
