"""Pure presentation helpers for ZORO. No network, credentials, or trading state."""
from base64 import b64encode
from functools import lru_cache
from html import escape
from math import isfinite
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
MARKETS = {
    "BTC": ("Bitcoin", "₿", "btc"),
    "ETH": ("Ethereum", "Ξ", "eth"),
    "SOL": ("Solana", "SOL", "sol"),
    "BNB": ("BNB", "BNB", "bnb"),
    "ADA": ("Cardano", "ADA", "ada"),
}


@lru_cache(maxsize=1)
def terminal_style():
    style = (ASSETS / "terminal.css").read_text(encoding="utf-8")
    try:
        artwork = b64encode((ASSETS / "terminal-hero.webp").read_bytes()).decode("ascii")
    except OSError:
        artwork = ""
    if artwork:
        style += f'\n.zoro-header {{ --hero-image: url("data:image/webp;base64,{artwork}"); }}'
    return f"<style>{style}</style>"


def hero(scanner_status, now):
    status, css = {
        "recent": ("Scanner recent", "good"),
        "degraded": ("Scanner degraded", "warn"),
        "awaiting_data": ("Awaiting scanner data", "warn"),
    }.get(scanner_status, ("Scanner unavailable", "warn"))
    return f"""<section class="zoro-header" aria-label="ZORO paper trading terminal">
<div>
<div class="hero-kicker"><span class="paper-label">Paper trading only</span>
<span class="scanner-pill {css}"><span class="status-dot"></span>{status}</span></div>
<div class="zoro-logo">ZORO</div>
<div class="zoro-sub">KATANA · Crypto trading terminal</div>
</div>
<div class="hero-meta"><span>Yahoo Finance · Closed hourly candles</span><span>{escape(now)}</span></div>
</section>"""


def market_card(ticker, frame, hours):
    name, mark, icon_class = MARKETS.get(ticker, (ticker, ticker[:3], ""))
    ticker = escape(ticker)
    heading = f"""<div class="coin-heading"><span class="coin-icon {icon_class}" aria-hidden="true">{escape(mark)}</span>
<div><div class="coin-name">{ticker} / USD</div><div class="coin-pair">{escape(name)}</div></div></div>"""
    missing = f'<article class="coin-card unavailable">{heading}<div class="coin-missing">Candles unavailable</div></article>'
    if frame is None or len(frame) < 2:
        return missing
    closes = [float(x) for x in frame["Close"].tail(24)]
    if not all(isfinite(x) and x > 0 for x in closes):
        return missing
    price, prev = closes[-1], closes[-2]
    pct = (price - prev) / prev * 100
    rsi = float(frame["RSI"].iloc[-1])
    direction = "g" if pct >= 0 else "r"
    price_text = f"${price:,.4f}" if price < 1 else f"${price:,.2f}"
    closed = (frame.index[-1] + hours).strftime("%H:%M UTC")
    low, high = min(closes), max(closes)
    heights = [25 + 75 * (x - low) / (high - low) if high > low else 50 for x in closes]
    bars = "".join(f'<span style="height:{h:.1f}%"></span>' for h in heights)
    rsi_text = f"{rsi:.1f}" if isfinite(rsi) else "Unavailable"
    return f"""<article class="coin-card">{heading}
<div class="coin-price">{price_text}</div>
<div class="coin-pct {direction}">{pct:+.2f}% · 1h</div>
<div class="microchart {direction}" aria-hidden="true">{bars}</div>
<div class="coin-rsi">RSI {rsi_text} · {closed}</div></article>"""
