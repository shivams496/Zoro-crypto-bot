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
    for property_name, filename in (
        ("--hero-image", "terminal-hero.webp"),
        ("--stone-image", "terminal-obsidian.webp"),
    ):
        try:
            artwork = b64encode((ASSETS / filename).read_bytes()).decode("ascii")
        except OSError:
            continue
        style += f'\n.zoro-header {{ {property_name}: url("data:image/webp;base64,{artwork}"); }}'
    return f"<style>{style}</style>"


@lru_cache(maxsize=1)
def opening_script():
    """Read only the locally packaged animation source."""
    script = (ASSETS / "intro.js").read_text(encoding="utf-8")
    return script


@lru_cache(maxsize=1)
def opening_component():
    import streamlit as st
    return st.components.v2.component(
        "zoro_opening", js="export default function opening(){\n" + opening_script() + "\n}"
    )


# Decorative CSS geometry only. The text and dashboard remain available throughout.
REVEAL = """<div class="hero-reveal" aria-hidden="true">
<div class="reveal-plane">
<div class="stone-slab stone-upper"><span class="stone-face"></span><span class="stone-edge"></span></div>
<div class="stone-slab stone-lower"><span class="stone-face"></span><span class="stone-edge"></span></div>
<div class="energy-trace"><span class="energy-tip"></span></div>
<div class="energy-flash"></div>
</div>
</div>"""


def hero(scanner_status, now, *, animate=False):
    status, css = {
        "recent": ("Scanner recent", "good"),
        "degraded": ("Scanner degraded", "warn"),
        "awaiting_data": ("Awaiting scanner data", "warn"),
    }.get(scanner_status, ("Scanner unavailable", "warn"))
    reveal = REVEAL if animate else ""
    return f"""<section class="zoro-header" aria-label="ZORO paper trading terminal">
{reveal}<button type="button" class="zoro-replay"><svg aria-hidden="true" width="12" height="12" viewBox="0 0 16 16" fill="currentColor"><path d="M3 1L15 8L3 15Z"/></svg>Replay intro</button><div class="hero-copy">
<div class="wordmark"><svg width="56" height="56" viewBox="0 0 56 56" aria-hidden="true" fill="currentColor">
<path d="M9 6H55L44 16H3ZM43 18L16 44H4L31 18ZM13 47H50L45 55H3Z" transform="translate(0 -2)"/>
<path d="M0 33L50 23L4 37Z" opacity=".88"/></svg><h1 class="zoro-logo">ZORO</h1></div>
<div class="zoro-sub">Crypto market intelligence</div>
<div class="hero-kicker"><span class="paper-label"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M12 2 3 6v6c0 5 9 10 9 10s9-5 9-10V6zM8 12l3 3 5-6"/></svg>Paper trading only</span>
<span class="scanner-pill {css}"><span class="status-dot"></span>{status}</span></div>
</div>
<div class="hero-meta"><span>{escape(now)}</span></div>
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
