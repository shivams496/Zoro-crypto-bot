"""
dashboard.py — ZORO KATANA Terminal Dashboard v2
Streamlit interface for signals, historical evaluation and paper-trade logs.
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import json
import os
from html import escape
from pathlib import Path
from dataclasses import asdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from zoro.backtest import run_backtest
from zoro.config import config
from zoro.data import HOUR, PPO_FEATURES, fetch_crypto_data
from zoro.signals import run_signal_engine
from zoro.dashboard_view import candle_table, candle_figure, candle_summary, scanner_check_label

# NOTE: the live trading scanner runs as its own separate process (trader.py,
# launched by start.sh) — NOT from here. Do not re-add a live_runner boot call
# in this file; running the scanner both here AND as trader.py causes a
# duplicate scanner: double DB writes and duplicate Telegram/email alerts for
# the same signal.

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ZORO — KATANA Terminal",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── KATANA Theme ──────────────────────────────────────────────────────────────
st.markdown("""
<style>

:root {
    --red:    #F87171;
    --red2:   #633338;
    --green:  #5FD98F;
    --brand:  #8FDCB0;
    --brand2: #385D4B;
    --gold:   #F0B90B;
    --bg:     #0B0E14;
    --bg2:    #101620;
    --bg3:    #151B26;
    --border: #344155;
    --muted:  #AAB8CC;
    --dim:    #AAB8CC;
}
html, body {
    background-color: var(--bg) !important;
    color: #ccc !important;
    font-family: system-ui, sans-serif !important;
}
/* Native Streamlit theme also covers controls, tables and menus. */
.stApp, [data-testid="stHeader"] { background: var(--bg); color: #E2E8F0; }
[data-testid="stSidebar"] { background: var(--bg2); }
[data-testid="stMetric"] { background: var(--bg3); border: 1px solid var(--border);
    border-radius: 12px; padding: 1rem; }
.stButton button { border-radius: 8px; min-height: 44px; }
.stButton button:hover, .stButton button:focus-visible { border-color: var(--gold); }
:focus-visible { outline: 2px solid var(--gold); outline-offset: 3px; }
@media (max-width: 640px) {
    .zoro-header { flex-wrap: wrap; padding: 1rem; margin: 0; }
    .header-right { margin-left: 0; text-align: left; }
}
/* ── HEADER ── */
.zoro-header {
    background: linear-gradient(90deg, #151B26 0%, #101620 40%, #0B0E14 100%);
    border-bottom: 1px solid var(--brand2);
    padding: 0.9rem 2rem;
    margin: -1rem -1rem 0 -1rem;
    display: flex; align-items: center; gap: 1.5rem;
    position: relative; overflow: hidden;
}
.zoro-header::after {
    content: '';
    position: absolute; left: 0; bottom: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, var(--brand) 0%, transparent 60%);
}
.zoro-logo {
    font-family: system-ui, sans-serif;
    font-size: 2.2rem; font-weight: 900;
    color: var(--brand);
    letter-spacing: -1px;
    text-shadow: 0 0 30px rgba(76,138,99,0.6), 0 0 60px rgba(76,138,99,0.2);

}
@keyframes flicker {
    0%,95%,100%{opacity:1} 96%{opacity:0.8} 97%{opacity:1} 98%{opacity:0.9}
}
.zoro-sub {
    font-family: system-ui, sans-serif;
    font-size: 0.88rem; color: var(--muted); letter-spacing: 0.5px;
}
.live-dot {
    width: 7px; height: 7px; background: var(--green);
    border-radius: 50%;
    box-shadow: 0 0 6px var(--green);
}
@keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.4;transform:scale(0.8)} }
.header-right { margin-left: auto; text-align: right; }
.source-tag {
    font-family: system-ui, sans-serif;
    font-size: 0.85rem; color: var(--gold);
    letter-spacing: 0.5px; display: block;
}
.time-tag {
    font-family: system-ui, sans-serif;
    font-size: 0.8rem; color: var(--muted);
    letter-spacing: 1px;
}
/* ── METRIC CARDS ── */
.mc {
    background: var(--bg3); border: 1px solid var(--border);
    border-top: 2px solid var(--brand2); border-radius: 10px;
    padding: 0.9rem 1.1rem; margin: 0.3rem 0;
    position: relative; overflow: hidden;
}
.mc::after {
    content: ''; position: absolute; top: 0; right: 0;
    width: 30%; height: 2px;
    background: linear-gradient(90deg, transparent, var(--brand2));
}
.mc-label {
    font-family: system-ui, sans-serif;
    font-size: 0.8rem; color: var(--muted);
    letter-spacing: 0.5px; text-transform: uppercase; margin-bottom: 0.4rem;
}
.mc-value {
    font-family: system-ui, sans-serif;
    font-size: 1.5rem; font-weight: 700; color: #eee;
}
.mc-value.g { color: var(--green); text-shadow: 0 0 12px rgba(95,217,143,0.3); }
.mc-value.r { color: var(--red);   text-shadow: 0 0 12px rgba(193,85,74,0.3); }
.mc-value.y { color: var(--gold);  text-shadow: 0 0 12px rgba(255,215,0,0.2); }
.mc-sub {
    font-family: system-ui, sans-serif;
    font-size: 0.85rem; color: var(--muted); margin-top: 0.2rem;
}
/* ── COIN CARD ── */
.coin-card {
    background: var(--bg3); border: 1px solid var(--border);
    border-radius: 10px; padding: 0.8rem;
    transition: border-color 0.2s;
}
.coin-card:hover { border-color: var(--gold); }
.coin-card.selected { border: 2px solid var(--gold); }
.coin-name { font-family: system-ui, sans-serif; font-size: 0.8rem; color: var(--muted); letter-spacing: 0.5px; }
.coin-price { font-family: system-ui, sans-serif; font-size: 1.3rem; color: #fff; margin: 0.3rem 0 0.1rem; }
.coin-pct.g { color: var(--green); font-family: system-ui, sans-serif; font-size: 0.8rem; }
.coin-pct.r { color: var(--red);   font-family: system-ui, sans-serif; font-size: 0.8rem; }
.coin-rsi { font-family: system-ui, sans-serif; font-size: 0.85rem; color: var(--dim); margin-top: 4px; }
/* ── SIGNAL BADGES ── */
.sig-long  { background:#001a0d; color:var(--green); border:1px solid #5FD98F55;
             padding:2px 10px; border-radius:2px; font-family:system-ui,sans-serif; font-size:0.75rem; letter-spacing:2px; }
.sig-short { background:#1a0005; color:var(--red);   border:1px solid #F8717155;
             padding:2px 10px; border-radius:2px; font-family:system-ui,sans-serif; font-size:0.75rem; letter-spacing:2px; }
.sig-flat  { background:var(--bg3); color:var(--muted); border:1px solid var(--dim);
             padding:2px 10px; border-radius:2px; font-family:system-ui,sans-serif; font-size:0.75rem; letter-spacing:2px; }
/* ── SECTION TITLE ── */
.st2 {
    font-family: system-ui, sans-serif;
    font-size: 0.85rem; letter-spacing: 0.5px;
    color: var(--muted); text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.35rem; margin: 1.4rem 0 0.9rem 0;
    display: flex; align-items: center; gap: 8px;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg2) !important;
    border-bottom: 1px solid var(--border) !important;
    padding: 0 0.5rem;
}
.stTabs [data-baseweb="tab"] {
    font-family: system-ui, sans-serif !important;
    font-size: 0.72rem !important; letter-spacing: 2px !important;
    color: var(--muted) !important; background: transparent !important;
    border: none !important; padding: 0.7rem 1rem !important;
}
.stTabs [aria-selected="true"] {
    color: var(--brand) !important;
    border-bottom: 2px solid var(--brand) !important;
}
/* ── PROGRESS BAR (confidence) ── */
.conf-bar-wrap { background: var(--bg2); border-radius: 2px; height: 6px; margin-top: 4px; }
.conf-bar { height: 6px; border-radius: 2px; background: linear-gradient(90deg, var(--red2), var(--red)); }
.conf-bar.high { background: linear-gradient(90deg, #385D4B, var(--green)); }
/* ── SHAP BAR ── */
.shap-row { display:flex; align-items:center; gap:8px; margin:6px 0; }
.shap-label { font-family:system-ui,sans-serif; font-size:0.85rem; color:#AAB8CC; width:130px; flex-shrink:0; }
.shap-bar-pos { height:16px; background:linear-gradient(90deg,var(--red2),var(--red)); border-radius:2px; }
.shap-bar-neg { height:16px; background:linear-gradient(90deg,#385D4B,var(--green)); border-radius:2px; }
.shap-pct { font-family:system-ui,sans-serif; font-size:0.85rem; color:var(--muted); width:40px; text-align:right; }
/* ── TABLE ── */
.stDataFrame { background: var(--bg3) !important; }
thead tr th { background: #151B26 !important; color: var(--brand) !important; font-family:system-ui,sans-serif !important; font-size:0.85rem !important; }
tbody tr td { font-family:system-ui,sans-serif !important; font-size:0.75rem !important; }
tbody tr:nth-child(even) td { background: var(--bg2) !important; }
/* ── INFO BOX ── */
.info-box {
    background: #0a0f0a; border: 1px solid #1a2d1a;
    border-left: 3px solid var(--green);
    padding: 0.7rem 1rem; border-radius: 10px; margin: 0.5rem 0;
    font-family: system-ui, sans-serif; font-size: 0.88rem; color: #AAB8CC;
    line-height: 1.6;
}
.warn-box {
    background: #0f0a00; border: 1px solid #2d1a00;
    border-left: 3px solid var(--gold);
    padding: 0.7rem 1rem; border-radius: 10px; margin: 0.5rem 0;
    font-family: system-ui, sans-serif; font-size: 0.88rem; color: #AAB8CC;
    line-height: 1.6;
}
.stale-box {
    background: #150a00; border: 1px solid #3d2200;
    border-left: 3px solid #ff9500;
    padding: 0.6rem 1rem; border-radius: 10px; margin: 0.5rem 0;
    font-family: system-ui, sans-serif; font-size: 0.7rem; color: #ff9500;
    line-height: 1.5;
}
.live-pill {
    display:inline-flex; align-items:center; gap:6px;
    background:#0a1a0d; border:1px solid #1a3d1a; color:var(--green);
    padding:3px 10px; border-radius:2px; font-family:system-ui,sans-serif;
    font-size:0.82rem; letter-spacing:2px;
}
.stale-pill {
    display:inline-flex; align-items:center; gap:6px;
    background:#1a1000; border:1px solid #3d2200; color:#ff9500;
    padding:3px 10px; border-radius:2px; font-family:system-ui,sans-serif;
    font-size:0.82rem; letter-spacing:2px;
}
/* ── TRADE ROW ── */
.trade-row {
    background: var(--bg3); border: 1px solid var(--border);
    border-left: 3px solid var(--brand2);
    padding: 0.6rem 1rem; margin: 0.3rem 0; border-radius: 2px;
    font-family: system-ui, sans-serif;
}
/* ── MISC ── */
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 3rem !important; max-width: 100% !important; }
::-webkit-scrollbar { width: 3px; }
::-webkit-scrollbar-thumb { background: var(--brand2); }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=60)
def fetch_data(symbol: str):
    return fetch_crypto_data(symbol)


def historical_backtests(symbol):
    return [run_backtest(symbol, strategy) for strategy in ("rsi", "buy_hold")]


def read_report(name):
    try:
        return json.loads((Path(__file__).resolve().parent / "models" / name).read_text())
    except (OSError, ValueError):
        return None


LSTM_RESULTS = read_report("lstm-report.json")
RL_RESULTS = read_report("ppo-report.json")
COINS = {symbol: symbol.removesuffix("-USD") for symbol in config.COINS}
API_BASE = os.getenv("ZORO_API_BASE", "http://localhost:8000")
PLOT_BG  = "#0B0E14"
PLOT_BG2 = "#101620"
PLOT_FONT = dict(family="Arial, sans-serif", color="#E2E8F0", size=13)

# ── API helpers (live data from trader.py via FastAPI) ────────────────────
import requests as _req

@st.cache_data(ttl=30)
def api_trades(limit=50):
    """Returns (trades, is_live). is_live=False means we fell back to the
    local JSON snapshot instead of the running trader.py API."""
    try:
        r = _req.get(f"{API_BASE}/trades", params={"limit": limit}, timeout=3)
        if r.ok:
            trades = r.json()
            if isinstance(trades, list) and all(isinstance(row, dict) for row in trades):
                return trades, True
    except Exception:
        pass
    # fallback: read local JSON snapshot (STALE — not live)
    try:
        with open(os.getenv("ZORO_TRADE_LOG", "zoro_trade_log.json")) as f:
            trades = json.load(f)
            if isinstance(trades, list):
                return [row for row in reversed(trades) if isinstance(row, dict)][:limit], False
    except Exception:
        pass
    return [], False

def api_explain(symbol="BNB-USD"):
    """Request a fresh signal when the user asks to see an explanation."""
    try:
        r = _req.get(f"{API_BASE}/explain", params={"symbol": symbol}, timeout=45)
        if r.ok: return r.json()
    except Exception: pass
    return None

@st.cache_data(ttl=30)
def api_status():
    try:
        r = _req.get(f"{API_BASE}/status", timeout=3)
        if r.ok: return r.json()
    except Exception: pass
    return None

@st.cache_data(ttl=30)
def api_backtest():
    """Fetch realized paper P&L from the database API."""
    try:
        r = _req.get(f"{API_BASE}/backtest", timeout=5)
        if r.ok: return r.json()
    except Exception: pass
    return None

def plotly_base(h=380):
    return dict(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG2,
                font=PLOT_FONT, height=h, showlegend=False,
                margin=dict(l=0,r=0,t=10,b=0),
                xaxis=dict(gridcolor="#344155",showgrid=True,zeroline=False),
                yaxis=dict(gridcolor="#344155",showgrid=True,zeroline=False))

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="zoro-header">
    <div>
        <div class="zoro-logo">⚔ ZORO</div>
        <div class="zoro-sub">Crypto research &amp; simulated trading</div>
    </div>
    <div class="header-right">
        <span class="source-tag">YAHOO FINANCE · HOURLY CANDLES</span>
        <span class="time-tag">Paper trading only · No real orders</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Auto-refresh sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="font-family:system-ui,sans-serif;font-size:0.75rem;
                color:#8FDCB0;letter-spacing:2px;margin-bottom:0.5rem">
    ⚔ ZORO CONTROLS
    </div>""", unsafe_allow_html=True)
    auto_refresh = st.toggle("Auto-refresh (60s)", value=True)
    if auto_refresh:
        st.markdown("""<div style="font-family:system-ui,sans-serif;
                    font-size:0.82rem;color:#AAB8CC">
                    <span style="color:#5FD98F">●</span> Refreshing every 60s
                    </div>""", unsafe_allow_html=True)

# ── RSI Alert banner — shows whichever coin is in signal zone ─────────────────
all_data = {symbol: fetch_data(symbol) for symbol in COINS}
available_data = {symbol: frame for symbol, frame in all_data.items() if frame is not None and len(frame) >= 2}
default_market = config.PRIMARY_COIN if config.PRIMARY_COIN in available_data else next(iter(available_data), next(iter(COINS)))
bot_status = api_status()
recent_trades, trades_live = api_trades(limit=20)


_alert_coins = []
for _sym, _ticker in COINS.items():
    _df = all_data.get(_sym)
    if _sym in available_data:
        _rsi = float(_df["RSI"].iloc[-1])
        if _rsi > config.RSI_OVERBOUGHT:
            _alert_coins.append((_ticker, _rsi, "SHORT", "#F87171", "🔴"))
        elif _rsi < config.RSI_OVERSOLD:
            _alert_coins.append((_ticker, _rsi, "LONG", "#5FD98F", "🟢"))

if _alert_coins:
    _parts = " &nbsp;·&nbsp; ".join(
        f'<span style="color:{c}">{flag} <strong>{t}</strong> RSI {r:.1f} → {d} ZONE</span>'
        for t, r, d, c, flag in _alert_coins
    )
    st.markdown(f"""
    <div style="background:#151B26;border:1px solid #633338;border-left:4px solid #F87171;
                padding:0.6rem 1rem;margin:0.5rem 0;border-radius:3px;
                font-family:system-ui,sans-serif;font-size:0.78rem;
                ">
        ⚡ SIGNAL ZONE ALERT &nbsp;·&nbsp; {_parts}
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
t1,t2,t3,t4,t5,t6 = st.tabs([
    "Overview", "Signals", "Price chart", "Backtest", "RL agent", "Explanations & log"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with t1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Tracked pairs", f"{len(available_data)} of {len(COINS)}")
    status_names = {"recent": "Healthy", "degraded": "Degraded", "awaiting_data": "Awaiting data"}
    raw_status = (bot_status or {}).get("scanner_status")
    c2.metric("Scanner status", status_names.get(raw_status, "Unavailable"))
    c2.caption(scanner_check_label(bot_status))
    c3.metric("Open paper positions", bot_status.get("open_positions", "—") if bot_status else "—")
    # Live coin prices
    st.subheader("Tracked markets")
    st.caption("Select a market to view its latest closed hourly candles.")
    if "overview_market" not in st.session_state:
        st.session_state["overview_market"] = default_market
    coin_cols = st.columns(5)
    for i,(sym,ticker) in enumerate(COINS.items()):
        df = available_data.get(sym)
        with coin_cols[i]:
            if df is not None:
                price = df["Close"].iloc[-1]
                prev  = df["Close"].iloc[-2]
                pct   = (price-prev)/prev*100
                rsi   = df["RSI"].iloc[-1]
                cls   = "g" if pct>=0 else "r"
                trend = "▲ Up" if pct > 0 else "▼ Down" if pct < 0 else "Unchanged"
                rsi_color = "#F87171" if rsi>70 else "#5FD98F" if rsi<30 else "#AAB8CC"
                bt = "#5FD98F" if pct>=0 else "#F87171"
                closed_at = (df.index[-1] + HOUR).strftime("%d %b, %H:%M UTC")
                price_text = f"${price:,.4f}" if price < 1 else f"${price:,.2f}"
                st.markdown(f"""
                <div class="coin-card {"selected" if st.session_state["overview_market"] == sym else ""}" style="border-top: 2px solid {bt}">
                    <div class="coin-name">{ticker}</div>
                    <div class="coin-price">{price_text}</div>
                    <div class="coin-pct {cls}">{trend} {pct:+.2f}% in 1h</div>
                    <div class="coin-rsi" style="color:{rsi_color}">RSI {rsi:.1f} &nbsp;·&nbsp; Closed {closed_at}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="coin-card">
                    <div class="coin-name">{ticker}</div>
                    <div style="font-family:system-ui,sans-serif;color:#aaa;font-size:0.8rem;padding:0.5rem 0">CANDLES UNAVAILABLE</div>
                </div>""", unsafe_allow_html=True)
            active = st.session_state["overview_market"] == sym
            st.button(f"{ticker} · {'Selected' if active else 'View chart'}",
                      key=f"overview_card_{sym}", type="primary" if active else "secondary",
                      width="stretch", on_click=lambda market=sym: st.session_state.update(overview_market=market))

    st.subheader("Recent prices")
    if available_data:
        overview_market = st.selectbox(
            "Market", list(COINS), format_func=COINS.get, key="overview_market",
        )
        overview_frame = available_data.get(overview_market)
        if overview_frame is not None:
            rows = candle_table(overview_frame)
            st.caption("Yahoo Finance · closed hourly USD candles · outlined = up, filled = down")
            st.plotly_chart(candle_figure(rows, COINS[overview_market]), width="stretch", theme=None)
            st.write(candle_summary(rows, COINS[overview_market]))
            with st.expander("Accessible candle data (USD)"):
                st.table(rows.reset_index())
        else:
            st.info(f"{COINS[overview_market]} candles are currently unavailable. Choose another market above.")
    else:
        st.info("Hourly price data is currently unavailable for all tracked markets.")

    st.subheader("Recent paper trades")
    if recent_trades:
        rows = [{"Time (UTC)": trade.get("timestamp"), "Market": trade.get("symbol"),
                 "Action": trade.get("action"), "Fill price (USD)": trade.get("price"),
                 "Realized P&L (USD)": trade.get("pnl")} for trade in recent_trades[:5]]
        if not trades_live:
            st.caption("Showing the local snapshot while the trade API is unavailable.")
        st.dataframe(rows, hide_index=True)
    elif trades_live:
        st.info("No simulated trades yet. The scanner records fills when its strategy triggers. Use Backtest to explore historical simulations separately.")
    else:
        st.info("The trade log is currently unavailable.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SIGNALS
# ══════════════════════════════════════════════════════════════════════════════
with t2:
    # ── Section A: cheap local pre-screen (indicators only, no models) ────────
    st.markdown('<div class="st2">QUICK SCAN — LOCAL INDICATORS ONLY (RSI / MACD / BB)</div>', unsafe_allow_html=True)
    st.caption("Uses the same technical gates as the full scanner with model and sentiment contributions disabled.")
    for sym, ticker in COINS.items():
        sig = run_signal_engine(sym, available_data.get(sym), use_models=False)
        if sig is None:
            st.caption(f"{ticker}: no usable market data for a signal.")
            continue

        direction = sig.direction
        conf = sig.confidence
        price = sig.price
        gates = sig.gates
        actionable = sig.actionable

        badge = f'<span class="sig-{"long" if direction=="LONG" else "short" if direction=="SHORT" else "flat"}">{direction}</span>'
        conf_class = "high" if actionable else ""
        fire = " 🔥" if actionable else ""
        conf_color = "#5FD98F" if actionable else "#F0B90B" if conf>=50 else "#AAB8CC"

        with st.container():
            col_t, col_p, col_d, col_c, col_g = st.columns([0.8, 1.2, 1, 1.5, 5])
            with col_t:
                st.markdown(f"<div style='font-family:system-ui,sans-serif;font-size:0.9rem;color:#ccc;padding-top:10px'>{ticker}</div>", unsafe_allow_html=True)
            with col_p:
                st.markdown(f"<div style='font-family:system-ui,sans-serif;font-size:0.88rem;color:#AAB8CC;padding-top:10px'>${price:,.2f}</div>", unsafe_allow_html=True)
            with col_d:
                st.markdown(f"<div style='padding-top:8px'>{badge}</div>", unsafe_allow_html=True)
            with col_c:
                st.markdown(f"""
                <div style='padding-top:8px'>
                    <span style='font-family:system-ui,sans-serif;font-size:0.85rem;color:{conf_color}'>{conf}/100{fire}</span>
                    <div class="conf-bar-wrap"><div class="conf-bar {conf_class}" style="width:{conf}%"></div></div>
                </div>""", unsafe_allow_html=True)
            with col_g:
                g_str = " &nbsp;·&nbsp; ".join(f'<span style="color:#AAB8CC">{escape(str(g))}</span>' for g in gates) if gates else '<span style="color:#AAB8CC">no gates fired</span>'
                st.markdown(f"<div style='font-family:system-ui,sans-serif;font-size:0.82rem;padding-top:11px;line-height:1.5'>{g_str}</div>", unsafe_allow_html=True)
            st.markdown("<hr style='border:none;border-top:1px solid #344155;margin:0.4rem 0'>", unsafe_allow_html=True)

    # ── Section B: the REAL 7-gate engine, on demand per coin ──────────────────
    st.markdown('<div class="st2">FULL 7-GATE SIGNAL (LIVE — RSI · SMA · MACD · BB · LSTM · FINBERT · RL)</div>', unsafe_allow_html=True)
    st.caption("Request a fresh signal explanation from FastAPI. Enabled models contribute when data is available.")
    sig_col1, sig_col2 = st.columns([1, 3])
    with sig_col1:
        full_scan_coin = st.selectbox("Coin", list(COINS.keys()), format_func=lambda x: COINS[x], key="full_scan_coin")
        run_full = st.button("⚔ RUN FULL SIGNAL ENGINE")

    if run_full:
        with st.spinner(f"Computing signal for {COINS[full_scan_coin]}"):
            st.session_state["full_signal"] = (full_scan_coin, api_explain(full_scan_coin))
    full_result_coin, full_sig = st.session_state.get("full_signal", (None, None))
    if full_result_coin == full_scan_coin:
        if full_sig and "error" not in full_sig:
            direction_f = full_sig.get("direction", "FLAT")
            conf_f = full_sig.get("confidence", 0)
            price_f = float(full_sig.get("price", 0))
            gates_f = full_sig.get("gates", [])
            dir_color_f = "#5FD98F" if direction_f == "LONG" else "#F87171" if direction_f == "SHORT" else "#AAB8CC"
            st.markdown(f"""
            <div class="mc" style="border-top-color:{dir_color_f}">
                <div class="mc-label">{COINS[full_scan_coin]} — FULL ENGINE RESULT</div>
                <div class="mc-value" style="color:{dir_color_f};font-size:1.3rem">{escape(str(direction_f))} @ ${price_f:,.2f} &nbsp;·&nbsp; {int(conf_f)}/100</div>
                <div class="mc-sub">{" &nbsp;·&nbsp; ".join(escape(str(gate)) for gate in gates_f) if gates_f else "no gates fired"}</div>
            </div>""", unsafe_allow_html=True)
            explanation_f = full_sig.get("human_explanation", "")
            if explanation_f:
                st.markdown(f'<div class="info-box">{escape(str(explanation_f))}</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="warn-box">
            No signal is available. Check that the API is running and market data is available.
            </div>""", unsafe_allow_html=True)

    # Gate weight table
    st.markdown('<div class="st2">GATE WEIGHTS (from zoro/signals.py)</div>', unsafe_allow_html=True)
    gate_df = pd.DataFrame([
        ["1","RSI (25/75)","Oversold / Overbought","+20 pts"],
        ["2","SMA trend","Trend alignment","+10 / −5 pts"],
        ["3","MACD Histogram","Momentum direction","+10 pts"],
        ["4","Bollinger Bands","Volatility extremes","+10 pts"],
        ["5","LSTM Neural Net","Four-hour directional score","+20 pts"],
        ["6","FinBERT Sentiment","News NLP score","±10 pts (±10 max)"],
        ["7","RL PPO Agent","Policy action or technical fallback","+10 / −5 pts"],
    ], columns=["#","Gate","Signal","Weight"])
    st.dataframe(gate_df, width="stretch", hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PRICE CHART
# ══════════════════════════════════════════════════════════════════════════════
with t3:
    st.markdown('<div class="st2">PRICE + INDICATORS</div>', unsafe_allow_html=True)

    selected = st.selectbox("Coin", list(COINS), format_func=COINS.get,
                            index=list(COINS).index(default_market), key="chart_coin")
    df = available_data.get(selected)

    if df is not None and not df.empty:
        # Stat bar
        r = df.iloc[-1]
        price = r["Close"]; rsi = r["RSI"]; atr = r["ATR"]
        bb_pos = r["BB_Position"]; macd_h = r["MACD_Hist"]
        prev = df["Close"].iloc[-2]
        pct = (price-prev)/prev*100

        sc1,sc2,sc3,sc4,sc5,sc6 = st.columns(6)
        stat_items = [
            (sc1,"PRICE",f"${price:,.2f}",""),
            (sc2,"CHANGE",f"{'+' if pct>=0 else ''}{pct:.2f}%","g" if pct>=0 else "r"),
            (sc3,"RSI",f"{rsi:.1f}","r" if rsi>70 else "g" if rsi<30 else ""),
            (sc4,"ATR",f"${atr:.2f}",""),
            (sc5,"BB POS",f"{bb_pos:.2f}",""),
            (sc6,"MACD HIST",f"{macd_h:+.4f}","g" if macd_h>0 else "r"),
        ]
        for col,(label,val,cls) in zip([sc1,sc2,sc3,sc4,sc5,sc6], [(x[1],x[2],x[3]) for x in stat_items]):
            with col:
                st.markdown(f"""
                <div class="mc" style="padding:0.6rem 0.8rem">
                    <div class="mc-label">{escape(str(label))}</div>
                    <div class="mc-value {cls}" style="font-size:1.1rem">{val}</div>
                </div>""", unsafe_allow_html=True)

        # Main chart
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                            row_heights=[0.6,0.2,0.2], vertical_spacing=0.01)

        fig.add_trace(go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            increasing_line_color="#5FD98F", decreasing_line_color="#F87171",
            increasing_fillcolor=PLOT_BG2, decreasing_fillcolor="#F87171",
            name="Price"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], line=dict(color="#F0B90B",width=1), name="SMA20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], line=dict(color="#AAB8CC",width=1,dash="dot"), name="SMA50"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], line=dict(color="rgba(76,138,99,0.13)",width=1), name="BB Upper",
                                 fill=None), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], line=dict(color="rgba(76,138,99,0.13)",width=1), name="BB Lower",
                                 fill='tonexty', fillcolor='rgba(76,138,99,0.04)'), row=1, col=1)

        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], line=dict(color="#F87171",width=1.5), name="RSI"), row=2, col=1)
        fig.add_hline(y=75, line_color="#F87171", line_dash="dot", opacity=0.3, row=2, col=1)
        fig.add_hline(y=25, line_color="#5FD98F", line_dash="dot", opacity=0.3, row=2, col=1)
        fig.add_hline(y=50, line_color="#AAB8CC",    line_dash="dot", opacity=0.3, row=2, col=1)

        colors_m = ["#5FD98F" if v>=0 else "#F87171" for v in df["MACD_Hist"]]
        fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], marker_color=colors_m, name="MACD"), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], line=dict(color="#F0B90B",width=1), name="MACD"), row=3, col=1)

        layout = plotly_base(480)
        layout.update(xaxis_rangeslider_visible=False, template="plotly_dark", showlegend=True)
        fig.update_layout(**layout)
        fig.update_yaxes(gridcolor="#344155", showgrid=True, row=1, col=1)
        fig.update_yaxes(gridcolor="#344155", showgrid=True, range=[0,100], row=2, col=1)
        fig.update_yaxes(gridcolor="#344155", showgrid=True, row=3, col=1)
        for i in range(1,4):
            fig.update_xaxes(gridcolor="#344155", showgrid=True, row=i, col=1)

        st.plotly_chart(fig, width="stretch", theme=None)
        detail_rows = candle_table(df)
        st.write(candle_summary(detail_rows, COINS[selected]))
        with st.expander("Accessible recent candle and indicator data (USD)"):
            recent = df[["RSI", "SMA_20", "SMA_50", "MACD", "MACD_Hist"]].tail(24).copy()
            recent.index = detail_rows.index
            st.table(detail_rows.join(recent).reset_index())
            full_data = candle_table(df, count=len(df)).join(
                df[["RSI", "SMA_20", "SMA_50", "MACD", "MACD_Hist"]].set_axis(df.index + HOUR))
            st.download_button("Download all chart data (CSV)", full_data.to_csv(),
                               file_name=f"{selected}-hourly.csv", mime="text/csv")
    else:
        st.warning(f"{COINS[selected]} price history is currently unavailable. Choose another market above.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — BACKTEST
# ══════════════════════════════════════════════════════════════════════════════
with t4:
    st.markdown('<div class="st2">REALIZED PAPER-TRADING P&L</div>', unsafe_allow_html=True)
    live_bt = api_backtest()
    if live_bt and live_bt.get("coins"):
        st.markdown(f'<span class="live-pill"><span class="live-dot" style="width:6px;height:6px"></span>Paper P&amp;L report · {escape(str(live_bt.get("generated_at", "")))}</span>', unsafe_allow_html=True)
        live_bt_df = pd.DataFrame(live_bt["coins"])
        st.dataframe(live_bt_df, width='stretch', hide_index=True)
    else:
        st.markdown("""
        <div class="warn-box">
        No realized paper P&L is available. Run the scanner to record simulated fills.
        </div>""", unsafe_allow_html=True)

    st.subheader("Historical simulation")
    backtest_symbol = st.selectbox("Asset", COINS, format_func=COINS.get, key="historical_coin")
    st.caption("Hourly candles, next-open execution, 0.1% fee per side and liquidation at the final close.")
    if st.button("Run RSI and buy-and-hold"):
        with st.spinner("Downloading historical candles"):
            st.session_state["backtest_results"] = (backtest_symbol, historical_backtests(backtest_symbol))
    tested_symbol, results = st.session_state.get("backtest_results", (None, []))
    if tested_symbol == backtest_symbol:
        rows = [{key: value for key, value in asdict(result).items() if key != "trade_log"}
                for result in results if result is not None]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info("Historical market data is unavailable for this asset.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — RL AGENT
# ══════════════════════════════════════════════════════════════════════════════
with t5:
    st.subheader("PPO holdout evaluation")
    st.caption("The long-only agent uses next-open fills and an hourly log-equity reward.")
    st.write("Observation order", ", ".join(PPO_FEATURES))
    st.caption("Sentiment and LSTM slots stay neutral in training and inference.")
    if RL_RESULTS:
        test = RL_RESULTS["test"]
        st.caption(f"{RL_RESULTS['steps']:,} training steps. Holdout {test['start'][:10]} through {test['end'][:10]} UTC.")
        rows = []
        for symbol, strategies in RL_RESULTS["test_by_coin"].items():
            for strategy, metrics in strategies.items():
                rows.append({"Asset": symbol, "Strategy": strategy,
                             "Return": f"{metrics['total_return']:+.2%}",
                             "Max drawdown": f"{metrics['max_drawdown']:.2%}",
                             "Closed trades": metrics["closed_trades"]})
        st.dataframe(rows, hide_index=True)
    else:
        st.info("No PPO evaluation report is available.")

    if LSTM_RESULTS:
        st.subheader("LSTM holdout evaluation")
        test = LSTM_RESULTS["test"]
        first, second = st.columns(2)
        first.metric("Directional accuracy", f"{test['accuracy']:.1%}")
        second.metric("Training-majority baseline", f"{test['training_majority_accuracy']:.1%}")
        st.caption("Original offline evaluation. Current signals show which models are in use.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — SHAP + TRADE LOG (LIVE — pulls from FastAPI)
# ══════════════════════════════════════════════════════════════════════════════
with t6:
    # ── Bot status bar ────────────────────────────────────────────────────────
    if bot_status:
        st.caption(f"Scanner {status_names.get(bot_status.get('scanner_status'), 'Unavailable')} · {bot_status['open_positions']} open positions · {scanner_check_label(bot_status)}")
        if bot_status.get("markets"):
            st.dataframe(bot_status["markets"], hide_index=True, width="stretch")
    else:
        st.info("Scanner status is unavailable.")

    col_shap, col_log = st.columns([1,1])

    with col_shap:
        # ── Coin selector ─────────────────────────────────────────────────────
        st.markdown('<div class="st2">SIGNAL EXPLANATION</div>', unsafe_allow_html=True)
        shap_coin = st.selectbox(
            "Explain signal for:", list(COINS.keys()),
            format_func=lambda x: COINS[x],
            key="shap_coin_selector"
        )
        if st.button("Fetch explanation"):
            st.session_state["explanation"] = (shap_coin, api_explain(shap_coin))
        selected, cached = st.session_state.get("explanation", (None, None))
        shap_data = cached if selected == shap_coin else None

        if shap_data and "error" not in shap_data:
            direction_s  = shap_data.get("direction", shap_data.get("action", "FLAT"))
            price_s      = float(shap_data.get("price", 0))
            conf_s       = int(shap_data.get("confidence", 0))
            rsi_s        = float(shap_data.get("rsi", 0))
            sentiment_s  = float(shap_data.get("sentiment", 0))
            lstm_s       = float(shap_data.get("lstm_prob", 0.5))

            dir_color = "#5FD98F" if direction_s == "LONG" else "#F87171"
            st.markdown(f"""
            <div class="mc" style="border-top-color:{dir_color}">
                <div class="mc-label">{shap_coin} — LIVE SIGNAL</div>
                <div class="mc-value" style="color:{dir_color};font-size:1.3rem">{escape(str(direction_s))} @ ${price_s:,.2f}</div>
                <div class="mc-sub">CONF {conf_s}/100 &nbsp;·&nbsp; RSI {rsi_s:.1f} &nbsp;·&nbsp; LSTM {lstm_s:.1%} &nbsp;·&nbsp; SENT {sentiment_s:+.3f}</div>
            </div>""", unsafe_allow_html=True)

            if shap_data.get("candle_closed_at"):
                st.caption(f"Closed at {shap_data['candle_closed_at']} · {shap_data.get('market_source', 'unknown source')}")
            model_usage = shap_data.get("model_usage", {})
            if model_usage:
                st.caption(" · ".join(f"{name}: {state}" for name, state in model_usage.items()))
            # Human explanation
            explanation = shap_data.get("human_explanation","")
            if explanation:
                st.markdown(f"""
                <div class="warn-box" style="margin-top:0.8rem">
                    🤖 <strong style="color:#F0B90B">WHY THIS SIGNAL:</strong><br>
                    {escape(str(explanation))}
                </div>""", unsafe_allow_html=True)

            # Feature contributions
            features = shap_data.get("feature_contributions", [])
            if features:
                st.markdown('<div style="margin-top:1rem;font-family:system-ui,sans-serif;font-size:0.82rem;color:#AAB8CC;letter-spacing:2px">GATE CONTRIBUTIONS</div>', unsafe_allow_html=True)
                for fc in features:
                    pct   = fc.get("pct", 0)
                    label = fc.get("label", "")
                    desc  = fc.get("description", "")
                    color = "shap-bar-pos" if fc.get("bullish", False) else "shap-bar-neg"
                    st.markdown(f"""
                    <div class="shap-row">
                        <div class="shap-label">{escape(str(label))}</div>
                        <div class="{color}" style="width:{int(pct*2)}px"></div>
                        <div class="shap-pct">{pct:.1f}%</div>
                        <div style="font-family:system-ui,sans-serif;font-size:0.82rem;color:#AAB8CC;flex:1">{escape(str(desc))}</div>
                    </div>""", unsafe_allow_html=True)

            # Gates fired
            gates_list = shap_data.get("gates", [])
            if gates_list:
                st.markdown('<div style="margin-top:0.8rem;font-family:system-ui,sans-serif;font-size:0.82rem;color:#AAB8CC;letter-spacing:2px">GATES FIRED</div>', unsafe_allow_html=True)
                for g in gates_list:
                    st.markdown(f'<div style="font-family:system-ui,sans-serif;font-size:0.85rem;color:#AAB8CC;padding:2px 0">▸ {escape(str(g))}</div>', unsafe_allow_html=True)
            if shap_data.get("lstm_attributions"):
                st.subheader("LSTM score attribution")
                st.dataframe(shap_data["lstm_attributions"], hide_index=True)
        elif selected == shap_coin:
            st.info(f"No explanation is available for {shap_coin}.")


    with col_log:
        st.markdown('<div class="st2">TRADE LOG — ALL COINS</div>', unsafe_allow_html=True)

        trades = recent_trades

        # ── Live vs stale indicator ─────────────────────────────────────────
        if trades_live:
            st.markdown('<span class="live-pill"><span class="live-dot" style="width:6px;height:6px"></span>DATABASE TRADE LOG</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="stale-pill">⏸ API UNAVAILABLE · LOCAL SNAPSHOT IF PRESENT</span>', unsafe_allow_html=True)

        # ── PnL Summary Stats ─────────────────────────────────────────────────
        if trades:
            _closed = [t for t in trades if t.get("pnl") is not None]
            _total_trades = len(trades)
            _total_pnl = sum(float(t["pnl"]) for t in _closed) if _closed else 0.0
            _wins = sum(1 for t in _closed if float(t["pnl"]) > 0)
            _win_rate = (_wins / len(_closed) * 100) if _closed else 0.0
            _pnl_color = "g" if _total_pnl >= 0 else "r"
            _pnl_sign  = "+" if _total_pnl >= 0 else ""

            ps1, ps2, ps3 = st.columns(3)
            with ps1:
                st.markdown(f"""
                <div class="mc" style="padding:0.5rem 0.8rem">
                    <div class="mc-label">RECENT FILLS</div>
                    <div class="mc-value" style="font-size:1.1rem">{_total_trades}</div>
                </div>""", unsafe_allow_html=True)
            with ps2:
                st.markdown(f"""
                <div class="mc" style="padding:0.5rem 0.8rem">
                    <div class="mc-label">RECENT CLOSED P&L</div>
                    <div class="mc-value {_pnl_color}" style="font-size:1.1rem">{_pnl_sign}${_total_pnl:.2f}</div>
                </div>""", unsafe_allow_html=True)
            with ps3:
                st.markdown(f"""
                <div class="mc" style="padding:0.5rem 0.8rem">
                    <div class="mc-label">RECENT WIN RATE</div>
                    <div class="mc-value {'g' if _win_rate>=50 else 'r'}" style="font-size:1.1rem">{_win_rate:.1f}%</div>
                </div>""", unsafe_allow_html=True)
        if trades:
            for tr in trades[:10]:
                action = tr.get("action","?")
                coin   = tr.get("coin", tr.get("symbol","?"))
                price  = float(tr.get("price", 0))
                conf   = tr.get("confidence", 0)
                rsi    = f"{float(tr['rsi']):.1f}" if tr.get("rsi") is not None else "—"
                rl     = tr.get("rl_signal","?")
                ts     = str(tr.get("timestamp",""))[:19]
                sl     = float(tr.get("stop_loss") or 0)
                pnl    = tr.get("pnl")
                border = "#5FD98F" if action == "LONG" else "#F87171"
                pnl_str = f"PnL: {float(pnl):+.2f}" if pnl is not None else "Entry fill"
                st.markdown(f"""
                <div class="trade-row" style="border-left-color:{border}">
                    <div style="display:flex;justify-content:space-between;align-items:center">
                        <span style="color:{border};font-size:0.8rem;letter-spacing:2px">{escape(str(action))}</span>
                        <span style="color:#AAB8CC;font-size:0.82rem">{escape(str(ts))}</span>
                    </div>
                    <div style="font-size:0.85rem;color:#aaa;margin:2px 0">{escape(str(coin))} &nbsp;@&nbsp; ${price:,.2f}</div>
                    <div style="font-size:0.82rem;color:#AAB8CC">
                        CONF {escape(str(conf))}/100 &nbsp;·&nbsp; RSI {rsi} &nbsp;·&nbsp; RL {escape(str(rl))} &nbsp;·&nbsp; SL ${sl:,.2f} &nbsp;·&nbsp; {pnl_str}
                    </div>
                </div>""", unsafe_allow_html=True)
        elif trades_live:
            st.info("No simulated trades yet. The scanner records fills when its strategy triggers. Use Backtest to explore historical simulations separately.")
        else:
            st.info("The trade log is currently unavailable.")

        if trades:
            st.markdown('<div class="st2">LAST TRADE — RAW JSON</div>', unsafe_allow_html=True)
            st.json(trades[0])
# ── Auto-refresh trigger (non-blocking — doesn't freeze the UI/dropdowns) ─────
if auto_refresh:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=60_000, key="zoro_autorefresh")
