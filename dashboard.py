"""
dashboard.py: ZORO crypto market intelligence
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
from datetime import datetime, timezone
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from zoro.backtest import run_backtests
from zoro.config import config
from zoro.data import HOUR, PPO_FEATURES, fetch_crypto_data
from zoro.signals import run_signal_engine
from zoro.public_work import MarketWork, WorkBusy
from zoro.ui import hero, opening_component, terminal_style
from zoro.overview import overview

# NOTE: the live trading scanner runs as its own separate process (trader.py,
# launched by start.sh) — NOT from here. Do not re-add a live_runner boot call
# in this file; running the scanner both here AND as trader.py causes a
# duplicate scanner: double DB writes and duplicate Telegram/email alerts for
# the same signal.

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ZORO | Crypto Market Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Load local styles and artwork; native theme is defined in .streamlit/config.toml.
st.markdown(terminal_style(), unsafe_allow_html=True)
# Start while market data loads. Only execute the bundled asset, never API data.
opening_component()(key="zoro_intro")

@st.cache_data(ttl=60)
def fetch_data(symbol: str):
    return fetch_crypto_data(symbol)


@st.cache_resource
def historical_work():
    return MarketWork(config.COINS, ttl=300, failure_ttl=30, cooldown=5)


def historical_backtests(symbol):
    return historical_work().get(symbol, lambda: run_backtests(symbol, ("rsi", "buy_hold")))


def read_report(name):
    try:
        return json.loads((Path(__file__).resolve().parent / "models" / name).read_text())
    except (OSError, ValueError):
        return None


LSTM_RESULTS = read_report("lstm-report.json")
RL_RESULTS = read_report("ppo-report.json")
COINS = {symbol: symbol.removesuffix("-USD") for symbol in config.COINS}
API_BASE = os.getenv("ZORO_API_BASE", "http://localhost:8000")
PLOT_BG  = "#101617"
PLOT_BG2 = "#101617"
PLOT_FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", color="#C6D9CC", size=12)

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
        if r.status_code == 429:
            raise WorkBusy(5)
        if r.ok: return r.json()
    except WorkBusy:
        raise
    except Exception:
        pass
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
                font=PLOT_FONT, height=h, showlegend=True,
                legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
                hovermode="x unified",
                margin=dict(l=12,r=18,t=55,b=35),
                xaxis=dict(gridcolor="#242e2f",showgrid=True,zeroline=False),
                yaxis=dict(gridcolor="#242e2f",showgrid=True,zeroline=False))

# Auto-refresh controls remain native Streamlit widgets.
with st.sidebar:
    st.subheader("Dashboard settings")
    auto_refresh = st.toggle("Auto-refresh (60s)", value=True)
    st.caption("Market quotes and scanner status update every minute when enabled.")
    st.caption("Simulated fills only. No real exchange orders are submitted.")

# ── RSI Alert banner — shows whichever coin is in signal zone ─────────────────
all_data = {symbol: fetch_data(symbol) for symbol in COINS}
available_data = {symbol: frame for symbol, frame in all_data.items() if frame is not None and len(frame) >= 2}
default_market = config.PRIMARY_COIN if config.PRIMARY_COIN in available_data else next(iter(available_data), next(iter(COINS)))
bot_status = api_status()
recent_trades, trades_live = api_trades(limit=20)
now = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
scanner_status = bot_status.get("scanner_status") if bot_status else None
# The cinematic introduction runs once per session, not on every data refresh.
animate_intro = not st.session_state.get("zoro_intro_seen", False)
st.markdown(hero(scanner_status, now, animate=animate_intro), unsafe_allow_html=True)
st.session_state["zoro_intro_seen"] = True


_alert_coins = []
for _sym, _ticker in COINS.items():
    _df = all_data.get(_sym)
    if _sym in available_data:
        _rsi = float(_df["RSI"].iloc[-1])
        if _rsi > config.RSI_OVERBOUGHT:
            _alert_coins.append((_ticker, _rsi, "SHORT", "#FF9392"))
        elif _rsi < config.RSI_OVERSOLD:
            _alert_coins.append((_ticker, _rsi, "LONG", "#64E6A2"))

if _alert_coins:
    _parts = " &nbsp;·&nbsp; ".join(
        f'<span style="color:{c}"><strong>{escape(t)}</strong> RSI {r:.1f} · {d.title()} zone</span>'
        for t, r, d, c in _alert_coins
    )
    st.markdown(f"""
    <div class="rsi-alert" role="region" aria-label="RSI watch zones" tabindex="0">
        <strong>RSI watch zones</strong> &nbsp;·&nbsp; {_parts}
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
t1,t2,t3,t4,t5,t6 = st.tabs([
    ":material/grid_view: Overview", ":material/sensors: Signals", ":material/candlestick_chart: Price analysis",
    ":material/history: Backtesting", ":material/neurology: Model research", ":material/receipt_long: Trade log"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with t1:
    overview(COINS, available_data, recent_trades, trades_live, bot_status)
    with st.expander("Data details · scanner, hourly closes and trade table"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Markets with quotes", f"{len(available_data)} of {len(COINS)}")
        c2.metric("Scanner status", bot_status.get("scanner_status", "Unavailable") if bot_status else "Unavailable")
        c3.metric("Open paper positions", bot_status.get("open_positions", "—") if bot_status else "—")
        st.subheader("Price history")
        if available_data:
            overview_market = st.selectbox(
                "Market", list(COINS), format_func=COINS.get, index=list(COINS).index(default_market),
                key="overview_market",
            )
            overview_frame = available_data.get(overview_market)
            if overview_frame is not None:
                closes = overview_frame["Close"].tail(24).rename("Close (USD)")
                closes.index = closes.index + HOUR
                st.line_chart(closes, x_label="Candle close (UTC)", y_label="Price (USD)", height=290, color="#64E6A2")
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
            st.info("No paper trades have been recorded in the current database.")
        else:
            st.info("The trade log is currently unavailable.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SIGNALS
# ══════════════════════════════════════════════════════════════════════════════
with t2:
    # ── Section A: cheap local pre-screen (indicators only, no models) ────────
    st.markdown('<div class="st2">Quick scan · Technical indicators (RSI, MACD, BB)</div>', unsafe_allow_html=True)
    st.caption("Technical gates only; model and sentiment contributions are disabled. Confidence is a rule-based score, not a probability of profit.")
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
        conf_color = "#64E6A2" if actionable else "#F6D58B" if conf>=50 else "#A0B5A9"

        with st.container():
            col_t, col_p, col_d, col_c, col_g = st.columns([0.8, 1.2, 1, 1.5, 5])
            with col_t:
                st.markdown(f"<div style='font-family:var(--sans);font-size:0.9rem;font-weight:650;color:#d8e8dd;padding-top:10px'>{ticker}</div>", unsafe_allow_html=True)
            with col_p:
                st.markdown(f"<div style='font-family:ui-monospace,Consolas,monospace;font-size:0.88rem;color:#B5C9BC;padding-top:10px'>${price:,.2f}</div>", unsafe_allow_html=True)
            with col_d:
                st.markdown(f"<div style='padding-top:8px'>{badge}</div>", unsafe_allow_html=True)
            with col_c:
                st.markdown(f"""
                <div style='padding-top:8px'>
                    <span style='font-family:ui-monospace,Consolas,monospace;font-size:0.85rem;color:{conf_color}'>{conf}/100{fire}</span>
                    <div class="conf-bar-wrap"><div class="conf-bar {conf_class}" style="width:{conf}%"></div></div>
                </div>""", unsafe_allow_html=True)
            with col_g:
                g_str = " &nbsp;·&nbsp; ".join(f'<span style="color:#A0B5A9">{escape(str(g))}</span>' for g in gates) if gates else '<span style="color:#A0B5A9">no gates fired</span>'
                st.markdown(f"<div style='font-family:var(--sans);font-size:0.79rem;padding-top:11px;line-height:1.5'>{g_str}</div>", unsafe_allow_html=True)
            st.markdown("<hr style='border:none;border-top:1px solid #2B4035;margin:0.4rem 0'>", unsafe_allow_html=True)

    # ── Section B: the REAL 7-gate engine, on demand per coin ──────────────────
    st.markdown('<div class="st2">Decision engine · Seven signal gates</div>', unsafe_allow_html=True)
    st.caption("Request a signal explanation from FastAPI. Results are shared for up to one minute; enabled models contribute when available.")
    sig_col1, sig_col2 = st.columns([1, 3])
    with sig_col1:
        full_scan_coin = st.selectbox("Coin", list(COINS.keys()), format_func=lambda x: COINS[x], key="full_scan_coin")
        run_full = st.button("Run full signal engine")

    if run_full:
        with st.spinner(f"Computing signal for {COINS[full_scan_coin]}"):
            try:
                st.session_state["full_signal"] = (full_scan_coin, api_explain(full_scan_coin))
            except WorkBusy:
                st.info("Analysis is busy. Try again in a few seconds.")
    full_result_coin, full_sig = st.session_state.get("full_signal", (None, None))
    if full_result_coin == full_scan_coin:
        if full_sig and "error" not in full_sig:
            direction_f = full_sig.get("direction", "FLAT")
            conf_f = full_sig.get("confidence", 0)
            price_f = float(full_sig.get("price", 0))
            gates_f = full_sig.get("gates", [])
            dir_color_f = "#64E6A2" if direction_f == "LONG" else "#FF9392" if direction_f == "SHORT" else "#B5C9BC"
            st.markdown(f"""
            <div class="mc" style="border-top-color:{dir_color_f}">
                <div class="mc-label">{COINS[full_scan_coin]} · Signal result</div>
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
    st.markdown('<div class="st2">Decision gate weights</div>', unsafe_allow_html=True)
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
    st.markdown('<div class="st2">Price & indicators</div>', unsafe_allow_html=True)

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
            (sc1,"Price",f"${price:,.2f}",""),
            (sc2,"Change",f"{'+' if pct>=0 else ''}{pct:.2f}%","g" if pct>=0 else "r"),
            (sc3,"RSI",f"{rsi:.1f}","r" if rsi>70 else "g" if rsi<30 else ""),
            (sc4,"ATR",f"${atr:.2f}",""),
            (sc5,"BB position",f"{bb_pos:.2f}",""),
            (sc6,"MACD hist.",f"{macd_h:+.4f}","g" if macd_h>0 else "r"),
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
            increasing_line_color="#64E6A2", decreasing_line_color="#FF9392",
            increasing_fillcolor="#287550", decreasing_fillcolor="#87444B",
            name="Price"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], line=dict(color="#F6D58B",width=1), name="SMA20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], line=dict(color="#A0B5A9",width=1,dash="dot"), name="SMA50"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], line=dict(color="rgba(76,138,99,0.13)",width=1), name="BB Upper",
                                 fill=None), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], line=dict(color="rgba(76,138,99,0.13)",width=1), name="BB Lower",
                                 fill='tonexty', fillcolor='rgba(76,138,99,0.04)'), row=1, col=1)

        fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], line=dict(color="#FF9392",width=1.5), name="RSI"), row=2, col=1)
        fig.add_hline(y=75, line_color="#FF9392", line_dash="dot", opacity=0.3, row=2, col=1)
        fig.add_hline(y=25, line_color="#64E6A2", line_dash="dot", opacity=0.3, row=2, col=1)
        fig.add_hline(y=50, line_color="#A0B5A9",    line_dash="dot", opacity=0.3, row=2, col=1)

        colors_m = ["#64E6A2" if v>=0 else "#FF9392" for v in df["MACD_Hist"]]
        fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], marker_color=colors_m, name="MACD histogram"), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], line=dict(color="#F6D58B",width=1), name="MACD"), row=3, col=1)

        layout = plotly_base(520)
        layout.update(xaxis_rangeslider_visible=False, legend=dict(orientation="h", x=0, y=1.03, yanchor="bottom"))
        fig.update_layout(**layout)
        fig.update_yaxes(title_text="USD", gridcolor="#242e2f", showgrid=True, row=1, col=1)
        fig.update_yaxes(title_text="RSI", gridcolor="#242e2f", showgrid=True, range=[0,100], row=2, col=1)
        fig.update_yaxes(title_text="MACD", gridcolor="#242e2f", showgrid=True, row=3, col=1)
        fig.update_xaxes(title_text="Candle open (UTC)", row=3, col=1)
        for i in range(1,4):
            fig.update_xaxes(gridcolor="#242e2f", showgrid=True, row=i, col=1)

        st.plotly_chart(fig, width="stretch", theme=None)
    else:
        st.warning(f"{COINS[selected]} price history is currently unavailable. Choose another market above.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — BACKTEST
# ══════════════════════════════════════════════════════════════════════════════
with t4:
    st.markdown('<div class="st2">Realized paper-trading P&L</div>', unsafe_allow_html=True)
    live_bt = api_backtest()
    if live_bt and live_bt.get("coins"):
        st.markdown(f'<span class="live-pill">DATABASE · generated {escape(str(live_bt.get("generated_at", ""))[:19])} UTC</span>', unsafe_allow_html=True)
        live_bt_df = pd.DataFrame(live_bt["coins"])
        st.dataframe(live_bt_df, width='stretch', hide_index=True)
    else:
        st.markdown("""
        <div class="warn-box">
        No realized paper P&L is available. Run the scanner to record simulated fills.
        </div>""", unsafe_allow_html=True)

    st.subheader("Historical simulation")
    backtest_symbol = st.selectbox("Asset", COINS, format_func=COINS.get, key="historical_coin")
    st.caption("Hourly candles, next-open execution, 0.1% fee per side and liquidation at the final close. Results are shared for five minutes.")
    if st.button("Run RSI and buy-and-hold"):
        with st.spinner("Downloading historical candles"):
            try:
                st.session_state["backtest_results"] = (backtest_symbol, historical_backtests(backtest_symbol) or [])
            except WorkBusy:
                st.info("Historical simulation is busy. Try again in a few seconds.")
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
    st.caption("Experimental offline results. These models are disabled by default and do not establish live profitability.")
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
        st.caption(f"Scanner {bot_status['scanner_status']} · {bot_status['open_positions']} open positions")
        if bot_status.get("markets"):
            st.dataframe(bot_status["markets"], hide_index=True, width="stretch")
    else:
        st.info("Scanner status is unavailable.")

    col_shap, col_log = st.columns([1,1])

    with col_shap:
        # ── Coin selector ─────────────────────────────────────────────────────
        st.markdown('<div class="st2">Signal explanation</div>', unsafe_allow_html=True)
        shap_coin = st.selectbox(
            "Explain signal for:", list(COINS.keys()),
            format_func=lambda x: COINS[x],
            key="shap_coin_selector"
        )
        if st.button("Fetch explanation"):
            try:
                st.session_state["explanation"] = (shap_coin, api_explain(shap_coin))
            except WorkBusy:
                st.info("Analysis is busy. Try again in a few seconds.")
        selected, cached = st.session_state.get("explanation", (None, None))
        shap_data = cached if selected == shap_coin else None

        if shap_data and "error" not in shap_data:
            direction_s  = shap_data.get("direction", shap_data.get("action", "FLAT"))
            price_s      = float(shap_data.get("price", 0))
            conf_s       = int(shap_data.get("confidence", 0))
            rsi_s        = float(shap_data.get("rsi", 0))
            sentiment_s  = float(shap_data.get("sentiment", 0))
            lstm_s       = float(shap_data.get("lstm_prob", 0.5))

            dir_color = "#64E6A2" if direction_s == "LONG" else "#FF9392" if direction_s == "SHORT" else "#B5C9BC"
            st.markdown(f"""
            <div class="mc" style="border-top-color:{dir_color}">
                <div class="mc-label">{shap_coin} · Live signal</div>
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
                    🤖 <strong style="color:#F6D58B">WHY THIS SIGNAL:</strong><br>
                    {escape(str(explanation))}
                </div>""", unsafe_allow_html=True)

            # Feature contributions
            features = shap_data.get("feature_contributions", [])
            if features:
                st.markdown('<div style="margin-top:1rem;font-family:ui-monospace,Consolas,monospace;font-size:0.68rem;color:#A0B5A9;letter-spacing:2px">GATE CONTRIBUTIONS</div>', unsafe_allow_html=True)
                for fc in features:
                    pct   = max(0.0, min(100.0, float(fc.get("pct", 0))))
                    label = fc.get("label", "")
                    desc  = fc.get("description", "")
                    color = "shap-bar-pos" if fc.get("bullish", False) else "shap-bar-neg"
                    st.markdown(f"""
                    <div class="shap-row">
                        <div class="shap-label">{escape(str(label))}</div>
                        <div class="shap-track"><div class="{color}" style="width:{pct:.1f}%"></div></div>
                        <div class="shap-pct">{pct:.1f}%</div>
                        <div style="font-family:ui-monospace,Consolas,monospace;font-size:0.68rem;color:#A0B5A9;flex:1">{escape(str(desc))}</div>
                    </div>""", unsafe_allow_html=True)

            # Gates fired
            gates_list = shap_data.get("gates", [])
            if gates_list:
                st.markdown('<div style="margin-top:0.8rem;font-family:ui-monospace,Consolas,monospace;font-size:0.68rem;color:#A0B5A9;letter-spacing:2px">GATES FIRED</div>', unsafe_allow_html=True)
                for g in gates_list:
                    st.markdown(f'<div style="font-family:ui-monospace,Consolas,monospace;font-size:0.72rem;color:#A0B5A9;padding:2px 0">▸ {escape(str(g))}</div>', unsafe_allow_html=True)
            if shap_data.get("lstm_attributions"):
                st.subheader("LSTM score attribution")
                st.dataframe(shap_data["lstm_attributions"], hide_index=True)
        elif selected == shap_coin:
            st.info(f"No explanation is available for {shap_coin}.")


    with col_log:
        st.markdown('<div class="st2">Trade log · All markets</div>', unsafe_allow_html=True)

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
                    <div class="mc-label">Recent fills</div>
                    <div class="mc-value" style="font-size:1.1rem">{_total_trades}</div>
                </div>""", unsafe_allow_html=True)
            with ps2:
                st.markdown(f"""
                <div class="mc" style="padding:0.5rem 0.8rem">
                    <div class="mc-label">Recent closed P&L</div>
                    <div class="mc-value {_pnl_color}" style="font-size:1.1rem">{_pnl_sign}${_total_pnl:.2f}</div>
                </div>""", unsafe_allow_html=True)
            with ps3:
                st.markdown(f"""
                <div class="mc" style="padding:0.5rem 0.8rem">
                    <div class="mc-label">Recent win rate</div>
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
                border = "#64E6A2" if action == "LONG" else "#FF9392" if action == "SHORT" else "#B5C9BC"
                pnl_str = f"PnL: {float(pnl):+.2f}" if pnl is not None else "Entry fill"
                st.markdown(f"""
                <div class="trade-row" style="border-left-color:{border}">
                    <div style="display:flex;justify-content:space-between;align-items:center">
                        <span style="color:{border};font-size:0.8rem;letter-spacing:2px">{escape(str(action))}</span>
                        <span style="color:#A0B5A9;font-size:0.68rem">{escape(str(ts))}</span>
                    </div>
                    <div style="font-size:0.85rem;color:#BCCFC1;margin:2px 0">{escape(str(coin))} &nbsp;@&nbsp; ${price:,.2f}</div>
                    <div style="font-size:0.68rem;color:#A0B5A9">
                        CONF {escape(str(conf))}/100 &nbsp;·&nbsp; RSI {rsi} &nbsp;·&nbsp; RL {escape(str(rl))} &nbsp;·&nbsp; SL ${sl:,.2f} &nbsp;·&nbsp; {pnl_str}
                    </div>
                </div>""", unsafe_allow_html=True)
        elif trades_live:
            st.info("No paper trades have been recorded in the current database.")
        else:
            st.info("The trade log is currently unavailable.")

        if trades:
            st.markdown('<div class="st2">Latest trade · Raw JSON</div>', unsafe_allow_html=True)
            st.json(trades[0])
# ── Auto-refresh trigger (non-blocking — doesn't freeze the UI/dropdowns) ─────
if auto_refresh:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=60_000, key="zoro_autorefresh")
