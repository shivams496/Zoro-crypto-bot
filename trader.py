"""Run the single-writer paper trader against closed hourly candles."""
from datetime import datetime, timedelta, timezone
from html import unescape
import json
import logging
import os
from pathlib import Path
import signal
from threading import Event

import pandas as pd

from zoro.alerts import send_email, send_telegram, signal_message
from zoro.config import config
from zoro.data import HOUR, fetch_crypto_data
from zoro.database import (
    fetch_scan_watermarks, fetch_trades, init_db, process_candle, save_scan_status,
)
from zoro.signals import run_signal_engine

log = logging.getLogger(__name__)


def _calc_pnl(side: str, entry: float, exit_: float, qty: float) -> float:
    gross = (entry - exit_) if side == "SHORT" else (exit_ - entry)
    return qty * (gross - config.FEE_RATE * (entry + exit_))


def _signal_row(result, candle_closed_at):
    return {
        "timestamp": candle_closed_at, "symbol": result.symbol, "direction": result.direction,
        "confidence": result.confidence, "rsi": result.rsi, "lstm_prob": result.lstm_prob,
        "rl_signal": result.rl_signal, "price": result.price, "actionable": str(result.actionable).lower(),
    }


def _paper_trade(result, position, now):
    stop_loss = result.stop_loss
    if position is None:
        if not result.actionable or result.atr <= 0:
            return None
        distance = abs(result.price - stop_loss)
        target = result.price + (2 * distance if result.direction == "LONG" else -2 * distance)
        if min(target, stop_loss) <= 0:
            return None
        action = side = result.direction
        qty = config.POSITION_SIZE_USD / result.price
        pnl = None
    else:
        action, side = "CLOSE", position["action"]
        qty = position["qty"]
        stop_loss, target = position["stop_loss"], position["take_profit"]
        if min(stop_loss, target) < result.price < max(stop_loss, target):
            return None
        pnl = _calc_pnl(side, position["price"], result.price, qty)

    row = _signal_row(result, now)
    del row["actionable"]
    return {
        **row, "action": action, "direction": side, "qty": qty,
        "position_value": result.price * qty, "stop_loss": stop_loss,
        "take_profit": target, "pnl": pnl, "coin": result.symbol.removesuffix("-USD"),
    }


def _save_log():
    """Atomically refresh the optional display snapshot from the authoritative database."""
    path = Path(os.getenv("ZORO_TRADE_LOG", "zoro_trade_log.json"))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as snapshot:
        json.dump(list(reversed(fetch_trades(limit=500))), snapshot, indent=2, default=str)
    temporary.replace(path)


def run_loop(stop: Event | None = None):
    stop = stop if stop is not None else Event()
    init_db()
    last_candle = fetch_scan_watermarks()
    while not stop.is_set():
        for symbol in config.COINS:
            if stop.is_set():
                break
            try:
                bars = fetch_crypto_data(symbol)
                now = datetime.now(timezone.utc)
                if bars is None:
                    save_scan_status(symbol, now, "unavailable")
                    continue
                closed_at = (pd.Timestamp(bars.index[-1]) + HOUR).to_pydatetime()
                if closed_at > now or now - closed_at >= timedelta(hours=1):
                    save_scan_status(symbol, now, "stale")
                    continue
                previous = last_candle.get(symbol)
                if previous and closed_at <= previous:
                    save_scan_status(symbol, now, "ok")
                    continue
                result = run_signal_engine(symbol, bars)
                if result is None:
                    save_scan_status(symbol, now, "invalid")
                    continue
                now = datetime.now(timezone.utc)
                if now - closed_at >= timedelta(hours=1):
                    save_scan_status(symbol, now, "stale")
                    continue
                trade = process_candle(_signal_row(result, closed_at), now,
                                       lambda position: _paper_trade(result, position, now))
                last_candle[symbol] = closed_at
                if trade is None:
                    continue
                if trade["action"] == "CLOSE":
                    subject = f"ZORO CLOSE — {symbol}"
                    message = f"{subject}\nPaper P&L: ${trade['pnl']:+.2f}"
                else:
                    subject = f"ZORO {trade['action']} — {symbol}"
                    message = signal_message(symbol, result.direction, result.price,
                                             result.confidence, result.gates, result.stop_loss)
                    send_telegram(message)
                send_email(subject, unescape(message.replace("<b>", "").replace("</b>", "")))
                _save_log()
            except Exception as exc:
                log.warning("Scan failed for %s (%s)", symbol, type(exc).__name__)
                try:
                    save_scan_status(symbol, datetime.now(timezone.utc), "error")
                except Exception:
                    log.warning("Could not persist scanner status for %s", symbol)
        stop.wait(config.CHECK_INTERVAL_SEC)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    shutdown = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: shutdown.set())
    run_loop(shutdown)
