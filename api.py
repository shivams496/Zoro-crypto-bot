"""FastAPI read-only interface for signals, paper fills and explanations."""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import logging
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from zoro.config import config
from zoro.data import HOUR, fetch_crypto_data
from zoro.database import (
    as_utc, check_database, fetch_latest_signals, fetch_open_positions, fetch_pnl_summary, fetch_trades,
    init_db, read_scanner_state,
)
from zoro.explainability import explain_trade
from zoro.signals import run_signal_engine
from zoro.public_work import MarketWork, WorkBusy

log = logging.getLogger(__name__)
_start_time = datetime.now(timezone.utc)
_explanation_work = MarketWork(config.COINS, ttl=60, failure_ttl=30, cooldown=5)


@asynccontextmanager
async def lifespan(app):
    init_db()
    yield


app = FastAPI(title="ZORO Crypto Bot API", version="2.0.0", lifespan=lifespan)
origins = os.getenv("ZORO_CORS_ORIGINS", "http://localhost:7860,http://127.0.0.1:7860,http://localhost:8081,http://127.0.0.1:8081")
app.add_middleware(CORSMiddleware, allow_origins=origins.split(","), allow_methods=["GET"])


def _read(query, **kwargs):
    try:
        return query(**kwargs)
    except SQLAlchemyError as exc:
        log.warning("Database read failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Database unavailable") from exc


def _clean(rows):
    return [{key: as_utc(value).isoformat() if isinstance(value, datetime) else value
             for key, value in row.items()} for row in rows]


@app.get("/")
def health():
    return {"status": "ok", "service": "ZORO Crypto Bot API", "version": app.version,
            "revision": os.getenv("ZORO_REVISION") or None,
            "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/ready")
def readiness():
    _read(check_database)
    return {"status": "ready"}


@app.get("/signal")
def get_signal(symbol: str | None = Query(None, max_length=20)):
    return _clean(_read(fetch_latest_signals, symbol=symbol))


@app.get("/trades")
def get_trades(symbol: str | None = Query(None, max_length=20), limit: int = Query(50, ge=1, le=500)):
    return _clean(_read(fetch_trades, symbol=symbol, limit=limit))


@app.get("/backtest")
def get_backtest():
    """Historical route name for closed paper-trade P&L."""
    return {"generated_at": datetime.now(timezone.utc).isoformat(),
            "note": "Realized P&L from the paper trader database",
            "coins": _read(fetch_pnl_summary)}


@app.get("/status")
def get_status():
    now = datetime.now(timezone.utc)
    market = []
    rows = _read(read_scanner_state)
    for symbol in config.COINS:
        row = rows.get(symbol, {})
        checked = as_utc(row["checked_at"]) if row.get("checked_at") else None
        candle = as_utc(row["last_candle_at"]) if row.get("last_candle_at") else None
        active = checked is not None and now - checked <= timedelta(minutes=5)
        market.append({
            "symbol": symbol, "last_check_at": checked, "last_candle_at": candle,
            "status": row.get("outcome") if active else "inactive" if checked else "awaiting_data",
        })
    latest = max((row["last_candle_at"] for row in market if row["last_candle_at"]), default=None)
    healthy = sum(row["status"] == "ok" for row in market)
    return {
        "status": "running",
        "scanner_status": ("recent" if healthy == len(market) else "degraded" if healthy or rows else "awaiting_data"),
        "last_signal_at": latest.isoformat() if latest else None,
        "uptime_seconds": round((now - _start_time).total_seconds()),
        "open_positions": len(_read(fetch_open_positions)),
        "coins_tracked": list(config.COINS),
        "markets": market,
        "timestamp": now.isoformat(),
    }


def _compute_explanation(symbol):
    df = fetch_crypto_data(symbol)
    if df is None:
        return None
    result = run_signal_engine(symbol, df)
    if result is None:
        return None
    explanation = explain_trade(symbol, df, result, output_dir=None)
    explanation["candle_closed_at"] = as_utc((df.index[-1] + HOUR).to_pydatetime()).isoformat()
    return explanation


@app.get("/explain")
def explain(symbol: str = Query("BNB-USD", max_length=20)):
    if symbol not in config.COINS:
        raise HTTPException(status_code=404, detail="Unknown symbol")
    try:
        explanation = _explanation_work.get(symbol, lambda: _compute_explanation(symbol))
        if explanation is None:
            raise HTTPException(status_code=503, detail="Market data or signal unavailable")
        return explanation
    except WorkBusy as exc:
        raise HTTPException(
            status_code=429, detail="Analysis busy; try again shortly",
            headers={"Retry-After": str(exc.retry_after)},
        ) from None
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("Explanation generation failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Explanation unavailable") from None
