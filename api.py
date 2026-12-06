"""FastAPI read-only interface for signals, paper fills and explanations."""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import logging
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from zoro.config import config
from zoro.data import fetch_crypto_data
from zoro.database import (
    as_utc, fetch_latest_signals, fetch_open_positions, fetch_pnl_summary, fetch_trades, init_db,
)
from zoro.explainability import explain_trade
from zoro.signals import run_signal_engine

log = logging.getLogger(__name__)
_start_time = datetime.now(timezone.utc)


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
            "timestamp": datetime.now(timezone.utc).isoformat()}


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
    signals = _read(fetch_latest_signals)
    latest = max((as_utc(row["timestamp"]) for row in signals), default=None)
    return {
        "status": "running",
        "scanner_status": ("recent" if latest and now - latest < timedelta(hours=3)
                           else "stale" if latest else "awaiting_data"),
        "last_signal_at": latest.isoformat() if latest else None,
        "uptime_seconds": round((now - _start_time).total_seconds()),
        "open_positions": len(_read(fetch_open_positions)),
        "coins_tracked": list(config.COINS),
        "timestamp": now.isoformat(),
    }


@app.get("/explain")
def explain(symbol: str = Query("BNB-USD", max_length=20)):
    if symbol not in config.COINS:
        raise HTTPException(status_code=404, detail="Unknown symbol")
    try:
        df = fetch_crypto_data(symbol)
        if df is None:
            raise HTTPException(status_code=503, detail="Market data unavailable")
        result = run_signal_engine(symbol, df)
        if result is None:
            raise HTTPException(status_code=503, detail="No signal available")
        return explain_trade(symbol, df, result, output_dir=None)
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("Explanation generation failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Explanation unavailable") from exc
