"""Shared SQLite/PostgreSQL storage for signal snapshots and paper trades."""
from datetime import datetime, timezone
from functools import lru_cache
import os

from sqlalchemy.exc import SQLAlchemyError

from sqlalchemy import (
    Column, DateTime, Float, Integer, MetaData, String,
    Table, bindparam, create_engine, func, select, text,
)


@lru_cache(maxsize=1)
def get_engine():
    url = os.environ.get("DATABASE_URL", "sqlite:///zoro_live.db")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return create_engine(url, pool_pre_ping=True, hide_parameters=True)


metadata = MetaData()

trades_table = Table(
    "trades", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("timestamp", DateTime(timezone=True), nullable=False),
    Column("symbol", String(20), nullable=False),
    Column("action", String(10), nullable=False),
    Column("price", Float, nullable=False),
    Column("qty", Float, nullable=False),
    Column("position_value", Float),
    Column("stop_loss", Float),
    Column("take_profit", Float),
    Column("pnl", Float),
    Column("rsi", Float),
    Column("confidence", Integer),
    Column("direction", String(10)),
    Column("rl_signal", String(10)),
    Column("lstm_prob", Float),
    Column("coin", String(10)),
)

signals_table = Table(
    "signals", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("timestamp", DateTime(timezone=True), nullable=False),
    Column("symbol", String(20), nullable=False),
    Column("direction", String(10), nullable=False),
    Column("confidence", Integer, nullable=False),
    Column("rsi", Float),
    Column("lstm_prob", Float),
    Column("rl_signal", String(10)),
    Column("price", Float),
    Column("actionable", String(5)),
)

scan_candles = Table(
    "scan_candles", metadata,
    Column("symbol", String(20), primary_key=True),
    Column("timestamp", DateTime(timezone=True), primary_key=True),
)

scanner_state = Table(
    "scanner_state", metadata,
    Column("symbol", String(20), primary_key=True),
    Column("checked_at", DateTime(timezone=True)),
    Column("last_candle_at", DateTime(timezone=True)),
    Column("outcome", String(20)),
)


def check_database():
    with get_engine().connect() as conn:
        conn.execute(select(scanner_state.c.symbol).limit(1))


def read_scanner_state():
    with get_engine().connect() as conn:
        return {row["symbol"]: dict(row) for row in conn.execute(select(scanner_state)).mappings()}


def init_db():
    try:
        with get_engine().begin() as conn:
            # Serialize startup across the API and scanner before create_all's checks.
            if conn.dialect.name == "postgresql":
                conn.execute(text("SELECT pg_advisory_xact_lock(879625322)"))
            elif conn.dialect.name == "sqlite":
                conn.exec_driver_sql("BEGIN IMMEDIATE")
            metadata.create_all(conn)
            conn.execute(text("""
                INSERT INTO scanner_state (symbol, last_candle_at)
                SELECT symbol, MAX(timestamp) FROM scan_candles GROUP BY symbol
                ON CONFLICT (symbol) DO NOTHING
            """))
            conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS idx_trades_symbol_ts ON trades (symbol, timestamp DESC)")
            conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS idx_signals_symbol_ts ON signals (symbol, timestamp DESC)")
    except (SQLAlchemyError, ValueError, ImportError) as exc:
        raise RuntimeError(f"Database initialization failed ({type(exc).__name__})") from None


def _claim(conn, signal):
    return conn.execute(text("""
        INSERT INTO scan_candles (symbol, timestamp) VALUES (:symbol, :timestamp)
        ON CONFLICT (symbol, timestamp) DO NOTHING
    """).bindparams(bindparam("symbol", type_=String),
                    bindparam("timestamp", type_=DateTime(timezone=True))), {
        "symbol": signal["symbol"], "timestamp": signal["timestamp"],
    }).rowcount == 1


def _write_scan(conn, signal, trade):
    conn.execute(signals_table.insert().values(**signal))
    if trade is not None:
        conn.execute(trades_table.insert().values(**trade))


def record_scan(signal: dict, trade: dict | None = None):
    """Import an already computed signal and fill into an offline database."""
    with get_engine().begin() as conn:
        if not _claim(conn, signal):
            return False
        _write_scan(conn, signal, trade)
    return True


def save_scan_status(symbol, checked_at, outcome):
    """Store the latest attempt separately from the market candle timestamp."""
    with get_engine().begin() as conn:
        _lock_symbol(conn, symbol)
        _save_status(conn, symbol, checked_at, outcome)


def _lock_symbol(conn, symbol):
    conn.execute(text("""
        INSERT INTO scanner_state (symbol) VALUES (:symbol)
        ON CONFLICT (symbol) DO NOTHING
    """), {"symbol": symbol})
    # A write lock serializes both PostgreSQL rows and SQLite transactions.
    conn.execute(scanner_state.update().where(scanner_state.c.symbol == symbol).values(symbol=symbol))


def _save_status(conn, symbol, checked_at, outcome):
    cols = scanner_state.c
    conn.execute(scanner_state.update().where(
        cols.symbol == symbol, (cols.checked_at.is_(None) | (cols.checked_at <= checked_at)),
    ).values(checked_at=checked_at, outcome=outcome))


def process_candle(signal, checked_at, decide_trade):
    """Order candles per symbol and compute each fill from the committed position."""
    symbol = signal["symbol"]
    candle = signal["timestamp"]
    cols = trades_table.c
    with get_engine().begin() as conn:
        _lock_symbol(conn, symbol)
        previous = conn.scalar(select(func.max(scan_candles.c.timestamp)).where(
            scan_candles.c.symbol == symbol))
        if previous is not None and candle <= as_utc(previous):
            _save_status(conn, symbol, checked_at, "ok")
            return None

        position = conn.execute(select(trades_table).where(
            cols.symbol == symbol, (cols.take_profit.is_not(None) | (cols.action == "CLOSE")),
        ).order_by(cols.timestamp.desc(), cols.id.desc()).limit(1)).mappings().first()
        trade = decide_trade(position if position and position["action"] in ("LONG", "SHORT") else None)
        if not _claim(conn, signal):
            return None
        _write_scan(conn, signal, trade)
        conn.execute(scanner_state.update().where(scanner_state.c.symbol == symbol).values(last_candle_at=candle))
        _save_status(conn, symbol, checked_at, "ok")
    return trade


def fetch_scan_watermarks():
    query = select(scan_candles.c.symbol, func.max(scan_candles.c.timestamp)).group_by(scan_candles.c.symbol)
    with get_engine().connect() as conn:
        return {symbol: as_utc(timestamp) for symbol, timestamp in conn.execute(query)}


def fetch_trades(symbol: str | None = None, limit: int = 100) -> list[dict]:
    query = select(trades_table).order_by(trades_table.c.timestamp.desc(), trades_table.c.id.desc()).limit(limit)
    if symbol:
        query = query.where(trades_table.c.symbol == symbol)
    with get_engine().connect() as conn:
        return [dict(row) for row in conn.execute(query).mappings()]


def fetch_pnl_summary() -> list[dict]:
    sql = text("""
        SELECT coin, COUNT(*) AS total_trades, SUM(pnl) AS total_pnl,
               AVG(pnl) AS avg_pnl,
               100.0 * SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) / COUNT(*) AS win_rate_pct
        FROM trades
        WHERE action = 'CLOSE' AND pnl IS NOT NULL
        GROUP BY coin ORDER BY total_pnl DESC
    """)
    with get_engine().connect() as conn:
        return [dict(row) for row in conn.execute(sql).mappings()]


def _latest_rows(table, condition):
    cols = table.c
    rank = func.row_number().over(partition_by=cols.symbol,
                                  order_by=(cols.timestamp.desc(), cols.id.desc())).label("rank")
    ranked = select(table, rank).where(condition).subquery()
    query = select(*(ranked.c[col.name] for col in cols)).where(ranked.c.rank == 1).order_by(ranked.c.symbol)
    with get_engine().connect() as conn:
        return [dict(row) for row in conn.execute(query).mappings()]


def fetch_latest_signals(symbol: str | None = None):
    condition = signals_table.c.symbol == symbol if symbol else True
    return _latest_rows(signals_table, condition)


def fetch_open_positions():
    cols = trades_table.c
    latest = _latest_rows(trades_table, (cols.take_profit.is_not(None)) | (cols.action == "CLOSE"))
    return {row["symbol"]: row for row in latest if row["action"] in ("LONG", "SHORT")}


def as_utc(timestamp: datetime) -> datetime:
    return timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp.astimezone(timezone.utc)
