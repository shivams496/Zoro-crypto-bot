"""
zoro/backtest.py — Backtesting engine with real metrics

Metrics computed
----------------
- Sharpe ratio (annualised, hourly data)
- Max drawdown %
- Average win / average loss
- Risk-reward ratio (avg_win / |avg_loss|)
- Win rate
- Total return %

Usage
-----
    from zoro.backtest import run_backtest, print_backtest_summary
    result = run_backtest("ETH-USD", strategy="rsi")
    print_backtest_summary(result)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .config import config
from .data import compute_indicators, download_hourly

Strategy = Literal["rsi", "buy_hold"]


@dataclass
class BacktestResult:
    symbol:       str
    strategy:     str
    total_return: float    # e.g. 0.12 = +12 %
    sharpe:       float | None
    max_drawdown: float    # e.g. -0.25 = -25 %
    avg_win:      float
    avg_loss:     float
    rr_ratio:     float | None    # avg_win / |avg_loss|, want > 1.5
    win_rate:     float    # 0-1
    n_trades:     int
    trade_log:    list[dict] = field(default_factory=list)

    def flag(self) -> str:
        """Return a one-line health flag."""
        flags = []
        if self.sharpe is not None and self.sharpe < config.MIN_SHARPE:
            flags.append(f"Sharpe {self.sharpe:.2f} < {config.MIN_SHARPE} ⚠️")
        if self.rr_ratio is not None and self.rr_ratio < 1.0:
            flags.append(f"R:R {self.rr_ratio:.2f} < 1.0 ⚠️")
        if self.max_drawdown < -0.30:
            flags.append(f"Drawdown {self.max_drawdown:.1%} ⚠️")
        return " | ".join(flags) if flags else "OK ✅"


def _compute_metrics(trade_log: list[dict], equity_curve: pd.Series,
                     symbol: str, strategy: str) -> BacktestResult:
    """Crunch the numbers from raw trade log and equity curve."""
    returns = equity_curve.pct_change().dropna()

    # Crypto trades around the clock.
    if len(returns) < 2 or returns.std() == 0:
        sharpe = None
    else:
        sharpe = float(returns.mean() / returns.std() * np.sqrt(365 * 24))

    # Max drawdown
    roll_max = equity_curve.cummax()
    drawdown = (equity_curve - roll_max) / roll_max
    max_dd   = float(drawdown.min())

    # Win / loss stats from trade log
    pnls = [t["pnl"] for t in trade_log if t.get("pnl") is not None]
    wins   = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]

    avg_win  = float(np.mean(wins))   if wins   else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    rr_ratio = abs(avg_win / avg_loss) if avg_loss != 0 and wins else None
    win_rate = len(wins) / len(pnls) if pnls else 0.0
    total_return = float((equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1)

    return BacktestResult(
        symbol=symbol,
        strategy=strategy,
        total_return=total_return,
        sharpe=sharpe,
        max_drawdown=max_dd,
        avg_win=avg_win,
        avg_loss=avg_loss,
        rr_ratio=rr_ratio,
        win_rate=win_rate,
        n_trades=len(pnls),
        trade_log=trade_log,
    )


def _simulate(df: pd.DataFrame, strategy: Strategy) -> tuple[list[dict], pd.Series]:
    """Use the previous close's RSI to trade at the next open with both fees."""
    cash = 10_000.0
    qty = 0.0
    entry = 0.0
    entry_cash = 0.0
    fee = config.FEE_RATE
    equity = [cash]
    trades = []

    def sell(timestamp, price, action):
        proceeds = qty * price * (1 - fee)
        trades.append({
            "timestamp": str(timestamp), "action": action, "entry": entry,
            "exit": price, "qty": qty, "position_value": qty * price,
            "pnl": proceeds - entry_cash,
        })
        return proceeds

    for i in range(1, len(df)):
        timestamp = df.index[i]
        open_price = float(df["Open"].iloc[i])
        close = float(df["Close"].iloc[i])
        rsi = df["RSI"].iloc[i - 1]
        buy = i == 1 if strategy == "buy_hold" else rsi < config.RSI_OVERSOLD
        if not qty and buy:
            entry_cash, entry = cash, open_price
            qty = cash * (1 - fee) / entry
            cash = 0.0
            if strategy == "buy_hold":
                trades.append({
                    "timestamp": str(timestamp), "action": "BUY", "entry": entry,
                    "exit": None, "qty": qty, "position_value": qty * entry, "pnl": None,
                })
        elif qty and strategy == "rsi" and rsi > config.RSI_OVERBOUGHT:
            cash = sell(timestamp, open_price, "SELL")
            qty = 0.0

        if qty and i == len(df) - 1:
            cash = sell(timestamp, close, "CLOSE")
            qty = 0.0
        equity.append(cash + qty * close)

    return trades, pd.Series(equity, index=df.index, dtype=float)


def run_backtests(symbol: str, strategies: tuple[Strategy, ...]) -> list[BacktestResult] | None:
    """Use the same validated candle download for all requested strategies."""
    if not strategies or any(strategy not in ("rsi", "buy_hold") for strategy in strategies):
        raise ValueError("Unknown or missing strategy")
    if symbol not in config.COINS:
        raise ValueError("Unknown market")
    try:
        df = compute_indicators(download_hourly(symbol, config.BACKTEST_PERIOD)).dropna()
    except Exception as exc:
        print(f"[WARN] Backtest data unavailable for {symbol} ({type(exc).__name__})")
        return None
    if len(df) < 2:
        return None
    results = []
    for strategy in strategies:
        trade_log, equity = _simulate(df, strategy)
        results.append(_compute_metrics(trade_log, equity, symbol, strategy))
    return results


def run_backtest(symbol: str, strategy: Strategy = "rsi") -> BacktestResult | None:
    """Simulate one strategy on continuous closed hourly data."""
    results = run_backtests(symbol, (strategy,))
    return results[0] if results else None


def print_backtest_summary(result: BacktestResult) -> None:
    """Print a formatted backtest summary table."""
    w = 55
    print("=" * w)
    print(f"  BACKTEST — {result.symbol}  [{result.strategy.upper()}]")
    print("=" * w)
    print(f"  Total Return   : {result.total_return:>+8.1%}")
    sharpe = f"{result.sharpe:.2f}" if result.sharpe is not None else "n/a"
    print(f"  Sharpe Ratio   : {sharpe:>8}")
    print(f"  Max Drawdown   : {result.max_drawdown:>8.1%}")
    print(f"  Win Rate       : {result.win_rate:>8.1%}  ({result.n_trades} trades)")
    print(f"  Avg Win        : {result.avg_win:>+8.2f}")
    print(f"  Avg Loss       : {result.avg_loss:>+8.2f}")
    ratio = f"{result.rr_ratio:.2f}" if result.rr_ratio is not None else "n/a"
    print(f"  Risk/Reward    : {ratio:>8}")
    print(f"  Health         : {result.flag()}")
    print("=" * w)
