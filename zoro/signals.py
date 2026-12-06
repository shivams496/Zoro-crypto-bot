"""Seven-gate confidence scoring for simulated long and short signals."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .config import config
from .data import latest_scalars
from .lstm_model import get_lstm_prediction
from .rl_agent import get_rl_prediction
from .sentiment import get_sentiment_result

Direction = Literal["LONG", "SHORT", "FLAT"]


@dataclass
class SignalResult:
    symbol:     str
    price:      float
    rsi:        float
    direction:  Direction
    confidence: int
    gates:      list[str] = field(default_factory=list)
    atr:        float = 0.0
    stop_loss:  float = 0.0
    rl_signal:  str   = "HOLD"
    lstm_prob:  float = 0.5
    sentiment:  float = 0.0
    gate_points: dict[str, int] = field(default_factory=dict)
    model_usage: dict[str, str] = field(default_factory=dict)

    @property
    def actionable(self) -> bool:
        return self.confidence >= config.SIGNAL_THRESHOLD and self.direction != "FLAT"


def run_signal_engine(symbol: str, df: pd.DataFrame,
                      sentiment_score: float | None = None, *, use_models: bool = True) -> SignalResult | None:
    """
    Run the 7-gate signal engine on the latest bar of *df*.

    Parameters
    ----------
    symbol          : coin ticker e.g. "ETH-USD"
    df              : DataFrame from data.fetch_crypto_data()
    sentiment_score : float in [-1, 1] or None.
                      If None (default), FinBERT fetches live headlines.
                      Pass a float to override (useful for testing).

    Returns None if df is invalid.
    """
    if df is None or df.empty:
        return None

    row = df.iloc[-1]

    price   = float(row["Close"])
    rsi     = float(row["RSI"])
    macd_h  = float(row["MACD_Hist"])
    bb_pos  = float(row["BB_Position"])   # 0 = lower band, 1 = upper
    sma20   = float(row["SMA_20"])
    sma50   = float(row["SMA_50"])
    atr     = float(row["ATR"])

    if not np.isfinite([price, rsi, macd_h, bb_pos, sma20, sma50, atr]).all() or price <= 0:
        return None
    scalars = latest_scalars(df)
    lstm_prob, lstm_state = get_lstm_prediction(df) if use_models else (0.5, "skipped")
    market_source = df.attrs.get("market_source")
    rl_signal, ppo_state = get_rl_prediction(symbol, scalars, market_source) if use_models else ("HOLD", "skipped")
    sentiment_state = "override"
    if sentiment_score is None:
        sentiment_score, sentiment_state = get_sentiment_result() if use_models else (0.0, "skipped")
    sentiment_score = float(np.clip(np.nan_to_num(sentiment_score, nan=0.0), -1, 1))

    points = {}
    direction: Direction = "FLAT"
    gates: list[str] = []

    # ── Gate 1: RSI ───────────────────────────────────────────────────────
    if rsi < config.RSI_OVERSOLD:
        points["RSI"] = 20
        direction = "LONG"
        gates.append(f"RSI={rsi:.1f} oversold")
    elif rsi > config.RSI_OVERBOUGHT:
        points["RSI"] = 20
        direction = "SHORT"
        gates.append(f"RSI={rsi:.1f} overbought")

    # ── Gate 2: SMA trend ─────────────────────────────────────────
    if price > sma20 > sma50:
        if direction == "LONG":
            points["SMA trend"] = 10
        elif direction == "SHORT":
            points["SMA trend"] = -5
        gates.append("SMA bullish alignment")
    elif price < sma20 < sma50:
        if direction == "SHORT":
            points["SMA trend"] = 10
        elif direction == "LONG":
            points["SMA trend"] = -5
        gates.append("SMA bearish alignment")

    # ── Gate 3: MACD histogram ────────────────────────────────────────────
    if macd_h > 0 and direction == "LONG":
        points["MACD"] = 10
        gates.append("MACD bullish")
    elif macd_h < 0 and direction == "SHORT":
        points["MACD"] = 10
        gates.append("MACD bearish")

    # ── Gate 4: Bollinger Bands ───────────────────────────────────────────
    if bb_pos <= 0.1 and direction == "LONG":
        points["BB"] = 10
        gates.append(f"BB oversold ({bb_pos:.2f})")
    elif bb_pos >= 0.9 and direction == "SHORT":
        points["BB"] = 10
        gates.append(f"BB overbought ({bb_pos:.2f})")

    # ── Gate 5: LSTM ──────────────────────────────────────────────────────
    if lstm_prob > 0.60 and direction == "LONG":
        points["LSTM"] = 20
        gates.append(f"LSTM {lstm_prob:.0%} bullish")
    elif lstm_prob < 0.40 and direction == "SHORT":
        points["LSTM"] = 20
        gates.append(f"LSTM {lstm_prob:.0%} bearish")

    # ── Gate 6: FinBERT Sentiment ─────────────────────────────────────────
    # sentiment_score is in [-1, 1]
    # Scale to ±10 confidence points max
    direction_sign = {"LONG": 1, "SHORT": -1, "FLAT": 0}[direction]
    sent_pts = int(sentiment_score * 10 * direction_sign)
    if sent_pts != 0:
        points["FinBERT"] = sent_pts
        label = "bullish" if sentiment_score > 0.15 else \
                "bearish" if sentiment_score < -0.15 else "neutral"
        gates.append(f"FinBERT {label} ({sentiment_score:+.2f}) {sent_pts:+d}pts")

    # ── Gate 7: RL agent ──────────────────────────────────────────────────
    if rl_signal == "BUY" and direction == "LONG":
        points["RL"] = 10
        gates.append("PPO BUY" if ppo_state in ("active", "cross_source_experiment") else "Technical fallback BUY")
    elif rl_signal == "SELL" and direction == "SHORT":
        points["RL"] = 10
        gates.append("PPO SELL" if ppo_state in ("active", "cross_source_experiment") else "Technical fallback SELL")
    elif rl_signal != "HOLD":
        points["RL"] = -5
        gates.append(f"{rl_signal} disagrees with the technical direction")

    confidence = max(0, min(50 + sum(points.values()), 100))

    # ── Stop-loss ─────────────────────────────────────────────────────────
    if direction == "LONG":
        stop_loss = price - config.ATR_STOP_MULTIPLIER * atr
    elif direction == "SHORT":
        stop_loss = price + config.ATR_STOP_MULTIPLIER * atr
    else:
        stop_loss = 0.0

    return SignalResult(
        symbol=symbol,
        price=price,
        rsi=rsi,
        direction=direction,
        confidence=confidence,
        gates=gates,
        atr=atr,
        stop_loss=stop_loss,
        rl_signal=rl_signal,
        lstm_prob=lstm_prob,
        sentiment=sentiment_score,
        gate_points=points,
        model_usage={"lstm": lstm_state, "ppo": ppo_state, "finbert": sentiment_state},
    )
