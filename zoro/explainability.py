"""Explain scored signal gates and optionally attribute the LSTM score."""
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import config
from .lstm_model import FEATURES, SEQUENCE_LEN, latest_input, load_model

log = logging.getLogger(__name__)


def _lstm_attributions(df: pd.DataFrame):
    if os.getenv("ZORO_SHAP", "0") != "1":
        return []
    try:
        current = latest_input(df)
        background = latest_input(df, offset=SEQUENCE_LEN)
        model = load_model() if current is not None and background is not None else None
        if model is None:
            return []
        import shap

        values = np.asarray(shap.GradientExplainer(model, background).shap_values(current))
        signed = values.reshape(SEQUENCE_LEN, len(FEATURES)).sum(axis=0)
        if not np.isfinite(signed).all():
            return []
        total = np.abs(signed).sum() or 1
        return sorted([
            {"feature": name, "label": name, "pct": round(abs(float(value)) / total * 100, 1),
             "description": "Raises LSTM score" if value > 0 else "Lowers LSTM score" if value < 0 else "Neutral",
             "bullish": bool(value > 0)}
            for name, value in zip(FEATURES, signed) if value != 0
        ], key=lambda value: value["pct"], reverse=True)
    except Exception as exc:
        log.warning("LSTM attribution unavailable (%s)", type(exc).__name__)
        return []


def explain_trade(symbol: str, df: pd.DataFrame, signal_result,
                  output_dir: str | None = "zoro_explanations") -> dict:
    if symbol not in config.COINS:
        raise ValueError("Unknown symbol")
    points = signal_result.gate_points
    total = sum(abs(value) for value in points.values()) or 1
    contributions = sorted([
        {"feature": name, "label": name, "pct": round(abs(value) / total * 100, 1),
         "description": f"{value:+d} confidence points", "bullish": value > 0}
        for name, value in points.items()
    ], key=lambda value: value["pct"], reverse=True)
    action = {"LONG": "BUY", "SHORT": "SHORT", "FLAT": "HOLD"}[signal_result.direction]
    reasons = ", ".join(f"{name} {value:+d}" for name, value in points.items()) or "no scored gates"
    result = {
        "symbol": symbol, "direction": signal_result.direction, "action": action,
        "price": signal_result.price, "confidence": signal_result.confidence,
        "rsi": signal_result.rsi, "lstm_prob": signal_result.lstm_prob,
        "sentiment": signal_result.sentiment, "feature_contributions": contributions,
        "dominant_reason": contributions[0]["label"] if contributions else "No scored gates",
        "human_explanation": (
            f"{action} signal at ${signal_result.price:,.2f}. Confidence "
            f"{signal_result.confidence}/100 from a 50-point base: {reasons}."
        ),
        "model_usage": signal_result.model_usage, "market_source": df.attrs.get("market_source"),
        "gates": signal_result.gates, "method": "gate_analysis", "gate_points": points,
    }
    attributions = (_lstm_attributions(df)
                    if signal_result.model_usage.get("lstm") in ("active", "cross_source_experiment") else [])
    if attributions:
        result["lstm_attributions"] = attributions
    if output_dir is not None:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"explain_{symbol.replace('-', '_')}_latest.json").write_text(json.dumps(result, indent=2))
    return result


def explain_from_json(trade_log_path: str = "zoro_trade_log.json") -> list[dict]:
    """Summarize closed historical fills whose logs contain no gate attribution."""
    try:
        trades = json.loads(Path(trade_log_path).read_text())
    except (OSError, ValueError):
        return []
    return [
        {"symbol": trade.get("symbol"), "direction": trade.get("direction"),
         "price": trade.get("price"), "pnl": trade["pnl"], "confidence": trade.get("confidence"),
         "top_reason": None, "contributions": []}
        for trade in trades if trade.get("pnl") is not None
    ]
