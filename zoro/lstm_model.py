"""Load a trusted, versioned Keras artifact with embedded training-only scaling."""
from functools import lru_cache
import logging

import numpy as np
import pandas as pd

from .artifacts import LSTM_SCHEMA, source_allowed, verify_artifact
from .config import config
from .data import HOUR, compute_indicators

log = logging.getLogger(__name__)
FEATURES = config.LSTM_FEATURES
SEQUENCE_LEN = config.LSTM_SEQUENCE_LEN


@lru_cache(maxsize=1)
def _artifact():
    if config.LSTM_MODEL_PATH:
        try:
            return verify_artifact(config.LSTM_MODEL_PATH, LSTM_SCHEMA)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("LSTM artifact rejected (%s)", type(exc).__name__)
    return None


@lru_cache(maxsize=1)
def load_model():
    artifact = _artifact()
    if artifact is None:
        return None
    try:
        from tensorflow.keras.models import load_model as keras_load
        model = keras_load(artifact.path, compile=False, safe_mode=True)
        if model.input_shape[1:] != (SEQUENCE_LEN, len(FEATURES)) or model.output_shape[-1] != 1:
            raise ValueError("Unexpected LSTM schema")
        if model.get_layer("training_minmax") is None:
            raise ValueError("Missing embedded scaling")
        return model
    except Exception as exc:
        log.warning("LSTM artifact could not be loaded (%s)", type(exc).__name__)
        return None


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build unscaled inputs with the same feature code as offline training."""
    return compute_indicators(df.copy())[FEATURES].to_numpy(dtype=np.float32)


def latest_input(df: pd.DataFrame, offset: int = 0) -> np.ndarray | None:
    end = len(df) - offset
    start = end - SEQUENCE_LEN
    if start < 19:
        return None
    if isinstance(df.index, pd.DatetimeIndex):
        if not df.index[start - 19:end].to_series().diff().iloc[1:].eq(HOUR).all():
            return None
    features = feature_matrix(df)[start:end]
    return features[np.newaxis, ...] if np.isfinite(features).all() else None


def get_lstm_prediction(df: pd.DataFrame) -> tuple[float, str]:
    if not config.LSTM_MODEL_PATH:
        return 0.5, "disabled"
    artifact = _artifact()
    if artifact is None:
        return 0.5, "artifact_unavailable"
    if not isinstance(df, pd.DataFrame) or not {"Close", "High", "Low", "Volume"} <= set(df):
        return 0.5, "input_unavailable"
    source = df.attrs.get("market_source")
    if not source_allowed(artifact, source, config.ALLOW_CROSS_SOURCE_MODELS):
        return 0.5, "source_mismatch"
    try:
        inputs = latest_input(df)
        if inputs is None:
            return 0.5, "input_unavailable"
        model = load_model()
        if model is None:
            return 0.5, "artifact_unavailable"
        probability = float(np.asarray(model(inputs, training=False)).item())
        if np.isfinite(probability) and 0 <= probability <= 1:
            return probability, "active" if artifact.market_source == source else "cross_source_experiment"
    except Exception as exc:
        log.warning("LSTM inference failed (%s)", type(exc).__name__)
    return 0.5, "inference_failed"


def get_lstm_prob(df: pd.DataFrame) -> float:
    """Return the four-hour upward score, with 0.5 as the neutral fallback."""
    return get_lstm_prediction(df)[0]
