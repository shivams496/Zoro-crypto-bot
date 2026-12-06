"""Versioned PPO inference on the historical market-feature schema."""
from functools import lru_cache
import logging

import numpy as np

from .artifacts import PPO_SCHEMA, source_allowed, verify_artifact
from .config import config
from .data import PPO_FEATURES

log = logging.getLogger(__name__)
ACTIONS = ("HOLD", "BUY", "SELL")


@lru_cache(maxsize=1)
def _artifact():
    if config.RL_AGENT_PATH:
        try:
            return verify_artifact(config.RL_AGENT_PATH, PPO_SCHEMA)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("PPO artifact rejected (%s)", type(exc).__name__)
    return None


@lru_cache(maxsize=1)
def _load_agent():
    artifact = _artifact()
    if artifact is None:
        return None
    try:
        from stable_baselines3 import PPO
        agent = PPO.load(artifact.path, device="cpu")
        if (agent.observation_space.shape != (len(PPO_FEATURES),)
                or not np.all(agent.observation_space.low == -3)
                or not np.all(agent.observation_space.high == 3)
                or agent.action_space.n != len(ACTIONS)
                or tuple(getattr(agent, "zoro_schema", ())) != PPO_FEATURES):
            raise ValueError("Unexpected PPO schema")
        return agent
    except Exception as exc:
        log.warning("PPO artifact could not be loaded (%s)", type(exc).__name__)
        return None


def build_obs_vector(scalars: dict, lstm_prob: float = 0.5, sentiment_score: float = 0.0) -> np.ndarray:
    """Preserve ten slots and keep the two unavailable historical inputs neutral."""
    obs = np.asarray([scalars.get(name, 0.0) for name in PPO_FEATURES], dtype=np.float32)
    obs[[5, 7]] = 0.0
    return np.clip(np.nan_to_num(obs, nan=0.0), -3, 3)


def _technical_action(scalars):
    rsi = scalars.get("rsi_norm", 0.0) * 50 + 50
    macd = scalars.get("macd_norm", 0.0)
    if rsi < config.RSI_OVERSOLD and macd > 0:
        return "BUY"
    if rsi > config.RSI_OVERBOUGHT and macd < 0:
        return "SELL"
    return "HOLD"



def get_rl_prediction(symbol, scalars, market_source) -> tuple[str, str]:
    fallback = _technical_action(scalars)
    if not config.RL_AGENT_PATH:
        return fallback, "disabled"
    artifact = _artifact()
    if artifact is None:
        return fallback, "artifact_unavailable"
    if not source_allowed(artifact, market_source, config.ALLOW_CROSS_SOURCE_MODELS):
        return fallback, "source_mismatch"
    agent = _load_agent()
    if agent is None:
        return fallback, "artifact_unavailable"
    try:
        action, _ = agent.predict(build_obs_vector(scalars), deterministic=True)
        action_index = np.asarray(action).item()
        if not isinstance(action_index, int) or not 0 <= action_index < len(ACTIONS):
            raise ValueError("Invalid PPO action")
        return ACTIONS[action_index], "active" if artifact.market_source == market_source else "cross_source_experiment"
    except Exception as exc:
        log.warning("PPO inference failed for %s (%s)", symbol, type(exc).__name__)
        return fallback, "inference_failed"


def get_rl_signal(symbol: str, scalars: dict, lstm_prob: float = 0.5,
                  sentiment_score: float = 0.0, *, market_source=None) -> str:
    return get_rl_prediction(symbol, scalars, market_source)[0]
