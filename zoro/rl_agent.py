"""Versioned PPO inference on the historical market-feature schema."""
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np

from .config import config
from .data import PPO_FEATURES

log = logging.getLogger(__name__)
ACTIONS = ("HOLD", "BUY", "SELL")


@lru_cache(maxsize=1)
def _load_agent():
    if not config.RL_AGENT_PATH:
        return None
    path = Path(config.RL_AGENT_PATH)
    if not path.is_file():
        log.info("PPO artifact unavailable")
        return None
    try:
        from stable_baselines3 import PPO
        agent = PPO.load(path, device="cpu")
        if (agent.observation_space.shape != (len(PPO_FEATURES),)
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


def get_rl_signal(symbol: str, scalars: dict, lstm_prob: float = 0.5,
                  sentiment_score: float = 0.0) -> str:
    agent = _load_agent()
    if agent is not None:
        try:
            action, _ = agent.predict(build_obs_vector(scalars), deterministic=True)
            return ACTIONS[int(action)]
        except Exception as exc:
            log.warning("PPO inference failed for %s (%s)", symbol, type(exc).__name__)
    rsi = scalars.get("rsi_norm", 0.0) * 50 + 50
    macd = scalars.get("macd_norm", 0.0)
    if rsi < config.RSI_OVERSOLD and macd > 0:
        return "BUY"
    if rsi > config.RSI_OVERBOUGHT and macd < 0:
        return "SELL"
    return "HOLD"
