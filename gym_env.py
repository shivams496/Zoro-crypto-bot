"""Long-only hourly paper trading with next-open fills and mark-to-market rewards."""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

from zoro.config import config
from zoro.data import PPO_FEATURES, ppo_market_features


class ZoroCryptoEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, df: pd.DataFrame, window_size: int = 500,
                 initial_cash: float = 1000.0, fee_rate: float = config.FEE_RATE,
                 slippage_bps: float = 0.0):
        super().__init__()
        self.window_size = min(window_size, len(df))
        if self.window_size < 2 or not 0 <= fee_rate < 1 or not np.isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("Invalid episode length, cash or fee")
        if not 0 <= slippage_bps < 10000:
            raise ValueError("Slippage must be between 0 and 10000 basis points")
        self.initial_cash = initial_cash
        self.fee_rate = fee_rate
        self.slippage = slippage_bps / 10000
        self.open_prices = df["Open"].to_numpy(dtype=float)
        self.close_prices = df["Close"].to_numpy(dtype=float)
        self.observations = ppo_market_features(df).to_numpy()
        prices = np.array([self.open_prices, self.close_prices])
        if not np.isfinite(prices).all() or (prices <= 0).any() or not np.isfinite(self.observations).all():
            raise ValueError("Environment requires finite indicators and positive prices")

        self.observation_space = spaces.Box(-3, 3, shape=(len(PPO_FEATURES),), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        max_start = len(self.observations) - self.window_size
        self.start_step = int(self.np_random.integers(0, max_start + 1))
        self.current_step = self.start_step
        self.end_step = self.start_step + self.window_size - 1
        self.cash = self.initial_cash
        self.position = 0.0
        self.entry_cash = 0.0
        self.trade_returns = []
        self.equity_curve = [self.initial_cash]
        return self.observations[self.current_step].copy(), {}

    def _sell(self, price):
        self.cash = self.position * price * (1 - self.slippage) * (1 - self.fee_rate)
        self.trade_returns.append(self.cash / self.entry_cash - 1)
        self.position = 0.0

    def step(self, action):
        if self.current_step >= self.end_step:
            raise RuntimeError("Reset the environment before starting another episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        self.current_step += 1
        fill_price = self.open_prices[self.current_step]
        mark_price = self.close_prices[self.current_step]
        if action == 1 and self.position == 0:
            self.entry_cash = self.cash
            self.position = self.cash * (1 - self.fee_rate) / (fill_price * (1 + self.slippage))
            self.cash = 0.0
        elif action == 2 and self.position > 0:
            self._sell(fill_price)

        terminated = self.current_step == self.end_step
        if terminated and self.position > 0:
            self._sell(mark_price)
        equity = self.cash + self.position * mark_price
        reward = float(np.log(equity / self.equity_curve[-1]))
        self.equity_curve.append(equity)
        return self.observations[self.current_step].copy(), reward, terminated, False, {"equity": equity}
