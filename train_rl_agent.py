"""Train and evaluate PPO with chronological folds and an untouched final holdout."""
import argparse
from itertools import cycle
import json
from pathlib import Path

import numpy as np

from gym_env import ZoroCryptoEnv
from zoro.data import PPO_FEATURES
from zoro.artifacts import BINANCE_USDT, YAHOO_USD, PPO_SCHEMA, write_manifest
from zoro.config import config
from zoro.training_data import calendar_splits, describe_partition, load_training_data

WINDOW_SIZE = 500


def portfolio_metrics(equity, trade_returns):
    equity = np.asarray(equity)
    returns = equity[1:] / equity[:-1] - 1
    std = returns.std(ddof=1) if len(returns) > 1 else 0
    return {
        "total_return": float(equity[-1] / equity[0] - 1),
        "max_drawdown": float(np.min(equity / np.maximum.accumulate(equity) - 1)),
        "hourly_sharpe_annualized": float(returns.mean() / std * np.sqrt(365 * 24)) if std > 0 else None,
        "closed_trades": len(trade_returns),
        "win_rate": float(np.mean(np.asarray(trade_returns) > 0)) if len(trade_returns) else None,
    }


def evaluate_on_coin(policy, df, *, slippage_bps=0):
    """Run one deterministic pass over a complete slice using the training execution rules."""
    env = ZoroCryptoEnv(df, window_size=len(df), slippage_bps=slippage_bps)
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _, done, _, _ = env.step(policy(obs))
    return portfolio_metrics(env.equity_curve, env.trade_returns)


def evaluate(model, frames):
    def predict(obs):
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action).item()

    return {
        symbol: {
            "ppo": evaluate_on_coin(predict, df),
            "cash": evaluate_on_coin(lambda obs: 0, df),
            "buy_hold": evaluate_on_coin(lambda obs: 1, df),
        }
        for symbol, df in frames.items()
    }


def fit(frames, steps, seed):
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    if any(len(frame) < 2 for frame in frames.values()):
        raise ValueError("Every PPO training partition needs at least two candles")
    windows = cycle(frames.values())
    env = make_vec_env(lambda: ZoroCryptoEnv(next(windows), window_size=WINDOW_SIZE),
                       n_envs=len(frames), seed=seed)
    try:
        model = PPO("MlpPolicy", env, device="cpu", seed=seed, n_steps=256, batch_size=128,
                    n_epochs=5, ent_coef=0.01, policy_kwargs={"net_arch": {"pi": [128, 64], "vf": [128, 64]}})
        model.learn(total_timesteps=steps)
        model.zoro_schema = PPO_FEATURES
        return model
    finally:
        env.close()


def train(frames, sources, output_dir, steps, fold_steps, seed, market_source="unknown"):
    import torch

    torch.set_num_threads(1)
    early, middle, late, test = calendar_splits(frames, 0.50, 0.65, 0.85)
    dev, _ = calendar_splits(frames, 0.85)
    first_two, _, _ = calendar_splits(frames, 0.65, 0.85)
    if any(len(next(iter(part.values()))) < 2 for part in (early, middle, late, test)):
        raise ValueError("Every PPO split needs at least two candles")
    folds = []
    for learning, validation in ((early, middle), (first_two, late)):
        fold_model = fit(learning, fold_steps, seed)
        folds.append({
            "train": describe_partition(learning), "validation": describe_partition(validation),
            "steps": fold_model.num_timesteps, "metrics": evaluate(fold_model, validation),
        })
    model = fit(dev, steps, seed)
    report = {
        "seed": seed, "requested_steps": steps, "steps": model.num_timesteps,
        "requested_fold_steps": fold_steps, "features": PPO_FEATURES,
        "fee_per_side": config.FEE_RATE,
        "market_source": market_source,
        "source_files": sources, "walk_forward": folds,
        "train": describe_partition(dev), "test": describe_partition(test),
        "test_by_coin": evaluate(model, test),
    }
    artifact = output_dir / "ppo-hourly-v1.zip"
    model.save(artifact)
    write_manifest(artifact, PPO_SCHEMA, market_source)
    (output_dir / "ppo-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory with one hourly OHLCV CSV per coin")
    parser.add_argument("--market-source", choices=(BINANCE_USDT, YAHOO_USD), help="Provider and quote for CSV inputs")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory for this run")
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--fold-steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.fold_steps) < 1:
        parser.error("Step budgets must be positive")
    if args.market_source and args.data_dir is None:
        parser.error("--market-source applies to CSV inputs")
    market_source = (args.market_source or "unknown") if args.data_dir else YAHOO_USD
    frames, sources = load_training_data(args.data_dir, period="360d")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    train(frames, sources, args.output_dir, args.steps, args.fold_steps, args.seed, market_source)


if __name__ == "__main__":
    main()
