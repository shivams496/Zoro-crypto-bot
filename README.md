---
title: Zoro Crypto Bot
sdk: docker
app_port: 7860
---

# ZORO Crypto Bot

ZORO is a paper-trading and model-evaluation project for BTC, ETH, SOL, BNB and ADA. It uses closed hourly candles from Yahoo Finance to score technical signals and simulate positions, stores fills in SQLite or PostgreSQL, and serves them through FastAPI and a Streamlit dashboard. The scanner never submits exchange orders.

The seven-gate signal engine combines RSI, SMA trend, MACD histogram, Bollinger Bands, an optional LSTM score, optional FinBERT sentiment and a PPO action or technical fallback. The 0–100 confidence score is a rule-based score. The explanation endpoint reports each gate's signed point contribution. Optional SHAP output describes the LSTM score in a separate field.

## Run locally

Use Python 3.12. The base install runs the scanner, API, dashboard and historical RSI simulation without downloading model weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash start.sh
```

Open [Streamlit](http://localhost:7860) or [FastAPI docs](http://localhost:8000/docs). The scanner runs once per closed candle per asset. SQLite stores signals, closed fills and open-position history in `zoro_live.db`. Telegram and email delivery are optional and use variables documented in [`.env.example`](.env.example). Keep real credentials in your local `.env` or secret manager. Never commit them.

For PostgreSQL, set `POSTGRES_PASSWORD` in the shell or local `.env` and run `docker compose up --build`. Compose publishes the API and dashboard on loopback and keeps PostgreSQL on its private network. It uses named volumes for the DB and the JSON snapshot. When reusing an existing database volume, supply its existing password. The base Docker image runs the same three processes as the local launcher.

| API route | Response |
| --- | --- |
| `GET /` | API health |
| `GET /signal?symbol=BTC-USD` | Latest stored snapshots, optionally filtered by asset |
| `GET /trades?limit=50` | Recent paper fills, newest first |
| `GET /status` | Recent data status and persisted open-position count |
| `GET /backtest` | Realized paper P&L from the database |
| `GET /explain?symbol=BTC-USD` | Fresh signal and gate explanation |

Run `python backtest_runner.py` for the historical RSI and buy-and-hold simulations. They make decisions using closed bars, execute at the next hourly open, charge 0.1% per side, and liquidate at the final close. The running paper scanner simulates entries and stops at observed closes. Those fills, and any older database entries, are separate from historical model evaluation.

## Verified model experiments

The published artifacts were trained on CPU with seed 42 using Binance public spot **USDT-pair** hourly candles from January through June 2025. Files use the application's `*-USD` symbol labels. Live inference uses Yahoo Finance USD pairs, so the archive results do not establish live performance. The shared final holdout spans June 4 through June 30 (UTC) and contains 645 hourly candles per asset.

| LSTM holdout statistic | Result |
| --- | ---: |
| Four-hour directional accuracy | 51.17% |
| Balanced accuracy | 51.11% |
| Training-majority baseline accuracy | 50.38% |
| Labeled sequences across five assets | 2,910 |

The LSTM trains on the first 70% of the shared calendar, selects an epoch on the next 15% and evaluates on the last 15%. Scaling is fitted on training rows and embedded in the model file. The 60-hour input and its four-hour label stay within one asset and one partition. Neighboring sequences overlap, so the small baseline margin does not establish a stable predictive edge. [LSTM report](models/lstm-report.json)

| Asset | PPO net return | Buy-and-hold net return | PPO closed trades |
| --- | ---: | ---: | ---: |
| ETH | −6.14% | −5.61% | 7 |
| BTC | −2.90% | +1.34% | 8 |
| SOL | −9.05% | −1.32% | 6 |
| BNB | −6.14% | −1.92% | 5 |
| ADA | −18.49% | −17.92% | 5 |

PPO used 101,120 final training steps and two expanding-window validation fits confined to the first 85% of the data. The final policy, cash and buy-and-hold each ran one pass over every asset's untouched holdout. Cash returned 0% on all five. The simulator is long-only, fills at the next open, includes 0.1% fees on both sides and rewards hourly changes in log equity. Reported Sharpe uses regular hourly equity returns. Slippage, liquidity, and shorting costs are outside this simulator. The PPO policy uses neutral sentiment and LSTM slots in both training and inference. [PPO report](models/ppo-report.json)

Both artifacts are experimental and disabled by default. The evaluation covers one six-month market period, one seed, and individual models. It does not validate profitability of the combined seven-gate scanner. The [archived presentation](docs/archive/ZORO_Presentation.pptx) describes an earlier prototype and contains superseded results.

## Reproduce the experiments

On Linux x86-64, install the CPU-only PyTorch wheel before the rest of the model dependencies.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip install -r requirements-models.txt
python scripts/download_evaluation_data.py data/binance-2025-h1
TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=2 \
  python retrain_lstm.py --data-dir data/binance-2025-h1 --epochs 12 --output-dir runs/lstm
python train_rl_agent.py --data-dir data/binance-2025-h1 --steps 100000 --fold-steps 30000 --output-dir runs/ppo
```

The downloader validates the Binance archive checksums, and each report records the resulting CSV hashes. The trainers require new output directories, so retraining does not replace the published artifacts. To try inference, set `ZORO_LSTM_MODEL` and `ZORO_PPO_MODEL` to the matching files in `models/` and restart the local stack. Use trusted artifacts only. To run the models in Compose, set `INSTALL_MODELS=1` before building. Enable FinBERT with `ZORO_FINBERT=1`; first use downloads the model. SHAP attribution is optional and requires `shap==0.49.1` plus `ZORO_SHAP=1` in the local Python environment.

## Tests and deployment

```bash
python -m pip install -r requirements.txt httpx2==2.18.0
python -m unittest discover -s tests -v
```

The regression suite exercises feature parity, split and label boundaries, next-open fills, fee accounting, scanner restart, API responses and dashboard rendering. The model reports and artifacts can be validated independently of market-data network access.

The [Hugging Face Space](https://huggingface.co/spaces/shivams496/Zoro-crypto-bot) is a separately hosted demo. Its deployed revision can differ from GitHub. The corrected model metrics above are local offline results.
