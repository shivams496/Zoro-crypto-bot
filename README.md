---
title: Zoro Crypto Bot
sdk: docker
app_port: 7860
---

# ZORO Crypto Bot

ZORO is a paper-trading and model-evaluation project for BTC, ETH, SOL, BNB and ADA. It uses closed hourly candles from Yahoo Finance to score technical signals and simulate positions, stores fills in SQLite or PostgreSQL, and serves them through FastAPI and a Streamlit dashboard. The scanner never submits exchange orders.

The dark dashboard pairs an interactive hourly chart with a five-asset watchlist. Pick a coin, switch between line and candle views, or use the arrow keys on the chart to inspect closes in UTC. The chart shows up to two weeks of candles. The watchlist compares one-hour or 24-hour changes independently of the main chart. A dash indicates missing data. The Overview tab also includes a scanner summary, recent paper fills and an expandable data table. The artwork and chart code ship with the app. A four-second, locally rendered opening plays once per page load while quotes are requested. Use Skip intro or Escape to go straight to the dashboard. Replay intro is in the banner. The opening stays off when the system requests reduced motion, and ordinary Streamlit reruns do not restart it.

For a dashboard-only session, use `streamlit run dashboard.py` after installing the base requirements. This reads market data and any available API or snapshot records without starting the paper scanner.

The seven-gate signal engine combines RSI, SMA trend, MACD histogram, Bollinger Bands, an optional LSTM score, optional FinBERT sentiment and a PPO action or technical fallback. The 0–100 confidence score is a rule-based score. The explanation endpoint reports each gate's signed point contribution. Optional SHAP output describes the LSTM score in a separate field.

## Run locally

Use Python 3.12. The base install runs the scanner, API, dashboard and historical RSI simulation without downloading model weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash start.sh
```

Open [Streamlit](http://localhost:7860) or [FastAPI docs](http://localhost:8000/docs). The scanner checks each asset every minute and commits at most one decision per closed candle. It skips expired candles after outages and reconciles the current open position at the next fresh observed close. SQLite stores signals, closed fills and open-position history in `zoro_live.db`. Telegram and email delivery are optional and use variables documented in [`.env.example`](.env.example). Keep real credentials in your local `.env` or secret manager. Never commit them.

### Hosted alerts (Hugging Face Spaces)

Gmail SMTP uses port 465, which is not available under the Spaces networking policy.
Use an HTTPS email provider instead. For personal testing, create a free Resend
account using the same email as `GMAIL_ADDRESS`, create a sending-only API key,
and add it as the private `RESEND_API_KEY` Space secret. ZORO automatically selects
Resend when the key is present; `ZORO_EMAIL_PROVIDER=resend` can also select it explicitly.
The default sender is the Resend testing address, restricted to the email associated
with the account. For regular production sending, set `ZORO_EMAIL_FROM` to an address
on a verified sending domain. No Gmail app password is needed for Resend.

- Set `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, `GMAIL_ADDRESS`, and `RESEND_API_KEY`
  as **private** secrets, not public variables.
- Set the temporary variable `ZORO_ALERT_TEST=both` to send one clearly labeled
  test notification per channel on container startup. Remove it after receiving the
  tests; otherwise restarts will repeat the test. The test does not create any trades.
- For local diagnostics, run `python -m zoro.alerts both` with private environment
  configuration. A successful test records provider acceptance, not inbox delivery.
  No public HTTP or dashboard endpoint can trigger this diagnostic.
- Entry and close alerts are sent after a committed paper fill. Delivery is best-effort;
  failed requests are logged without credentials, response bodies or recipient addresses.
  The app does not retry ambiguous sends or send alerts for every scanned candle.
- Free Spaces may sleep when idle, so notifications are not guaranteed 24/7.


For PostgreSQL, set `POSTGRES_PASSWORD` in the shell or local `.env` and run `docker compose up --build`. Compose publishes the API and dashboard on loopback and keeps PostgreSQL on its private network. It uses named volumes for the DB and the JSON snapshot. When reusing an existing database volume, supply its existing password. The base Docker image runs the same three processes as the local launcher.

| API route | Response |
| --- | --- |
| `GET /` | API liveness and configured release revision |
| `GET /ready` | Database readiness |
| `GET /signal?symbol=BTC-USD` | Latest stored snapshots, optionally filtered by asset |
| `GET /trades?limit=50` | Recent paper fills, newest first |
| `GET /status` | Per-asset scanner heartbeat, last processed candle, and persisted open-position count |
| `GET /backtest` | Realized paper P&L from the database |
| `GET /explain?symbol=BTC-USD` | Signal and gate explanation, cached for up to 60 seconds |

Run `python backtest_runner.py` for the historical RSI and buy-and-hold simulations. They make decisions using closed bars, execute at the next hourly open, charge 0.1% per side, and liquidate at the final close. The running paper scanner simulates entries and stops at observed closes. This is an observed-close paper ledger with a fee assumption. It has no intrabar stop simulation or execution recovery during downtime. The historical model evaluation uses a different execution protocol.

## Security and deployment

- The public Space is a paper-trading demo. Keep credentials in private Space
  secrets and the FastAPI service on loopback. No public action sends alerts,
  writes trades, or changes credentials.
- Expensive explanation and historical simulation requests share bounded
  per-process market caches across browser sessions. One cache miss runs at a
  time with a five-second cooldown; explanation responses return HTTP 429 with
  a retry interval when busy. This mitigates repeated expensive requests, but
  does not replace hosting-layer request limits or protect against all denial of
  service.
- CI checks tracked credential-file names, common token patterns and known
  vulnerabilities in resolved core Python dependencies. The pattern check
  reports only paths, rule names and line numbers, and does not inspect the
  entire history or binary model archives.
- Revoke any exposed keys at their issuer; deleting a tracked file alone does
  not revoke credentials. If you use a previously exposed PostgreSQL password
  for an active database, rotate the database role password and update private
  connection settings together. The default hosted SQLite configuration does
  not use a PostgreSQL password.
- Enable GitHub secret scanning and push protection, and use scoped access keys
  (for Resend, a sending-only key). An unused Gmail app password can be revoked
  once Resend delivery is verified and no other application needs it.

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

Both artifacts are experimental and disabled by default. This original evaluation covers one seed and one market period. The later benchmark below evaluates the same frozen artifacts on a distinct period. Neither experiment estimates the combined scanner’s profitability. The [archived presentation](docs/archive/ZORO_Presentation.pptx) describes an earlier prototype and contains superseded results.

## Later cross-feed benchmark

The frozen 2025 models were evaluated on the longest shared, uninterrupted hourly segment in April–June 2026. The shared candle opens run from May 8 at 03:00 UTC through June 30 at 23:00 UTC. All five assets share those dates across Binance spot USDT and Yahoo Finance USD. The runner discards warm-up bars, uses no imputation across gaps, and records the dataset and artifact hashes.

| Metric | Binance USDT | Yahoo Finance USD |
| --- | ---: | ---: |
| LSTM four-hour accuracy | 51.24% | 51.41% |
| Training-majority baseline | 54.33% | 54.33% |
| Trailing four-hour direction baseline | 47.25% | 47.23% |
| LSTM Brier score | 0.2576 | 0.2592 |
| Constant-0.5 Brier score | 0.2500 | 0.2500 |
| PPO mean per-asset net return at 5 bps slippage per side | −28.30% | −28.57% |
| Buy-and-hold mean per-asset net return at 5 bps | −28.53% | −28.61% |
| Cash return | 0.00% | 0.00% |

The trading simulations compare cash, buy-and-hold, an RSI rule, the LSTM trading a fixed 0.5 threshold, and PPO. All use next-open fills, 10 bps fees per side, adverse slippage of 0, 5, or 15 bps per side, and final-close liquidation. At 15 bps, PPO also trails buy-and-hold on the mean per-asset return on both feeds. All percentages refer to separate single-asset simulations. These feeds are highly correlated and represent one market window. LSTM examples overlap, PPO has no position information in its observation, and the simulator omits intrabar order execution, liquidity limits, and short borrowing. [Full benchmark](models/stage-two-evaluation.json)

## Reproduce the experiments

On Linux x86-64, install the CPU-only PyTorch wheel before the rest of the model dependencies.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip install -r requirements-models.txt
python scripts/download_evaluation_data.py data/binance-2025-h1
TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=2 \
  python retrain_lstm.py --data-dir data/binance-2025-h1 --market-source binance-usdt --epochs 12 --output-dir runs/lstm
python train_rl_agent.py --data-dir data/binance-2025-h1 --market-source binance-usdt --steps 100000 --fold-steps 30000 --output-dir runs/ppo
```

The trainers write new output directories with a model, report, and SHA-256 manifest that also records the feature schema and market source. A digest detects accidental replacement when the manifest is trusted. Use model artifacts and manifests from trusted releases, especially PPO archives, which can contain serialized Python data. Retraining from CSVs requires a known `--market-source` before the artifact can contribute to live inference.

To opt in, set `ZORO_LSTM_MODEL` and/or `ZORO_PPO_MODEL` to the matching artifacts in `models/`. The bundled Binance artifacts fall back to neutral LSTM and the technical PPO substitute on Yahoo USD unless `ZORO_ALLOW_CROSS_SOURCE_MODELS=1` is set. Restart after installing or changing an artifact. For Compose, set `INSTALL_MODELS=1` before building. `ZORO_FINBERT=1` enables the pinned FinBERT model and fresh, dated RSS headlines. Optional SHAP output requires `shap==0.49.1` and `ZORO_SHAP=1` in the local Python environment. The explanation response reports which input and fallback each model used.

To reproduce the later benchmark, download both snapshots and evaluate the published artifacts. Yahoo may revise its historical bars or limit access to older intraday dates. Compare the resulting hashes to the report before comparing exact metrics.

```bash
mkdir -p runs
python scripts/download_evaluation_data.py data/binance-2026-q2 \
  --start-month 2026-04 --end-month 2026-06
python scripts/download_evaluation_data.py data/yahoo-2026-q2 \
  --market-source yahoo-usd --start-month 2026-04 --end-month 2026-06
TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 \
  python -m scripts.evaluate_frozen_models --binance-dir data/binance-2026-q2 \
  --yahoo-dir data/yahoo-2026-q2 --output runs/stage-two-evaluation.json
```

The benchmark requires a new report path.

## Tests and deployment

```bash
python -m pip install -r requirements.txt httpx2==2.18.0
python -m unittest discover -s tests -v
```

The regression suite covers feature parity, execution costs, stale-candle handling, concurrent scanner transactions, restart, API readiness, and dashboard rendering. CI runs against SQLite and an isolated PostgreSQL service. To run PostgreSQL cases locally, point `ZORO_TEST_POSTGRES_URL` at a disposable database with schema creation privileges.

The [Hugging Face Space](https://huggingface.co/spaces/shivams496/Zoro-crypto-bot) is a separately hosted demo. Its deployed revision can differ from GitHub. The corrected model metrics above are local offline results.

See the [engineering review and deployment checklist](docs/engineering-review.md) for findings, operating limits, and the release verification procedure.
