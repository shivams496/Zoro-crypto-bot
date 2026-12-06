# Stage-two engineering review

Baseline reviewed was `dd24051` on `main`. The scanner, backend, terminal, offline simulations, and model trainers retain their existing Python stack and database engines.

| Severity | Finding and impact | Resolution or remaining work |
| --- | --- | --- |
| Critical if still active | Prior commits contained a real `.env` according to the removal record. A removed file provides no evidence that the provider credentials were revoked. | Confirm revocation in the issuing services. Repository history and production credentials were left intact. CI rejects common tracked credential-file paths. |
| High | Scanner processes read open positions at startup and deduplicated only equal candle timestamps. A second process or a delayed candle could trade against stale position state. | A database transaction serializes decisions per symbol and checks the latest committed candle and position before writing a signal and fill. An expired candle cannot trigger a late entry or exit. |
| High | The original holdout supplied little evidence for LSTM and adverse results for PPO. Live Yahoo USD inputs could silently activate a model trained on Binance USDT. | Evaluated frozen artifacts on post-training shared dates across the two feeds. Added naïve forecast baselines and next-open simulations with cost sensitivity. The manifests verify bytes and label input provenance. Cross-source scoring requires a separate explicit opt-in. |
| Medium | The API reported one newest signal for all assets, masking individual provider failures and process stoppage. Heavy concurrent explanation requests could tie up workers. | The dashboard and API report separate scanner attempt and candle times per asset. DB readiness is independent of upstream data. Explanation requests use an in-flight limit and expose model source and fallback status. |
| Medium | FinBERT could score undated, duplicated, or old news and its neutral fallback looked like a measured neutral score. SHAP could still run when its associated model score was skipped. | Rank recent, dated headlines across the feeds, de-duplicate titles, and report disabled or unavailable states. SHAP runs only when inference produced a valid LSTM score. |
| Medium | Docker's default SQLite path bypassed its data directory, CI exercised only SQLite, and hosted revision differed from GitHub. | Docker stores default SQLite output under `/app/data`, Compose health checks database readiness, and CI exercises both engines. A build may expose a commit SHA in the API health response. The hosted Space requires a separate authorized release. |
| Medium | The paper ledger observes hourly close prices and cannot reconstruct a realistic fill across gaps. The PPO simulator lacks account state, liquidity and funding costs. | Documented the distinct execution protocols. The current scanner reconciles only when it sees a fresh close and never asserts that a stop filled during downtime. Evaluation stress-tests adverse slippage. |
| Optional | The files from a Yahoo replay may change and the archived slide deck describes an older prototype. | Benchmark reports include input checksums, model digests, windows and costs. The README points to current results and labels the old slide deck as an archive. |

## Operating the scanner

SQLite uses a database write lock and PostgreSQL uses the symbol's row lock. Both engines commit the candle claim, position-dependent trade, and signal together. Fresh observations can move forward only. Repeated or older candles do not run the decision callback. Market data retrieval and model inference occur outside the write transaction. Alerts and the convenience JSON snapshot are best effort after commit. A provider outage, process restart, or alert failure leaves the database authoritative. Treat its fills as an hourly paper ledger with bounded data freshness.

`GET /ready` tests database connectivity. `GET /status` distinguishes missing or inactive assets from provider failure and fresh processing. `GET /explain` exposes candle close time, market source, and model usage. Monitor those fields alongside feed availability. A running API can provide valid stored history during a market-data outage.

## Security and deployment checklist

1. Check the issuing providers' credential inventory and revocation records for previously exposed values. Rotate any active historical credentials through the service owner. Avoid pasting or testing historical values. A history rewrite, if desired, is separately coordinated after revocation and may not remove copies.
2. Build from the exact GitHub commit in a separate environment. Set `ZORO_REVISION` before `docker compose build`, or pass `GIT_REVISION` as a build argument with standalone Docker. Compare the API's reported SHA with the intended release. Back up the database before upgrading a persistent deployment.
3. In staging, verify API liveness, DB readiness, Streamlit health, per-asset scanner timestamps, trades and one explanation. Verify restart retains position state and duplicate prevention. Keep optional models disabled unless the experiment is intentional.
4. After an authorized deployment, verify the hosted revision and runtime separately, then check public health. A healthy Space proves that its currently deployed app is responding. Use the previous image or revision and a tested database backup for rollback.

## Recommended work, in order of practical value

1. Confirm old credential revocation and verify backup restore before the next authorized release.
2. Capture a durable, source-matched Yahoo USD research dataset and expand the test across more periods and seeds. Preserve a final forward holdout for the combined decision engine.
3. Add a paper execution lifecycle for pending orders, adverse gaps and deterministic stop/target collisions. Compare the resulting ledger to next-open benchmarks.
4. Evaluate a position-aware PPO policy only after the deterministic baselines and execution model are established. Track turnover, calibration and drawdown across forward periods.
