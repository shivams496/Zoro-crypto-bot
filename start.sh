#!/usr/bin/env bash
set -euo pipefail

api_pid=''
trader_pid=''
dashboard_pid=''

cleanup() {
    for pid in "$api_pid" "$trader_pid" "$dashboard_pid"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 0' INT TERM

python -c 'from zoro.database import init_db; init_db()'
# Owner-only, opt-in smoke test. Remove this flag after testing to avoid repeated
# notifications on subsequent container starts. A failed test must not stop ZORO.
if [[ -n "${ZORO_ALERT_TEST:-}" ]]; then
    python -m zoro.alerts "${ZORO_ALERT_TEST}" || echo "[WARN] ZORO startup alert test failed"
fi
uvicorn api:app --host "${ZORO_API_HOST:-127.0.0.1}" --port 8000 &
api_pid=$!
python trader.py &
trader_pid=$!
streamlit run dashboard.py --server.port 7860 --server.address 0.0.0.0 --server.headless true \
    --browser.gatherUsageStats false &
dashboard_pid=$!

# Exit if any service fails so the container supervisor can restart the stack.
wait -n "$api_pid" "$trader_pid" "$dashboard_pid"
