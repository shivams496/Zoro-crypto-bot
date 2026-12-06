"""Optional in-process launcher for the same API and paper trader."""
import threading

_STATE_LOCK = threading.Lock()
_STARTED = False


def start_live_system():
    """Start one scanner and API server when embedding in a single process."""
    global _STARTED
    with _STATE_LOCK:
        if _STARTED:
            return
        import uvicorn
        from api import app
        from trader import run_loop
        from .database import init_db

        init_db()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="warning"))
        threading.Thread(target=server.run, daemon=True, name="zoro-api").start()
        threading.Thread(target=run_loop, daemon=True, name="zoro-scanner").start()
        _STARTED = True
