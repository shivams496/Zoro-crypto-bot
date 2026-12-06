"""Identify approved model files and enforce their input provenance."""
from dataclasses import dataclass
from hashlib import file_digest
import hmac
import json
from pathlib import Path


YAHOO_USD = "yahoo-usd"
BINANCE_USDT = "binance-usdt"
LSTM_SCHEMA = "lstm-hourly-v1"
PPO_SCHEMA = "ppo-hourly-v1"
SUFFIXES = {LSTM_SCHEMA: ".keras", PPO_SCHEMA: ".zip"}


@dataclass(frozen=True)
class Artifact:
    path: Path
    market_source: str
    sha256: str


def _digest(path):
    with path.open("rb") as binary:
        return file_digest(binary, "sha256").hexdigest()


def _manifest(path):
    return path.with_suffix(path.suffix + ".json")


def verify_artifact(path: str | Path, schema: str) -> Artifact:
    path = Path(path)
    if path.suffix != SUFFIXES[schema]:
        raise ValueError("Unexpected model file format")
    manifest = json.loads(_manifest(path).read_text())
    if manifest["schema"] != schema or manifest["market_source"] not in (YAHOO_USD, BINANCE_USDT, "unknown"):
        raise ValueError("Unexpected model schema or market source")
    if not hmac.compare_digest(manifest["sha256"], _digest(path)):
        raise ValueError("Model digest mismatch")
    return Artifact(path, manifest["market_source"], manifest["sha256"])


def write_manifest(path: Path, schema: str, market_source: str):
    _manifest(path).write_text(json.dumps({
        "schema": schema, "market_source": market_source, "sha256": _digest(path),
    }, indent=2) + "\n")


def source_allowed(artifact, market_source, allow_cross_source):
    if artifact.market_source == "unknown" or market_source not in (YAHOO_USD, BINANCE_USDT):
        return False
    return artifact.market_source == market_source or allow_cross_source
