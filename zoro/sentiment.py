"""Cached financial-news sentiment using FinBERT on CPU."""
from __future__ import annotations

import logging
import time
from threading import Lock

import requests

from .config import config

# ── Module-level cache ────────────────────────────────────────────────────────
log = logging.getLogger(__name__)
_classifier = None
_last_score: float = 0.0
_last_fetch: float = 0.0    # unix timestamp of last fetch
_LOCK = Lock()
_CACHE_TTL  = 300           # re-fetch headlines every 5 minutes


# ── RSS feeds (crypto-focused, no auth required) ──────────────────────────────
_FEEDS = [
    "https://feeds.feedburner.com/CoinDesk",
    "https://cointelegraph.com/rss",
    "https://cryptonews.com/news/feed/",
]


def _load_classifier():
    global _classifier
    if _classifier is None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            checkpoint = "ProsusAI/finbert"
            revision = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, trust_remote_code=False)
            model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint, revision=revision, use_safetensors=True, trust_remote_code=False,
            ).eval()
            _classifier = tokenizer, model
        except Exception as exc:
            log.warning("FinBERT load failed (%s)", type(exc).__name__)
    return _classifier


def _fetch_headlines(n: int = 8) -> list[str]:
    """Fetch latest crypto headlines from RSS feeds."""
    headlines = []
    for url in _FEEDS:
        try:
            import feedparser
            with requests.get(url, timeout=(3, 5), stream=True) as response:
                response.raise_for_status()
                feed = feedparser.parse(response.raw.read(524_288, decode_content=True))
            for entry in feed.entries[:n]:
                title = entry.get("title")
                if title and title not in headlines:
                    headlines.append(title)
        except Exception:
            continue

        if len(headlines) >= n:
            break

    return headlines[:n]


def _finbert_score(headlines: list[str]) -> float:
    classifier = _load_classifier() if headlines else None
    if classifier is None:
        return 0.0
    try:
        import torch

        tokenizer, model = classifier
        tokens = tokenizer(headlines, return_tensors="pt", padding=True, truncation=True, max_length=512)
        labels = {label.lower(): index for index, label in model.config.id2label.items()}
        with torch.inference_mode():
            probabilities = model(**tokens).logits.softmax(dim=-1)
        score = (probabilities[:, labels["positive"]] - probabilities[:, labels["negative"]]).mean()
        return float(score) if score.isfinite() else 0.0
    except Exception as exc:
        log.warning("FinBERT inference failed (%s)", type(exc).__name__)
        return 0.0


def get_sentiment_score(force_refresh: bool = False) -> float:
    """Fetch and score headlines at most once per cache interval per process."""
    global _last_score, _last_fetch
    if not config.FINBERT_ENABLED:
        return 0.0
    with _LOCK:
        now = time.monotonic()
        if not force_refresh and _last_fetch and now - _last_fetch < _CACHE_TTL:
            return _last_score
        headlines = _fetch_headlines()
        _last_score = _finbert_score(headlines) if headlines else 0.0
        _last_fetch = time.monotonic()
        return _last_score
