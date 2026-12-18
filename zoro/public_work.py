"""Bound resource use for expensive operations shared by public dashboard sessions."""

from math import ceil
from threading import Lock
from time import monotonic


class WorkBusy(RuntimeError):
    def __init__(self, retry_after: int):
        super().__init__("Market analysis temporarily busy")
        self.retry_after = retry_after


class MarketWork:
    """Cache a finite set of markets; allow one job and a pause between cache misses.

    This is shared per process, not per browser session. A failed computation
    still incurs the cooldown. Results of unavailable data use a shorter TTL.
    """

    def __init__(self, markets, *, ttl, failure_ttl, cooldown, clock=monotonic):
        self.markets = frozenset(markets)
        self.ttl = ttl
        self.failure_ttl = failure_ttl
        self.cooldown = cooldown
        self._clock = clock
        self._lock = Lock()
        self._cached = {}
        self._next_allowed = float("-inf")

    def get(self, market, compute):
        if market not in self.markets:
            raise ValueError("Unknown market")
        if not self._lock.acquire(blocking=False):
            raise WorkBusy(max(1, ceil(self.cooldown)))
        try:
            now = self._clock()
            cached = self._cached.get(market)
            if cached is not None and now < cached[0]:
                return cached[1]
            if now < self._next_allowed:
                raise WorkBusy(max(1, ceil(self._next_allowed - now)))
            try:
                value = compute()
                expiry = self._clock() + (self.failure_ttl if value is None else self.ttl)
                self._cached[market] = (expiry, value)
                return value
            finally:
                self._next_allowed = self._clock() + self.cooldown
        finally:
            self._lock.release()
