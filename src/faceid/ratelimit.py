"""Rate limiting for the abuse-sensitive /match endpoint.

A small pluggable interface with two backends, chosen by config (`FACEID_RATELIMIT_BACKEND`):
  - InMemoryRateLimiter : fixed-window per key. Dev default. NOT shared across workers.
  - RedisRateLimiter    : fixed-window via INCR+EXPIRE; holds across workers/replicas. Production.

Keys are the request *principal* (API key / operator) where one exists, else the client IP — so a
single caller can't dodge the limit by rotating source IPs behind a proxy.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Protocol, runtime_checkable

from faceid.config import Settings, get_settings


@runtime_checkable
class RateLimiter(Protocol):
    def allow(self, key: str) -> bool:
        """Return True if a request from `key` is allowed now, False if over the limit."""
        ...


class InMemoryRateLimiter:
    def __init__(self, max_requests: int = 60, window_s: float = 60.0):
        self.max_requests = max_requests
        self.window_s = window_s
        self._hits: dict[str, list[float]] = defaultdict(list)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        window = self._hits[key]
        window[:] = [t for t in window if now - t < self.window_s]
        if len(window) >= self.max_requests:
            return False
        window.append(now)
        return True


class RedisRateLimiter:
    """Fixed-window counter in Redis: INCR the key, set TTL on first hit, block past max."""

    def __init__(self, url: str, max_requests: int = 60, window_s: float = 60.0):
        try:
            import redis  # noqa: F401
        except ImportError as e:  # pragma: no cover - prod-only path
            raise RuntimeError(
                "RedisRateLimiter needs redis: `uv add redis`. Or use the memory backend."
            ) from e
        import redis

        self._r = redis.Redis.from_url(url)
        self.max_requests = max_requests
        self.window_s = int(window_s)

    def allow(self, key: str) -> bool:  # pragma: no cover - exercised only with a live Redis
        rkey = f"faceid:rl:{key}"
        count = self._r.incr(rkey)
        if count == 1:
            self._r.expire(rkey, self.window_s)
        return int(count) <= self.max_requests


def get_rate_limiter(settings: Settings | None = None) -> RateLimiter:
    settings = settings or get_settings()
    backend = settings.ratelimit_backend.lower()
    if backend == "memory":
        return InMemoryRateLimiter(settings.ratelimit_max, settings.ratelimit_window_s)
    if backend == "redis":
        if not settings.redis_url:
            raise ValueError("redis rate-limit backend requires REDIS_URL")
        return RedisRateLimiter(settings.redis_url, settings.ratelimit_max,
                                settings.ratelimit_window_s)
    raise ValueError(f"unknown ratelimit backend {backend!r}; expected 'memory' or 'redis'")
