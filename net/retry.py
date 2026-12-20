"""HTTP retry policy and token-bucket rate limiting.

Delivery loop:
honour ``Retry-After`` on 429, back off exponentially on 5xx / transport errors, give up
immediately on other 4xx, and never let a slow provider stall the caller forever.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    attempts: int = 4
    base_delay_s: float = 0.25
    max_delay_s: float = 8.0
    max_retry_after_s: float = 30.0

    def backoff(self, attempt: int) -> float:
        """Exponential backoff with full jitter for retry number ``attempt`` (1-based)."""
        ceiling = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        return random.uniform(0.5 * ceiling, ceiling)


FAST_POLICY = RetryPolicy(attempts=2, base_delay_s=0.05, max_delay_s=0.3, max_retry_after_s=1.0)
DEFAULT_POLICY = RetryPolicy()


class TokenBucket:
    """Async token bucket: ``rate`` tokens per second, bursts up to ``capacity``."""

    def __init__(self, rate: float, capacity: float | None = None) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.rate = rate
        self.capacity = capacity if capacity is not None else max(1.0, rate)
        self._tokens = self.capacity
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        self._tokens = min(self.capacity, self._tokens + (now - self._updated) * self.rate)
        self._updated = now

    async def acquire(self, tokens: float = 1.0) -> None:
        async with self._lock:
            while True:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                await asyncio.sleep((tokens - self._tokens) / self.rate)

    def penalize(self, seconds: float) -> None:
        """After a 429, drain the bucket so every caller backs off together."""
        self._refill()
        self._tokens = min(self._tokens, -seconds * self.rate)


def retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError):
                return None
    reset = response.headers.get("X-RateLimit-Reset-After") or response.headers.get("x-ratelimit-reset")
    if reset:
        try:
            seconds = float(reset)
            return seconds if seconds < 3_600 else max(0.0, seconds - time.time())
        except ValueError:
            return None
    return None


class RetriesExhausted(RuntimeError):
    def __init__(self, message: str, last_response: httpx.Response | None = None) -> None:
        super().__init__(message)
        self.last_response = last_response


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    policy: RetryPolicy = DEFAULT_POLICY,
    bucket: TokenBucket | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """Send a request, retrying 429 / 5xx / transport errors per ``policy``.

    Returns the first non-retryable response (including other 4xx, which callers inspect).
    Raises :class:`RetriesExhausted` when every attempt failed.
    """
    last: httpx.Response | None = None
    last_error: Exception | None = None
    for attempt in range(1, policy.attempts + 1):
        if bucket is not None:
            await bucket.acquire()
        try:
            response = await client.request(method, url, **kwargs)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last_error = exc
            if attempt < policy.attempts:
                await asyncio.sleep(policy.backoff(attempt))
            continue
        if response.status_code == 429:
            last = response
            wait = retry_after_seconds(response)
            delay = min(policy.max_retry_after_s, wait if wait is not None else policy.backoff(attempt))
            if bucket is not None:
                bucket.penalize(delay)
            if attempt < policy.attempts:
                await asyncio.sleep(delay)
            continue
        if response.status_code >= 500:
            last = response
            if attempt < policy.attempts:
                await asyncio.sleep(policy.backoff(attempt))
            continue
        return response
    detail = f"HTTP {last.status_code}" if last is not None else repr(last_error)
    raise RetriesExhausted(f"{method} {url.split('?')[0]} failed after {policy.attempts} attempts ({detail})", last)
