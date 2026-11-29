"""Thin wrapper over an OpenAI compatible endpoint and local embeddings.

LLM structured calls go through OpenAI so the provider can be swapped with two
env vars. Embeddings run locally via sentence-transformers (loaded once, reused).
"""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar
from weakref import WeakKeyDictionary

import httpx
from openai import APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel

from app.config import get_settings

settings = get_settings()

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_ATTEMPTS = 5
QUOTA_429_LIMIT = 5
_embedder = None


class QuotaExhausted(Exception):
    """Raised after 5 consecutive HTTP 429 responses from the LLM endpoint."""


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def load_embedder():
    """Load the sentence-transformer embedding model once."""
    return _get_embedder()


_client = AsyncOpenAI(
    api_key=settings.openai_api_key,
    base_url=settings.openai_base_url,
    timeout=30.0,
    max_retries=0,  # explicit retry policy below
)

T = TypeVar("T", bound=BaseModel)


class RateLimiter:
    """Per-model spacing rate limiter using a monotonic clock."""

    def __init__(
        self,
        rpm: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.rpm = settings.llm_rpm if rpm is None else rpm
        self._clock = clock
        self._sleep = sleeper
        self._next_allowed: dict[str, float] = {}
        self._locks_by_loop: WeakKeyDictionary[
            asyncio.AbstractEventLoop, dict[str, asyncio.Lock]
        ] = WeakKeyDictionary()
        self.consecutive_429: dict[str, int] = {}

    def _lock_for(self, model: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        per_model = self._locks_by_loop.get(loop)
        if per_model is None:
            per_model = {}
            self._locks_by_loop[loop] = per_model
        lock = per_model.get(model)
        if lock is None:
            lock = asyncio.Lock()
            per_model[model] = lock
        return lock

    async def acquire(self, model: str) -> float:
        """Wait if needed so calls for `model` are spaced by 60 / rpm seconds."""
        if self.rpm <= 0:
            return 0.0
        interval = 60.0 / self.rpm
        async with self._lock_for(model):
            now = self._clock()
            next_at = self._next_allowed.get(model)
            slept = 0.0
            if next_at is not None and now < next_at:
                wait = next_at - now
                await self._sleep(wait)
                slept = wait
                now = self._clock()
            self._next_allowed[model] = now + interval
            return slept

    def record_success(self, model: str) -> None:
        self.consecutive_429[model] = 0

    def record_non_429_error(self, model: str) -> None:
        self.consecutive_429[model] = 0

    def record_429(self, model: str) -> int:
        count = self.consecutive_429.get(model, 0) + 1
        self.consecutive_429[model] = count
        return count


_rate_limiter = RateLimiter()


def _status_code(exc: BaseException) -> int | None:
    if isinstance(exc, APIStatusError):
        return exc.status_code
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _is_retryable(exc: BaseException) -> bool:
    """Retry only on HTTP 429 and 5xx; never on timeouts or 400/401/403."""
    if isinstance(exc, (APITimeoutError, TimeoutError, httpx.TimeoutException)):
        return False
    code = _status_code(exc)
    if code is None:
        return False
    return code == 429 or 500 <= code < 600


def _backoff_seconds(attempt: int) -> float:
    base = min(20.0, float(2 ** (attempt - 1)))
    return base + random.uniform(0.0, 0.5)


def _encode_sync(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = _get_embedder()
    vecs = model.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vecs]


def embed_one(text: str) -> list[float]:
    """Embed a search query (with the BGE retrieval prefix)."""
    return _encode_sync([BGE_QUERY_PREFIX + text[:8000]])[0]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of documents (no query prefix)."""
    if not texts:
        return []
    return _encode_sync([t[:8000] for t in texts])


async def structured_with_meta(
    model: str,
    system: str,
    user: str,
    schema: type[T],
    temperature: float = 0.0,
    *,
    client: Any = None,
    limiter: RateLimiter | None = None,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_attempt: Callable[[], None] | None = None,
    timeout: float | None = None,
    reasoning_effort: str | None = None,
) -> tuple[T, str | None]:
    """Force the model into a Pydantic shape and return `(parsed, api_model)`."""
    active_client = _client if client is None else client
    active_limiter = _rate_limiter if limiter is None else limiter

    for attempt in range(1, MAX_ATTEMPTS + 1):
        await active_limiter.acquire(model)
        if on_attempt is not None:
            on_attempt()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": schema,
            }
            if timeout is not None:
                kwargs["timeout"] = timeout
            if reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            resp = await active_client.beta.chat.completions.parse(**kwargs)
        except Exception as exc:  # noqa: BLE001 - explicit retry classification
            code = _status_code(exc)
            if code == 429:
                if active_limiter.record_429(model) >= QUOTA_429_LIMIT:
                    raise QuotaExhausted(
                        f"5 consecutive 429 responses for model {model}"
                    ) from exc
            else:
                active_limiter.record_non_429_error(model)

            if not _is_retryable(exc) or attempt >= MAX_ATTEMPTS:
                raise
            await sleeper(_backoff_seconds(attempt))
            continue

        active_limiter.record_success(model)
        parsed = resp.choices[0].message.parsed
        if parsed is None:
            raise ValueError("model returned no parsable content")
        return parsed, getattr(resp, "model", None)

    raise RuntimeError("unreachable")


async def structured(
    model: str,
    system: str,
    user: str,
    schema: type[T],
    temperature: float = 0.0,
    *,
    client: Any = None,
    limiter: RateLimiter | None = None,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_attempt: Callable[[], None] | None = None,
    timeout: float | None = None,
    reasoning_effort: str | None = None,
) -> T:
    """Force the model into a Pydantic shape. Raises if it cannot comply."""
    parsed, _ = await structured_with_meta(
        model=model,
        system=system,
        user=user,
        schema=schema,
        temperature=temperature,
        client=client,
        limiter=limiter,
        sleeper=sleeper,
        on_attempt=on_attempt,
        timeout=timeout,
        reasoning_effort=reasoning_effort,
    )
    return parsed


async def gather_limited(coros, limit: int):
    """Run coroutines with a ceiling on concurrency.

    Returns results in input order. Exceptions come back as values rather than
    cancelling the whole batch, so one bad posting cannot kill an ingest run.
    """
    sem = asyncio.Semaphore(limit)

    async def _run(c):
        async with sem:
            try:
                return await c
            except Exception as exc:  # noqa: BLE001 - deliberate, see docstring
                return exc

    return await asyncio.gather(*[_run(c) for c in coros])
