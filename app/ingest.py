"""Ingest pipeline: fetch -> LLM structured extraction -> embed -> upsert.

Run as a module:  python -m app.ingest --threads 4 --cap 800
Rebuild embeddings:  python -m app.ingest --reembed
"""

import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import sys
import time
from typing import Any

from openai import AuthenticationError, PermissionDeniedError
from sqlalchemy import text

from app import sources
from app.config import get_settings
from app.db import SessionLocal, init_db
from app.llm import QuotaExhausted, embed_batch, gather_limited, structured_with_meta
from app.schemas import BatchJobExtraction, IndexedJobExtraction, JobExtraction

settings = get_settings()
EXTRACT_BATCH = settings.extract_batch

_PLACEHOLDER_KEYS = {
    "",
    "none",
    "null",
    "changeme",
    "placeholder",
    "todo",
    "tbd",
    "xxx",
    "your-api-key",
    "your_api_key",
    "api-key",
    "api_key",
    "sk-replace-me",
    "sk-your-key",
    "sk-xxx",
    "sk-...",
}

_PLACEHOLDER_SUBSTRINGS = (
    "replace-me",
    "replace_me",
    "your-key",
    "your_key",
    "your-api-key",
    "your_api_key",
    "placeholder",
    "changeme",
    "...",
)

EXTRACT_SYSTEM = """You read one comment from a Hacker News "Who is hiring" thread and turn it into structured data.

Rules:
- Set is_job_posting false for meta commentary, replies, job-seeker posts, or anything without an actual open role.
- Never invent a value. If the posting does not say it, use an empty string or "unknown".
- stack is only technologies the posting actually names. Lowercase. At most 12.
- intern_friendly is true only if interns, new grads or students are explicitly mentioned as welcome.
- summary is two plain sentences on what the person would actually do. No marketing language.
- If a posting lists several roles, describe the most senior engineering role."""

EXTRACT_BATCH_SYSTEM = """You read a numbered batch of comments from Hacker News "Who is hiring" threads and turn each one into structured data.

Rules:
- Return one entry in `results` for every posting in the input, with `index` matching that posting's `index=N` header.
- Set is_job_posting false for meta commentary, replies, job-seeker posts, or anything without an actual open role.
- Never invent a value. If the posting does not say it, use an empty string or "unknown".
- stack is only technologies the posting actually names. Lowercase. At most 12.
- intern_friendly is true only if interns, new grads or students are explicitly mentioned as welcome.
- summary is two plain sentences on what the person would actually do. No marketing language.
- If a posting lists several roles, describe the most senior engineering role."""


def is_placeholder_api_key(key: str | None) -> bool:
    """Return True if an API key is empty or looks like a template placeholder."""
    if not key:
        return True
    cleaned = key.strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    if lower in _PLACEHOLDER_KEYS:
        return True
    if lower.startswith("<") and lower.endswith(">"):
        return True
    if any(sub in lower for sub in _PLACEHOLDER_SUBSTRINGS):
        return True
    if set(lower) <= {"x", "*", "-"}:
        return True
    return False


def require_api_key(key: str | None = None) -> None:
    """Exit with status 1 if OPENAI_API_KEY is empty or a placeholder."""
    effective = settings.openai_api_key if key is None else key
    if is_placeholder_api_key(effective):
        print(
            "OPENAI_API_KEY is empty or a placeholder; set a real API key before running ingest.",
            file=sys.stderr,
        )
        raise SystemExit(1)


@dataclass
class ExtractStats:
    llm_calls: int = 0
    batch_fallbacks: int = 0
    api_model: str | None = None
    failures: dict[str, dict[str, Any]] = field(default_factory=dict)

    def record_failure(self, exc: BaseException, source_id: str | None = None) -> None:
        key = type(exc).__name__
        entry = self.failures.get(key)
        if entry is None:
            msg = str(exc).strip().replace("\n", " ")[:200]
            if source_id:
                msg = f"[{source_id}] {msg}"
            self.failures[key] = {"count": 1, "example": msg}
        else:
            entry["count"] += 1


def compute_content_hash(cleaned_text: str) -> str:
    """Deterministic SHA-256 hex digest of cleaned posting text."""
    return hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()


def should_skip(existing_hash: str | None, new_hash: str) -> bool:
    """Skip extraction and embedding when (source, source_id) exists with the same hash."""
    return existing_hash is not None and existing_hash == new_hash


def compute_expires_at(
    posted_at: datetime | None, ttl_days: int = 60
) -> datetime | None:
    """Compute soft-expiry timestamp from posted_at + ttl_days."""
    if posted_at is None:
        return None
    return posted_at + timedelta(days=ttl_days)


def is_expired(expires_at: datetime | None, now: datetime | None = None) -> bool:
    """Return True if expires_at is present and at or before now."""
    if expires_at is None:
        return False
    if now is None:
        now = datetime.now(timezone.utc)
    if expires_at.tzinfo is None and now.tzinfo is not None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    elif expires_at.tzinfo is not None and now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return expires_at <= now


def embed_doc(e: JobExtraction) -> str:
    """What actually gets embedded.

    Deliberately not the raw posting. Raw text is full of boilerplate about
    funding, perks and application instructions, which drags unrelated postings
    together in vector space. A tight composed document retrieves noticeably
    better and is cheaper to embed.
    """
    parts = [
        e.title,
        e.company,
        f"{e.seniority} level" if e.seniority and e.seniority != "unknown" else "",
        e.work_mode,
        e.location,
        " ".join(e.stack),
        f"visa: {e.visa}" if e.visa and e.visa.lower() != "unknown" else "",
        "intern friendly" if e.intern_friendly else "",
        e.summary,
    ]
    return " | ".join(p for p in parts if p and p != "unknown")


def format_batch_prompt(postings: Sequence[sources.RawPosting]) -> str:
    """Format a batch of postings with explicit 0-based index markers."""
    return "\n\n".join(
        f"=== Posting index={idx} ===\n{p.text[:6000]}"
        for idx, p in enumerate(postings)
    )


def align_batch_extractions(
    items: Sequence[IndexedJobExtraction],
    expected_count: int,
) -> list[IndexedJobExtraction] | None:
    """Validate count and 0..expected_count-1 indexes; return ordered items or None."""
    if len(items) != expected_count:
        return None
    by_index: dict[int, IndexedJobExtraction] = {}
    for item in items:
        if item.index < 0 or item.index >= expected_count or item.index in by_index:
            return None
        by_index[item.index] = item
    if len(by_index) != expected_count:
        return None
    return [by_index[i] for i in range(expected_count)]


async def extract_batch(
    batch: Sequence[sources.RawPosting],
    stats: ExtractStats,
    out: list[tuple[sources.RawPosting, JobExtraction | None]] | None = None,
    *,
    structured_fn: Any = None,
) -> list[tuple[sources.RawPosting, JobExtraction | None]]:
    """Extract one batch, falling back to one-posting-at-a-time on count/index mismatch."""
    results = out if out is not None else []
    if not batch:
        return results

    fn = structured_with_meta if structured_fn is None else structured_fn

    def _on_attempt() -> None:
        stats.llm_calls += 1

    async def _extract_one(p: sources.RawPosting) -> JobExtraction | None:
        try:
            parsed, api_model = await fn(
                model=settings.extract_model,
                system=EXTRACT_SYSTEM,
                user=p.text[:6000],
                schema=JobExtraction,
                on_attempt=_on_attempt,
            )
            if api_model:
                stats.api_model = api_model
            return parsed
        except QuotaExhausted:
            raise
        except Exception as exc:  # noqa: BLE001 - record failure and continue
            stats.record_failure(exc, p.source_id)
            return None

    if len(batch) == 1:
        results.append((batch[0], await _extract_one(batch[0])))
        return results

    aligned: list[IndexedJobExtraction] | None = None
    try:
        parsed_batch, api_model = await fn(
            model=settings.extract_model,
            system=EXTRACT_BATCH_SYSTEM,
            user=format_batch_prompt(batch),
            schema=BatchJobExtraction,
            on_attempt=_on_attempt,
        )
        if api_model:
            stats.api_model = api_model
        aligned = align_batch_extractions(parsed_batch.results, len(batch))
    except QuotaExhausted:
        raise
    except (AuthenticationError, PermissionDeniedError) as exc:
        for p in batch:
            stats.record_failure(exc, p.source_id)
            results.append((p, None))
        return results
    except Exception:  # noqa: BLE001 - fall back to single-posting extraction
        aligned = None

    if aligned is not None:
        for p, item in zip(batch, aligned, strict=True):
            results.append((p, item))
        return results

    stats.batch_fallbacks += 1
    for p in batch:
        results.append((p, await _extract_one(p)))
    return results


async def extract_all(
    postings: list[sources.RawPosting],
    stats: ExtractStats | None = None,
    batch_size: int | None = None,
) -> list[tuple[sources.RawPosting, JobExtraction | None]]:
    if not postings:
        return []
    active_stats = ExtractStats() if stats is None else stats
    size = max(1, settings.extract_batch if batch_size is None else batch_size)
    out: list[tuple[sources.RawPosting, JobExtraction | None]] = []
    for i in range(0, len(postings), size):
        await extract_batch(postings[i : i + size], active_stats, out=out)
    return out


async def embed_all(docs: list[str]) -> list[list[float] | None]:
    """Embed in batches of 96."""
    if not docs:
        return []
    batches = [docs[i : i + 96] for i in range(0, len(docs), 96)]
    results = await gather_limited([embed_batch(b) for b in batches], 4)
    out: list[list[float] | None] = []
    for b, r in zip(batches, results, strict=True):
        if isinstance(r, list):
            out.extend(r)
        else:
            out.extend([None] * len(b))
    return out


UPSERT = text(
    """
    INSERT INTO jobs (source, source_id, posted_at, expires_at, raw_text, content_hash,
                      title, company, location, work_mode, seniority, stack, comp,
                      visa, summary, intern_friendly, is_job_posting, extraction_ok,
                      embed_text, embedding)
    VALUES (:source, :source_id, :posted_at, :expires_at, :raw_text, :content_hash,
            :title, :company, :location, :work_mode, :seniority, :stack, :comp,
            :visa, :summary, :intern_friendly, :is_job_posting, :extraction_ok,
            :embed_text, :embedding)
    ON CONFLICT (source, source_id) DO UPDATE SET
        posted_at = EXCLUDED.posted_at,
        expires_at = EXCLUDED.expires_at,
        raw_text = EXCLUDED.raw_text,
        content_hash = EXCLUDED.content_hash,
        title = EXCLUDED.title,
        company = EXCLUDED.company,
        location = EXCLUDED.location,
        work_mode = EXCLUDED.work_mode,
        seniority = EXCLUDED.seniority,
        stack = EXCLUDED.stack,
        comp = EXCLUDED.comp,
        visa = EXCLUDED.visa,
        summary = EXCLUDED.summary,
        intern_friendly = EXCLUDED.intern_friendly,
        is_job_posting = EXCLUDED.is_job_posting,
        extraction_ok = EXCLUDED.extraction_ok,
        embed_text = EXCLUDED.embed_text,
        embedding = EXCLUDED.embedding
    """
)


def _db_counts(session) -> dict[str, int]:
    row = session.execute(
        text(
            """
            SELECT count(*) FILTER (WHERE is_job_posting) AS total_jobs,
                   count(*) FILTER (
                       WHERE is_job_posting AND (expires_at IS NULL OR expires_at > now())
                   ) AS active,
                   count(*) FILTER (
                       WHERE is_job_posting AND expires_at IS NOT NULL AND expires_at <= now()
                   ) AS expired
            FROM jobs
            """
        )
    ).one()
    return {
        "total_jobs": int(row.total_jobs or 0),
        "active": int(row.active or 0),
        "expired": int(row.expired or 0),
    }


async def _persist_pairs(
    pairs: list[tuple[sources.RawPosting, JobExtraction | None]],
    hashes: dict[str, str],
) -> tuple[int, int, int, int, int]:
    kept = [(p, e) for p, e in pairs if e and e.is_job_posting]
    rejected_pairs = [(p, e) for p, e in pairs if e and not e.is_job_posting]
    failed = sum(1 for _, e in pairs if e is None)

    docs = [embed_doc(e) for _, e in kept]
    vectors = await embed_all(docs)
    embedded = sum(1 for v in vectors if v)

    written = 0
    with SessionLocal() as s:
        for (p, e), doc, vec in zip(kept, docs, vectors, strict=True):
            if vec is None:
                continue
            s.execute(
                UPSERT,
                {
                    "source": "hn",
                    "source_id": p.source_id,
                    "posted_at": p.posted_at,
                    "expires_at": compute_expires_at(
                        p.posted_at, settings.posting_ttl_days
                    ),
                    "raw_text": p.text,
                    "content_hash": hashes[p.source_id],
                    "title": e.title or None,
                    "company": e.company or None,
                    "location": e.location or None,
                    "work_mode": e.work_mode,
                    "seniority": e.seniority,
                    "stack": e.stack[:12],
                    "comp": e.comp or None,
                    "visa": e.visa or None,
                    "summary": e.summary or None,
                    "intern_friendly": e.intern_friendly,
                    "is_job_posting": True,
                    "extraction_ok": True,
                    "embed_text": doc,
                    "embedding": str(vec),
                },
            )
            written += 1

        # Store rejected postings so they are skipped on the next run.
        # Failed extractions (e is None) are NOT stored so they retry.
        for p, e in rejected_pairs:
            s.execute(
                UPSERT,
                {
                    "source": "hn",
                    "source_id": p.source_id,
                    "posted_at": p.posted_at,
                    "expires_at": compute_expires_at(
                        p.posted_at, settings.posting_ttl_days
                    ),
                    "raw_text": p.text,
                    "content_hash": hashes[p.source_id],
                    "title": None,
                    "company": None,
                    "location": None,
                    "work_mode": e.work_mode,
                    "seniority": e.seniority,
                    "stack": [],
                    "comp": None,
                    "visa": None,
                    "summary": None,
                    "intern_friendly": False,
                    "is_job_posting": False,
                    "extraction_ok": True,
                    "embed_text": None,
                    "embedding": None,
                },
            )
            written += 1

        s.commit()

    return written, embedded, len(kept), len(rejected_pairs), failed


def _print_summary(stats: dict[str, Any], extract_stats: ExtractStats) -> None:
    print(stats)
    if extract_stats.failures:
        print("failures by error type:")
        for err_type, info in sorted(extract_stats.failures.items()):
            print(f"  {err_type} (count={info['count']}): {info['example']}")


async def run_reembed() -> dict:
    """Rebuild embeddings from stored embed_text with no LLM calls."""
    t0 = time.time()
    init_db()

    with SessionLocal() as s:
        rows = s.execute(
            text(
                "SELECT id, embed_text FROM jobs "
                "WHERE is_job_posting AND embed_text IS NOT NULL ORDER BY id"
            )
        ).all()

    docs = [r.embed_text for r in rows]
    vectors = await embed_all(docs)

    written = 0
    with SessionLocal() as s:
        for r, vec in zip(rows, vectors, strict=True):
            if vec is None:
                continue
            s.execute(
                text("UPDATE jobs SET embedding = :embedding WHERE id = :id"),
                {"id": r.id, "embedding": str(vec)},
            )
            written += 1
        s.commit()
        counts = _db_counts(s)

    stats = {
        "reembedded": written,
        **counts,
        "seconds": round(time.time() - t0, 1),
    }
    print(stats)
    return stats


async def run(threads: int, cap: int | None) -> dict:
    require_api_key()
    t0 = time.time()
    init_db()

    postings = await sources.collect(threads=threads, cap=cap)
    print(f"fetched {len(postings)} raw postings")

    existing: dict[str, str | None] = {}
    if postings:
        with SessionLocal() as s:
            rows = s.execute(
                text(
                    "SELECT source_id, content_hash FROM jobs "
                    "WHERE source = :source AND source_id = ANY(:ids)"
                ),
                {"source": "hn", "ids": [p.source_id for p in postings]},
            )
            existing = {r.source_id: r.content_hash for r in rows}

    to_extract: list[sources.RawPosting] = []
    hashes: dict[str, str] = {}
    new_count = 0
    changed_count = 0
    unchanged_skipped = 0

    for p in postings:
        h = compute_content_hash(p.text)
        hashes[p.source_id] = h
        if p.source_id not in existing:
            new_count += 1
            to_extract.append(p)
        elif should_skip(existing[p.source_id], h):
            unchanged_skipped += 1
        else:
            changed_count += 1
            to_extract.append(p)

    extract_stats = ExtractStats()
    batch_size = max(1, settings.extract_batch)
    kept_total = 0
    rejected_total = 0
    failed_total = 0
    embedded_total = 0
    written = 0
    quota_exhausted = False

    for i in range(0, len(to_extract), batch_size):
        batch = to_extract[i : i + batch_size]
        batch_pairs: list[tuple[sources.RawPosting, JobExtraction | None]] = []
        try:
            await extract_batch(batch, extract_stats, out=batch_pairs)
        except QuotaExhausted:
            quota_exhausted = True

        if batch_pairs:
            w, emb, k, rej, fail = await _persist_pairs(batch_pairs, hashes)
            written += w
            embedded_total += emb
            kept_total += k
            rejected_total += rej
            failed_total += fail

        if quota_exhausted:
            break

    print(
        f"new={new_count} changed={changed_count} unchanged_skipped={unchanged_skipped} "
        f"extracted ok={kept_total} rejected={rejected_total} failed={failed_total}"
    )
    print(f"embedded {embedded_total}/{kept_total}")

    with SessionLocal() as s:
        counts = _db_counts(s)

    stats = {
        "fetched": len(postings),
        "new": new_count,
        "changed": changed_count,
        "unchanged_skipped": unchanged_skipped,
        "rejected": rejected_total,
        "failed": failed_total,
        "written": written,
        "llm_calls": extract_stats.llm_calls,
        "batch_fallbacks": extract_stats.batch_fallbacks,
        "model": extract_stats.api_model,
        "failures": extract_stats.failures,
        **counts,
        "seconds": round(time.time() - t0, 1),
    }
    _print_summary(stats, extract_stats)
    if quota_exhausted:
        print("quota reached, rerun tomorrow")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4, help="how many monthly threads")
    ap.add_argument("--cap", type=int, default=None, help="stop after N raw postings")
    ap.add_argument(
        "--reembed",
        action="store_true",
        help="rebuild embeddings from stored embed_text without LLM calls",
    )
    a = ap.parse_args()
    if a.reembed:
        asyncio.run(run_reembed())
    else:
        require_api_key()
        asyncio.run(run(a.threads, a.cap))


if __name__ == "__main__":
    main()
