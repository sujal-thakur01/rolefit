"""Retrieval evaluation with listwise pooled LLM judging.

Method, and why it is this one:

1. Pool.   For each query, take the top 10 from every arm and union them.
           Arms are therefore judged on the same candidate set and no arm is
           penalised for surfacing a document the others never showed a judge.
2. Judge.  One listwise call per query grades every pooled posting for that
           query, 0 to 3, at temperature 0. The pool is shuffled with a fixed
           seed and postings are referenced by short 0-based index, not db id.
           Cache to disk with the judge model so reruns are free and every arm
           is scored against identical labels.
3. Score.  recall@10, nDCG@10, and MRR@10, with relevant defined as grade >= 2.
           Missing grades stay unjudged (never defaulted to zero).

Run:  python -m evals.run_eval --limit 15
"""

import argparse
import asyncio
from collections.abc import Sequence
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from openai import APITimeoutError
from pydantic import BaseModel, Field
from sqlalchemy import text as sql

from app.config import get_settings
from app.db import SessionLocal
from app.llm import QuotaExhausted, RateLimiter, embed_one, structured_with_meta
from app.rerank import cross_rerank, rerank_with_meta
from app.search import apply_filters, build_bm25, dense, lexical, rrf, tsrank
from evals.metrics import K, mrr_at_k, ndcg_at_k, recall_at_k

settings = get_settings()
HERE = Path(__file__).parent
RESULTS = HERE / "results"
CACHE = RESULTS / "judgements.json"
ARMS = ["tsrank", "bm25", "dense", "hybrid", "ce_rerank", "llm_rerank"]
POOL_K = 50
JUDGE_SHUFFLE_SEED = 0


class JudgeCacheMismatch(RuntimeError):
    """Raised when cached judgements were produced by a different judge model."""


class IndexedJudgement(BaseModel):
    index: int = Field(description="0-based index of the posting in the input list.")
    grade: int = Field(ge=0, le=3)


class ListwiseJudgement(BaseModel):
    results: list[IndexedJudgement]


JUDGE_SYSTEM = """You are grading whether job postings answer a search query.

Return one entry in `results` for every posting in the input, with `index` matching that posting's `index` and `grade` from 0 to 3.

3 = directly what the query asked for, on role and on technology.
2 = clearly relevant with one real mismatch, for example right role wrong seniority.
1 = same broad field but not what was asked for.
0 = different role, different field, or the posting does not support the query at all.

Grade only on the posting content given (including visa and intern_friendly). Ignore how well written it is. Most postings in a pool are not relevant, so 0 and 1 should be common grades."""


def parse_listwise_judgements(
    items: Sequence[IndexedJudgement],
    expected_count: int,
) -> list[int] | None:
    """Validate count and 0..expected_count-1 indexes; return grades ordered by index or None."""
    if len(items) != expected_count:
        return None
    by_index: dict[int, int] = {}
    for item in items:
        if item.index < 0 or item.index >= expected_count or item.index in by_index:
            return None
        if item.grade < 0 or item.grade > 3:
            return None
        by_index[item.index] = item.grade
    if len(by_index) != expected_count:
        return None
    return [by_index[i] for i in range(expected_count)]


def load_judge_cache(
    cache_path: Path, configured_model: str
) -> tuple[dict[str, int], str | None]:
    """Load cached judgements and verify the stored judge model matches `configured_model`."""
    if not cache_path.exists():
        return {}, None
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise JudgeCacheMismatch(
            f"Cached judgements in {cache_path} have unexpected format. "
            f"Delete {cache_path} and rerun."
        )
    stored_model = raw.get("judge_model")
    if stored_model != configured_model:
        raise JudgeCacheMismatch(
            f"Cached judgements in {cache_path} used judge model {stored_model!r}, "
            f"which differs from configured JUDGE_MODEL={configured_model!r}. "
            f"Delete {cache_path} and rerun."
        )
    raw_grades = raw.get("grades", {})
    if not isinstance(raw_grades, dict):
        raise JudgeCacheMismatch(
            f"Cached judgements in {cache_path} have invalid grades map. "
            f"Delete {cache_path} and rerun."
        )
    grades = {
        str(k): int(v)
        for k, v in raw_grades.items()
        if isinstance(v, int) and not isinstance(v, bool)
    }
    api_model = raw.get("judge_api_model")
    return grades, api_model if isinstance(api_model, str) else None


def save_judge_cache(
    cache_path: Path,
    configured_model: str,
    grades: dict[str, int],
    api_model: str | None = None,
) -> None:
    """Persist judgements together with the configured and API-returned judge models."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "judge_model": configured_model,
        "judge_api_model": api_model,
        "grades": grades,
    }
    cache_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


async def judge_query(
    query_id: str,
    query_text: str,
    postings: list[dict],
    *,
    limiter: RateLimiter | None = None,
    structured_fn: Any = None,
    seed: int = JUDGE_SHUFFLE_SEED,
    model: str | None = None,
    timeout: float | None = None,
) -> tuple[dict[int, int], str | None]:
    """Grade all pooled postings for one query in a single listwise LLM call."""
    if not postings:
        return {}, None

    shuffled = sorted(postings, key=lambda r: r["id"])
    random.Random(seed).shuffle(shuffled)

    items = [
        {
            "index": idx,
            "title": r.get("title"),
            "company": r.get("company"),
            "location": r.get("location"),
            "work_mode": r.get("work_mode"),
            "seniority": r.get("seniority"),
            "stack": r.get("stack") or [],
            "visa": r.get("visa"),
            "intern_friendly": r.get("intern_friendly"),
            "summary": r.get("summary"),
        }
        for idx, r in enumerate(shuffled)
    ]

    fn = structured_with_meta if structured_fn is None else structured_fn
    parsed, api_model = await fn(
        model=settings.judge_model if model is None else model,
        system=JUDGE_SYSTEM,
        user=(
            f"Query: {query_text}\n\n"
            f"Postings ({len(items)} total, indexed 0..{len(items) - 1}):\n"
            f"{json.dumps(items, ensure_ascii=False, indent=1)}"
        ),
        schema=ListwiseJudgement,
        limiter=limiter,
        timeout=settings.judge_timeout if timeout is None else timeout,
        reasoning_effort="low",
    )
    grades_list = parse_listwise_judgements(parsed.results, len(shuffled))
    if grades_list is None:
        raise ValueError(
            f"Listwise judge returned invalid indexes or count for {query_id} "
            f"(expected {len(shuffled)})"
        )
    return {
        row["id"]: grade for row, grade in zip(shuffled, grades_list, strict=True)
    }, api_model


async def judge_pooled_queries(
    queries: Sequence[dict[str, Any]],
    pooled_by_q: dict[str, list[int]],
    rowmap: dict[int, dict],
    cache: dict[str, int],
    cache_path: Path,
    *,
    configured_model: str,
    judge_api_model: str | None = None,
    limiter: RateLimiter | None = None,
    structured_fn: Any = None,
    timeout: float | None = None,
    model: str | None = None,
    out: Any = None,
    err: Any = None,
) -> str | None:
    """Judge uncached pooled postings per query, persisting cache after each query."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err
    quota_exhausted = False

    for q in queries:
        qid = q["id"]
        pooled = pooled_by_q[qid]
        pool_size = len(pooled)
        missing_pool = [jid for jid in pooled if f"{qid}:{jid}" not in cache]

        if not missing_pool:
            print(
                f"{qid}: pool={pool_size} seconds=0.00 graded={pool_size} missing=0 (cached)",
                file=stdout,
            )
            continue

        if quota_exhausted:
            graded = sum(1 for jid in pooled if f"{qid}:{jid}" in cache)
            missing = pool_size - graded
            print(
                f"{qid}: pool={pool_size} seconds=0.00 graded={graded} missing={missing} (skipped: quota)",
                file=stdout,
            )
            continue

        missing_ids = [jid for jid in missing_pool if jid in rowmap]
        if not missing_ids:
            graded = sum(1 for jid in pooled if f"{qid}:{jid}" in cache)
            missing = pool_size - graded
            print(
                f"{qid}: pool={pool_size} seconds=0.00 graded={graded} missing={missing} (missing rows)",
                file=stdout,
            )
            continue

        t0 = time.monotonic()
        status = ""
        try:
            q_grades, api_model = await judge_query(
                qid,
                q["text"],
                [rowmap[jid] for jid in missing_ids],
                limiter=limiter,
                structured_fn=structured_fn,
                model=model,
                timeout=timeout,
            )
            if api_model:
                judge_api_model = api_model
            for jid, grade in q_grades.items():
                cache[f"{qid}:{jid}"] = grade
        except QuotaExhausted as exc:
            quota_exhausted = True
            status = " (quota exhausted)"
            print(f"judge quota exhausted on {qid}: {exc}", file=stderr)
        except (APITimeoutError, TimeoutError, httpx.TimeoutException) as exc:
            status = " (timeout)"
            print(f"judge timed out for {qid}: {exc}", file=stderr)
        except Exception as exc:  # noqa: BLE001 - keep unjudged rather than zero
            status = " (error)"
            print(f"judge failed for {qid}: {exc}", file=stderr)
        finally:
            save_judge_cache(
                cache_path, configured_model, cache, api_model=judge_api_model
            )
            elapsed = time.monotonic() - t0
            graded = sum(1 for jid in pooled if f"{qid}:{jid}" in cache)
            missing = pool_size - graded
            print(
                f"{qid}: pool={pool_size} seconds={elapsed:.2f} "
                f"graded={graded} missing={missing}{status}",
                file=stdout,
            )

    return judge_api_model


def fully_judged_query_ids(
    queries: Sequence[dict[str, Any]],
    pooled_by_q: dict[str, list[int]],
    cache: dict[str, int],
) -> list[str]:
    """Return query IDs whose entire pooled candidate set has cached grades."""
    return [
        q["id"]
        for q in queries
        if all(f"{q['id']}:{jid}" in cache for jid in pooled_by_q[q["id"]])
    ]


def compute_arm_metrics(
    queries: Sequence[dict[str, Any]],
    runs: dict[str, dict[str, list[int]]],
    pooled_by_q: dict[str, list[int]],
    cache: dict[str, int],
    arms: Sequence[str] = ARMS,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Score each arm, averaging only over fully judged queries."""
    judged_qids = fully_judged_query_ids(queries, pooled_by_q, cache)
    judged_set = set(judged_qids)
    table: dict[str, dict[str, float]] = {}
    for arm in arms:
        rec, nd, mrr = [], [], []
        for q in queries:
            qid = q["id"]
            if qid not in judged_set:
                continue
            pooled = pooled_by_q[qid]
            grades = {jid: cache[f"{qid}:{jid}"] for jid in pooled}
            rec.append(recall_at_k(runs[qid][arm], grades))
            nd.append(ndcg_at_k(runs[qid][arm], grades))
            mrr.append(mrr_at_k(runs[qid][arm], grades))
        table[arm] = {
            "recall@10": round(sum(rec) / len(rec), 3) if rec else 0.0,
            "ndcg@10": round(sum(nd) / len(nd), 3) if nd else 0.0,
            "mrr@10": round(sum(mrr) / len(mrr), 3) if mrr else 0.0,
        }
    return table, judged_qids


async def run_arm(
    session,
    query: str,
    arm: str,
    *,
    qvec: list[float] | None = None,
    include_expired: bool = True,
) -> tuple[list[int], str | None]:
    pool = POOL_K
    api_model: str | None = None
    if arm == "tsrank":
        rows = tsrank(session, query, k=pool, include_expired=include_expired)
    elif arm == "bm25":
        rows = lexical(session, query, k=pool, include_expired=include_expired)
    elif arm == "dense":
        vec = embed_one(query) if qvec is None else qvec
        rows = dense(session, vec, k=pool, include_expired=include_expired)
    else:
        vec = embed_one(query) if qvec is None else qvec
        rows = rrf(
            dense(session, vec, k=pool, include_expired=include_expired),
            lexical(session, query, k=pool, include_expired=include_expired),
            k=pool,
        )
    rows = apply_filters(rows)
    if arm == "ce_rerank":
        rows = cross_rerank(query, rows, top_n=K)
    elif arm == "llm_rerank":
        rows, api_model = await rerank_with_meta(query, rows, top_n=K)
    elif arm not in ("tsrank", "bm25", "dense", "hybrid"):
        raise ValueError(f"Unknown eval arm: {arm}")
    return [r["id"] for r in rows[:K]], api_model


def _fetch_rows(session, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    rows = session.execute(
        sql(
            "SELECT id, title, company, location, work_mode, seniority, "
            "stack, visa, intern_friendly, summary "
            "FROM jobs WHERE id = ANY(:ids)"
        ),
        {"ids": ids},
    )
    return {r._mapping["id"]: dict(r._mapping) for r in rows}


async def main(limit: int, sample: int) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_queries = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    queries = all_queries[:limit]

    try:
        cache, judge_api_model = load_judge_cache(CACHE, settings.judge_model)
    except JudgeCacheMismatch as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc

    judge_limiter = RateLimiter(rpm=settings.judge_rpm)
    rerank_api_model: str | None = None

    with SessionLocal() as session:
        build_bm25(session)

        # 1. run every arm over the full index including expired, collect the pool
        runs: dict[str, dict[str, list[int]]] = {}
        for q in queries:
            runs[q["id"]] = {}
            qvec = embed_one(q["text"])
            for arm in ARMS:
                ids, arm_api_model = await run_arm(
                    session, q["text"], arm, qvec=qvec, include_expired=True
                )
                runs[q["id"]][arm] = ids
                if arm == "llm_rerank" and arm_api_model:
                    rerank_api_model = arm_api_model
            print(f"ran arms for {q['id']}")

        pooled_by_q: dict[str, list[int]] = {
            q["id"]: sorted({jid for arm in ARMS for jid in runs[q["id"]][arm]})
            for q in queries
        }
        uncached_by_q: dict[str, list[int]] = {
            q["id"]: [
                jid for jid in pooled_by_q[q["id"]] if f"{q['id']}:{jid}" not in cache
            ]
            for q in queries
        }
        all_uncached_ids = sorted(
            {jid for ids in uncached_by_q.values() for jid in ids}
        )
        rowmap: dict[int, dict] = _fetch_rows(session, all_uncached_ids)

        judge_api_model = await judge_pooled_queries(
            queries,
            pooled_by_q,
            rowmap,
            cache,
            CACHE,
            configured_model=settings.judge_model,
            judge_api_model=judge_api_model,
            limiter=judge_limiter,
        )

        # 2. score (missing grades remain unjudged, never defaulted to zero)
        unjudged_count = sum(
            1
            for q in queries
            for jid in pooled_by_q[q["id"]]
            if f"{q['id']}:{jid}" not in cache
        )
        table, judged_qids = compute_arm_metrics(queries, runs, pooled_by_q, cache)
        print(f"\nunjudged pooled pairs: {unjudged_count}")
        print(f"fully judged queries: {len(judged_qids)} out of {len(queries)}")

        print(f"\n{'arm':<14}{'recall@10':>12}{'nDCG@10':>12}{'MRR@10':>12}")
        for arm in ARMS:
            print(
                f"{arm:<14}"
                f"{table[arm]['recall@10']:>12}"
                f"{table[arm]['ndcg@10']:>12}"
                f"{table[arm]['mrr@10']:>12}"
            )

        (RESULTS / "metrics.json").write_text(
            json.dumps(
                {
                    "queries": len(queries),
                    "fully_judged_queries": len(judged_qids),
                    "k": K,
                    "models": {
                        "judge": judge_api_model,
                        "llm_rerank": rerank_api_model,
                    },
                    "arms": table,
                },
                indent=1,
            ),
            encoding="utf-8",
        )

        # 3. hand check sample so the numbers are defensible
        if sample and cache:
            q_text_by_id = {q["id"]: q["text"] for q in all_queries}
            sample_pool = [
                k for k in sorted(cache) if k.split(":", 1)[0] in q_text_by_id
            ]
            keys = random.Random(0).sample(sample_pool, min(sample, len(sample_pool)))
            needed_ids = sorted(
                {
                    int(k.split(":", 1)[1])
                    for k in keys
                    if int(k.split(":", 1)[1]) not in rowmap
                }
            )
            if needed_ids:
                rowmap.update(_fetch_rows(session, needed_ids))

            csv_path = RESULTS / "sample_to_check.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "query_text",
                        "title",
                        "company",
                        "stack",
                        "summary",
                        "llm_grade",
                        "your_grade",
                    ]
                )
                for k in keys:
                    qid, jid_str = k.split(":", 1)
                    row = rowmap.get(int(jid_str), {})
                    stack = row.get("stack") or []
                    stack_str = (
                        stack
                        if isinstance(stack, str)
                        else ", ".join(str(s) for s in stack if s)
                    )
                    writer.writerow(
                        [
                            q_text_by_id.get(qid, ""),
                            row.get("title") or "",
                            row.get("company") or "",
                            stack_str,
                            row.get("summary") or "",
                            cache[k],
                            "",
                        ]
                    )
            print(f"\nwrote {len(keys)} rows to evals/results/sample_to_check.csv")
            print("fill in your_grade by hand, then report the agreement rate")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--sample", type=int, default=30)
    a = ap.parse_args()
    asyncio.run(main(a.limit, a.sample))
