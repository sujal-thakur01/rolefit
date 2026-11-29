"""Logic tests that need no database and no API key.

Covers the two things most likely to be silently wrong: the fusion maths and
the ranking metrics. Run: python scripts/selftest.py
"""
import asyncio
from datetime import datetime, timedelta, timezone
import inspect
import io
import json
import logging
import pathlib
import sys
import tempfile
from types import SimpleNamespace

import httpx
from openai import (
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.ingest import (
    ExtractStats,
    align_batch_extractions,
    compute_content_hash,
    compute_expires_at,
    embed_doc,
    extract_batch,
    is_expired,
    is_placeholder_api_key,
    should_skip,
)
from app.llm import (
    QuotaExhausted,
    RateLimiter,
    embed_batch,
    embed_one,
    structured,
    structured_with_meta,
)
from app.personalize import (
    W_CE,
    W_RECENCY,
    W_SENIORITY,
    W_SKILL,
    build_profile_query,
    compute_recency_score,
    compute_seniority_score,
    compute_skill_score,
    extract_resume_profile,
    personalize_rerank,
)
from app.rerank import cross_rerank
from app.schemas import BatchJobExtraction, IndexedJobExtraction, JobExtraction, ResumeProfile
from app.search import BM25Index, RRF_K, apply_filters, rrf, tokenize, tsrank
from app.sources import RawPosting, clean
from evals.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from evals.run_eval import (
    IndexedJudgement,
    JudgeCacheMismatch,
    ListwiseJudgement,
    compute_arm_metrics,
    judge_pooled_queries,
    judge_query,
    load_judge_cache,
    parse_listwise_judgements,
    save_judge_cache,
)

ok = True
def check(name, cond):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond: ok = False

def row(i, **kw):
    base = dict(id=i, title=f"job{i}", company="c", location="l", work_mode="remote",
                seniority="mid", stack=["go"], comp=None, summary="s",
                intern_friendly=False, posted_at=None, source_id=str(i), embed_text="e")
    base.update(kw); return base

print("\nRRF fusion")
d = [row(1), row(2), row(3)]
l = [row(3), row(4), row(1)]
f = rrf(d, l, k=10)
ids = [r["id"] for r in f]
# 1: dense rank1 + lex rank3 = 1/61 + 1/63 ; 3: dense rank3 + lex rank1 = 1/63 + 1/61
exp1 = 1/(RRF_K+1) + 1/(RRF_K+3)
check("documents in both lists outrank single-list documents", set(ids[:2]) == {1, 3})
check("score matches the RRF formula", abs(f[0]["score"] - exp1) < 1e-6)
check("union of both lists is kept", set(ids) == {1, 2, 3, 4})
check("ranks are recorded for explainability", f[0]["dense_rank"] is not None)
check("no duplicate ids after fusion", len(ids) == len(set(ids)))
check("scores descend", all(f[i]["score"] >= f[i+1]["score"] for i in range(len(f)-1)))
check("empty lexical list degrades to dense order", [r["id"] for r in rrf(d, [], k=10)] == [1,2,3])
check("empty both is empty, not a crash", rrf([], [], k=10) == [])

print("\nfilters")
rows = [row(1, work_mode="remote"), row(2, work_mode="onsite", intern_friendly=True)]
check("work_mode filter", [r["id"] for r in apply_filters(rows, work_mode="remote")] == [1])
check("intern filter", [r["id"] for r in apply_filters(rows, intern_only=True)] == [2])
check("no filter is a passthrough", len(apply_filters(rows)) == 2)

print("\nmetrics")
grades = {1:3, 2:0, 3:2, 4:0, 5:1}          # relevant (>=2) = {1,3}
# ideal order is by grade: 3,2,1,0,0 -> ids 1,3,5 then the zeros
check("ideal ranking gives nDCG 1.0", abs(ndcg_at_k([1,3,5,2,4], grades) - 1.0) < 1e-9)
check("demoting a relevant doc lowers nDCG", ndcg_at_k([1,3,2,4,5], grades) < 1.0)
check("reversed ranking scores lower", ndcg_at_k([5,4,2,3,1], grades) < ndcg_at_k([1,3,5,2,4], grades))
check("nDCG never exceeds 1", ndcg_at_k([1,3,5,2,4], grades) <= 1.0 + 1e-12)
check("recall counts only grade>=2", recall_at_k([1,3,9,9,9], grades) == 1.0)
check("half the relevant docs gives 0.5", recall_at_k([1,9,9,9,9], grades) == 0.5)
check("grade 1 does not count as relevant", recall_at_k([5,9,9,9,9], grades) == 0.0)
check("no relevant docs gives 0 not a crash", recall_at_k([1,2], {1:0,2:0}) == 0.0)
check("unjudged ids treated as grade 0", ndcg_at_k([99,98], grades) == 0.0)
check("MRR is 1.0 when first result has grade >= 2", mrr_at_k([3, 1, 2], grades) == 1.0)
check("MRR is 0.5 when second result is first with grade >= 2", mrr_at_k([5, 3, 1], grades) == 0.5)
check("MRR ignores grade 1 and unjudged before relevant doc", abs(mrr_at_k([99, 5, 1], grades) - (1.0 / 3.0)) < 1e-9)
check("MRR returns 0.0 when relevant doc is past cutoff k", mrr_at_k([2, 4, 1], grades, k=2) == 0.0)
check("MRR returns 0.0 when no relevant docs or empty list", mrr_at_k([2, 5, 99], grades) == 0.0 and mrr_at_k([], grades) == 0.0)

print("\nHN html cleaning")
c = clean("Acme<p>We use <i>Go</i> &amp; Postgres.<p>Email <a href=\"x\">us</a>")
check("tags stripped", "<" not in c and ">" not in c)
check("entities decoded", "&" in c and "&amp;" not in c)
check("paragraphs become breaks", "\n" in c)
check("text preserved", "Go" in c and "Postgres" in c)

print("\ningest skip decision")
h1 = compute_content_hash("Backend engineer at Acme")
h2 = compute_content_hash("Backend engineer at Acme (updated)")
check("content_hash is 64-char sha256 hex", len(h1) == 64 and h1 == compute_content_hash("Backend engineer at Acme"))
check("different text produces different hash", h1 != h2)
check("new posting (no existing hash) is not skipped", not should_skip(None, h1))
check("unchanged posting (same hash) is skipped", should_skip(h1, h1))
check("changed posting (different hash) is not skipped", not should_skip(h1, h2))

print("\nsoft expiry rule")
t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
exp = compute_expires_at(t0, ttl_days=60)
check("expires_at is posted_at + 60 days", exp == t0 + timedelta(days=60))
check("missing posted_at gives None expires_at", compute_expires_at(None, 60) is None)
check("not expired before expires_at", not is_expired(exp, now=exp - timedelta(seconds=1)))
check("expired at expires_at", is_expired(exp, now=exp))
check("expired after expires_at", is_expired(exp, now=exp + timedelta(days=1)))
check("None expires_at never expires", not is_expired(None, now=t0))

print("\nembed_doc fields")
ext = JobExtraction(
    is_job_posting=True,
    title="Backend Engineer",
    company="Acme",
    location="NYC",
    work_mode="hybrid",
    seniority="mid",
    stack=["python", "postgres"],
    comp="$150k",
    visa="H1B sponsorship",
    summary="Build APIs.",
    intern_friendly=True,
)
doc = embed_doc(ext)
check("embed_doc includes visa", "H1B sponsorship" in doc)
check("embed_doc includes intern_friendly", "intern friendly" in doc)


def _indexed_job(idx: int) -> IndexedJobExtraction:
    return IndexedJobExtraction(
        index=idx,
        is_job_posting=True,
        title=f"Engineer {idx}",
        company=f"Company {idx}",
        location="Remote",
        work_mode="remote",
        seniority="mid",
        stack=["python"],
        comp="",
        visa="",
        summary="Build backend systems.",
        intern_friendly=False,
    )


def _raw_postings(n: int) -> list[RawPosting]:
    return [RawPosting(source_id=f"p{i}", text=f"Job posting {i}", posted_at=None) for i in range(n)]


print("\nbatched extraction & fallback")
valid_items = [_indexed_job(2), _indexed_job(0), _indexed_job(1)]
aligned = align_batch_extractions(valid_items, 3)
check("valid batch accepted and ordered by index", aligned is not None and [x.index for x in aligned] == [0, 1, 2])
check("wrong count (too few) rejected", align_batch_extractions([_indexed_job(0), _indexed_job(1)], 3) is None)
check("wrong count (too many) rejected", align_batch_extractions([_indexed_job(0), _indexed_job(1), _indexed_job(2), _indexed_job(3)], 3) is None)
check("duplicate index rejected", align_batch_extractions([_indexed_job(0), _indexed_job(0), _indexed_job(2)], 3) is None)
check("out-of-range index rejected", align_batch_extractions([_indexed_job(0), _indexed_job(1), _indexed_job(5)], 3) is None)

async def _test_batch_flow():
    postings = _raw_postings(3)

    async def _ok_fn(model, system, user, schema, on_attempt=None):
        if on_attempt:
            on_attempt()
        if schema is BatchJobExtraction:
            return BatchJobExtraction(results=[_indexed_job(0), _indexed_job(1), _indexed_job(2)]), "gemini-2.5-flash"
        raise AssertionError("unexpected single fallback")

    s_ok = ExtractStats()
    res_ok = await extract_batch(postings, s_ok, structured_fn=_ok_fn)
    check("valid batch uses 1 call and 0 fallbacks", len(res_ok) == 3 and s_ok.llm_calls == 1 and s_ok.batch_fallbacks == 0)
    check("batch records returned model name", s_ok.api_model == "gemini-2.5-flash")

    async def _bad_count_fn(model, system, user, schema, on_attempt=None):
        if on_attempt:
            on_attempt()
        if schema is BatchJobExtraction:
            return BatchJobExtraction(results=[_indexed_job(0), _indexed_job(1)]), "gemini-2.5-flash"
        return ext, "gemini-2.5-flash"

    s_count = ExtractStats()
    res_count = await extract_batch(postings, s_count, structured_fn=_bad_count_fn)
    check("wrong count triggers 1-by-1 fallback", len(res_count) == 3 and s_count.batch_fallbacks == 1 and s_count.llm_calls == 4)

    async def _dup_idx_fn(model, system, user, schema, on_attempt=None):
        if on_attempt:
            on_attempt()
        if schema is BatchJobExtraction:
            return BatchJobExtraction(results=[_indexed_job(0), _indexed_job(0), _indexed_job(2)]), "gemini-2.5-flash"
        return ext, "gemini-2.5-flash"

    s_dup = ExtractStats()
    res_dup = await extract_batch(postings, s_dup, structured_fn=_dup_idx_fn)
    check("duplicate index triggers 1-by-1 fallback", len(res_dup) == 3 and s_dup.batch_fallbacks == 1 and s_dup.llm_calls == 4)

asyncio.run(_test_batch_flow())

print("\nrate limiter spacing (fake clock)")
defaults = Settings(_env_file=None)
check("LLM_RPM default is 12", defaults.llm_rpm == 12)
check("EXTRACT_BATCH default is 10", defaults.extract_batch == 10)

async def _test_rate_limiter():
    now = 0.0
    sleeps: list[float] = []

    def clock() -> float:
        return now

    async def sleeper(dt: float) -> None:
        nonlocal now
        sleeps.append(dt)
        now += dt

    limiter = RateLimiter(rpm=12, clock=clock, sleeper=sleeper)
    s1 = await limiter.acquire("gemini-2.5-flash")
    s2 = await limiter.acquire("gemini-2.5-flash")
    s3 = await limiter.acquire("gemini-2.5-flash")
    s_other = await limiter.acquire("other-model")
    check("first call for model does not sleep", s1 == 0.0)
    check("second & third calls spaced by 5.0s", s2 == 5.0 and s3 == 5.0 and sleeps == [5.0, 5.0])
    check("clock advanced to 10.0s after 3 calls", abs(now - 10.0) < 1e-9)
    check("rate limiter is independent per model", s_other == 0.0)

asyncio.run(_test_rate_limiter())

print("\nretry policy & QuotaExhausted")
def _status_err(cls, code: int):
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    resp = httpx.Response(code, request=req)
    return cls(f"status {code}", response=resp, body=None)


class _FakeClient:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.calls = 0
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(parse=self._parse)
            )
        )

    async def _parse(self, **kwargs):
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return SimpleNamespace(
            model="gemini-2.5-flash",
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=outcome))],
        )


async def _test_retries():
    async def _noop_sleep(_dt: float) -> None:
        return None

    # 5 consecutive 429s -> QuotaExhausted
    c_429 = _FakeClient([_status_err(RateLimitError, 429) for _ in range(5)])
    lim_429 = RateLimiter(rpm=0)
    raised_quota = False
    try:
        await structured(
            "m", "sys", "usr", JobExtraction,
            client=c_429, limiter=lim_429, sleeper=_noop_sleep,
        )
    except QuotaExhausted:
        raised_quota = True
    check("5 consecutive 429s raise QuotaExhausted", raised_quota and c_429.calls == 5)

    # 4 fake 429s then success resets streak; another 4 fake 429s then success still ok
    c_recover = _FakeClient(
        [_status_err(RateLimitError, 429) for _ in range(4)]
        + [ext]
        + [_status_err(RateLimitError, 429) for _ in range(4)]
        + [ext]
    )
    lim_recover = RateLimiter(rpm=0)
    r1 = await structured("m", "sys", "usr", JobExtraction, client=c_recover, limiter=lim_recover, sleeper=_noop_sleep)
    r2 = await structured("m", "sys", "usr", JobExtraction, client=c_recover, limiter=lim_recover, sleeper=_noop_sleep)
    check("4 consecutive 429s then success resets streak", r1 == ext and r2 == ext and c_recover.calls == 10)

    # 5xx retries with backoff and succeeds
    c_5xx = _FakeClient([_status_err(InternalServerError, 503), _status_err(InternalServerError, 500), ext])
    lim_5xx = RateLimiter(rpm=0)
    r_5xx = await structured("m", "sys", "usr", JobExtraction, client=c_5xx, limiter=lim_5xx, sleeper=_noop_sleep)
    check("5xx retries with backoff and recovers", r_5xx == ext and c_5xx.calls == 3)

    # Never retry on timeout or 400/401/403
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    for label, exc_cls, code in [
        ("timeout", APITimeoutError, None),
        ("400", BadRequestError, 400),
        ("401", AuthenticationError, 401),
        ("403", PermissionDeniedError, 403),
    ]:
        exc = exc_cls(request=req) if code is None else _status_err(exc_cls, code)
        c_no = _FakeClient([exc, ext])
        caught = None
        try:
            await structured("m", "sys", "usr", JobExtraction, client=c_no, limiter=RateLimiter(rpm=0), sleeper=_noop_sleep)
        except Exception as e:
            caught = e
        check(f"never retries on {label}", type(caught) is exc_cls and c_no.calls == 1)

asyncio.run(_test_retries())

print("\nAPI key check & failure grouping")
check("empty key is placeholder", is_placeholder_api_key(""))
check("sk-replace-me is placeholder", is_placeholder_api_key("sk-replace-me"))
check("real-looking key accepted", not is_placeholder_api_key("AIzaSyDummyKeyValueForTesting123456"))

fs = ExtractStats()
fs.record_failure(ValueError("bad json"), "101")
fs.record_failure(ValueError("another bad json"), "102")
fs.record_failure(RuntimeError("boom"), "103")
check("failures grouped by error type with one example each", fs.failures == {
    "ValueError": {"count": 2, "example": "[101] bad json"},
    "RuntimeError": {"count": 1, "example": "[103] boom"},
})

print("\nBM25 tokenizer & lexical ranking")
toks = tokenize("Seeking C++, C#, Node.js, and .NET engineers.")
check("tokenizer keeps c++", "c++" in toks)
check("tokenizer keeps node.js", "node.js" in toks)
check("tokenizer keeps c# and .net", "c#" in toks and ".net" in toks)

now_ts = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
bm25_rows = [
    row(1, title="Backend Engineer", stack=["python", "postgres"], summary="Build APIs", visa="", is_job_posting=True, expires_at=now_ts + timedelta(days=10)),
    row(2, title="Systems Engineer", stack=["c++", "linux"], summary="Low latency C++ trading", visa="", is_job_posting=True, expires_at=now_ts + timedelta(days=10)),
    row(3, title="Fullstack Engineer", stack=["node.js", "react"], summary="Web apps", visa="", is_job_posting=True, expires_at=now_ts - timedelta(days=1)),
    row(4, title="Meta comment", stack=["c++"], summary="Looking for C++ work", visa="", is_job_posting=False, expires_at=now_ts + timedelta(days=10)),
]
bm25_idx = BM25Index(bm25_rows)
check("BM25 built over all rows including expired & non-job", len(bm25_idx.rows) == 4)
res_cpp = bm25_idx.search("c++", k=10, now=now_ts)
check("BM25 ranks exact c++ match above doc without it", [r["id"] for r in res_cpp] == [2])
res_node_default = bm25_idx.search("node.js", k=10, now=now_ts)
check("expired rows excluded at query time by default", res_node_default == [])
res_node_inc = bm25_idx.search("node.js", k=10, include_expired=True, now=now_ts)
check("include_expired=True surfaces expired row from full build", [r["id"] for r in res_node_inc] == [3])
check("is_job_posting=False excluded at query time", all(r["id"] != 4 for r in res_cpp))

print("\nsync retrieval functions & tsrank")
check("embed_one is plain sync function", not inspect.iscoroutinefunction(embed_one))
check("embed_batch is plain sync function", not inspect.iscoroutinefunction(embed_batch))
check("cross_rerank is plain sync function", not inspect.iscoroutinefunction(cross_rerank))
check("tsrank helper preserved", callable(tsrank))

print("\nlistwise judge & cache")
check("JUDGE_MODEL default is gemini-3-flash-preview", defaults.judge_model == "gemini-3-flash-preview")
check("JUDGE_RPM default is 4", defaults.judge_rpm == 4)
check("JUDGE_TIMEOUT default is 120s", defaults.judge_timeout == 120.0)
check("IndexedJudgement returns only index and grade", list(IndexedJudgement.model_fields) == ["index", "grade"])

def _ij(idx: int, grade: int = 2) -> IndexedJudgement:
    return IndexedJudgement(index=idx, grade=grade)

parsed_ok = parse_listwise_judgements([_ij(2, 3), _ij(0, 1), _ij(1, 2)], 3)
check("listwise parse accepts shuffled indexes and orders by index", parsed_ok == [1, 2, 3])
check("listwise parse rejects missing index (short list)", parse_listwise_judgements([_ij(0), _ij(1)], 3) is None)
check("listwise parse rejects duplicate index", parse_listwise_judgements([_ij(0), _ij(0), _ij(2)], 3) is None)
check("listwise parse rejects out-of-range index", parse_listwise_judgements([_ij(0), _ij(1), _ij(3)], 3) is None)

async def _test_listwise_judge_call():
    captured: list[dict] = []

    async def _fake_judge_fn(
        model,
        system,
        user,
        schema,
        limiter=None,
        timeout=None,
        reasoning_effort=None,
    ):
        captured.append({
            "model": model,
            "user": user,
            "schema": schema,
            "limiter": limiter,
            "timeout": timeout,
            "reasoning_effort": reasoning_effort,
        })
        payload_start = user.index("[\n")
        sent_items = json.loads(user[payload_start:])
        results = [
            IndexedJudgement(
                index=item["index"],
                grade=3 if "H1B" in (item.get("visa") or "") else 1,
            )
            for item in sent_items
        ]
        return ListwiseJudgement(results=results), "gemini-3-flash-preview-001"

    pool = [
        row(101, visa="H1B sponsorship", intern_friendly=False),
        row(202, visa="", intern_friendly=True),
    ]
    grades_map, api_model = await judge_query(
        "q11",
        "visa sponsorship",
        pool,
        limiter=RateLimiter(rpm=4),
        structured_fn=_fake_judge_fn,
    )
    check("listwise judge makes 1 call per query and maps grades back to db ids", len(captured) == 1 and grades_map == {101: 3, 202: 1})
    check("listwise judge captures returned api model", api_model == "gemini-3-flash-preview-001")
    check("listwise judge passes JUDGE_TIMEOUT and reasoning_effort=low", captured[0]["timeout"] == 120.0 and captured[0]["reasoning_effort"] == "low")
    user_txt = captured[0]["user"]
    check("judge input includes visa and intern_friendly without db id", '"visa"' in user_txt and '"intern_friendly"' in user_txt and '"id"' not in user_txt)

    # Verify non-judge structured_with_meta calls omit timeout and reasoning_effort, while judge calls forward them.
    parse_kwargs: list[dict] = []

    class _KwClient:
        def __init__(self):
            self.beta = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(parse=self._parse))
            )

        async def _parse(self, **kwargs):
            parse_kwargs.append(kwargs)
            return SimpleNamespace(
                model="m-api",
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=ext))],
            )

    await structured_with_meta("m", "sys", "usr", JobExtraction, client=_KwClient(), limiter=RateLimiter(rpm=0))
    check(
        "non-judge structured_with_meta does not pass timeout or reasoning_effort",
        "timeout" not in parse_kwargs[0] and "reasoning_effort" not in parse_kwargs[0],
    )

asyncio.run(_test_listwise_judge_call())

async def _test_judge_timeout_cache_and_metrics():
    async def _noop_sleep(_dt: float) -> None:
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        cache_file = pathlib.Path(tmpdir) / "judgements.json"
        req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")

        queries = [
            {"id": "q01", "text": "go backend"},
            {"id": "q02", "text": "python ml"},
            {"id": "q03", "text": "rust systems"},
        ]
        pooled_by_q = {
            "q01": [1, 2],
            "q02": [3, 4],
            "q03": [5, 6],
        }
        rowmap = {jid: row(jid) for jid in range(1, 7)}

        parse_calls: list[dict] = []
        disk_snapshots_before_call: list[dict[str, int]] = []

        class _JudgeFakeClient:
            def __init__(self):
                self.beta = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(parse=self._parse))
                )

            async def _parse(self, **kwargs):
                parse_calls.append(kwargs)
                if cache_file.exists():
                    disk_snapshots_before_call.append(
                        json.loads(cache_file.read_text(encoding="utf-8")).get("grades", {})
                    )
                else:
                    disk_snapshots_before_call.append({})

                call_idx = len(parse_calls)
                if call_idx == 2:
                    raise APITimeoutError(request=req)

                user_msg = kwargs["messages"][1]["content"]
                sent_items = json.loads(user_msg[user_msg.index("[\n"):])
                results = [
                    IndexedJudgement(index=item["index"], grade=3 if item["index"] == 0 else 1)
                    for item in sent_items
                ]
                return SimpleNamespace(
                    model="gemini-3-flash-preview-001",
                    choices=[SimpleNamespace(message=SimpleNamespace(parsed=ListwiseJudgement(results=results)))],
                )

        client = _JudgeFakeClient()

        async def _fn(model, system, user, schema, limiter=None, timeout=None, reasoning_effort=None):
            return await structured_with_meta(
                model=model,
                system=system,
                user=user,
                schema=schema,
                client=client,
                limiter=limiter,
                sleeper=_noop_sleep,
                timeout=timeout,
                reasoning_effort=reasoning_effort,
            )

        cache: dict[str, int] = {}
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        api_model = await judge_pooled_queries(
            queries,
            pooled_by_q,
            rowmap,
            cache,
            cache_file,
            configured_model="gemini-3-flash-preview",
            limiter=RateLimiter(rpm=0),
            structured_fn=_fn,
            timeout=120.0,
            out=out_buf,
            err=err_buf,
        )

        check("timeout fails only that query with no retry and continues remaining queries", len(parse_calls) == 3)
        check(
            "judge parse receives timeout=120.0 and reasoning_effort=low",
            all(c.get("timeout") == 120.0 and c.get("reasoning_effort") == "low" for c in parse_calls),
        )
        check(
            "judgements.json written after q01 before q02 runs",
            set(disk_snapshots_before_call[1].keys()) == {"q01:1", "q01:2"},
        )
        persisted, persisted_api = load_judge_cache(cache_file, "gemini-3-flash-preview")
        check(
            "missing grades from timed-out q02 are absent, never 0",
            "q02:3" not in persisted and "q02:4" not in persisted and set(persisted.keys()) == {"q01:1", "q01:2", "q03:5", "q03:6"},
        )
        check("api_model captured across successful queries", api_model == "gemini-3-flash-preview-001" and persisted_api == "gemini-3-flash-preview-001")

        out_lines = out_buf.getvalue().strip().splitlines()
        check(
            "per-query log prints pool size, seconds, graded, and missing counts",
            len(out_lines) == 3
            and "pool=2" in out_lines[0] and "seconds=" in out_lines[0] and "graded=2" in out_lines[0] and "missing=0" in out_lines[0]
            and "pool=2" in out_lines[1] and "seconds=" in out_lines[1] and "graded=0" in out_lines[1] and "missing=2" in out_lines[1]
            and "pool=2" in out_lines[2] and "seconds=" in out_lines[2] and "graded=2" in out_lines[2] and "missing=0" in out_lines[2],
        )

        # Rerunning skips q01 and q03 (already fully graded) and only calls judge for q02.
        parse_calls.clear()
        out_buf2 = io.StringIO()
        await judge_pooled_queries(
            queries,
            pooled_by_q,
            rowmap,
            persisted,
            cache_file,
            configured_model="gemini-3-flash-preview",
            judge_api_model=persisted_api,
            limiter=RateLimiter(rpm=0),
            structured_fn=_fn,
            timeout=120.0,
            out=out_buf2,
            err=io.StringIO(),
        )
        check("rerun skips fully graded queries and judges only q02", len(parse_calls) == 1)
        check("rerun skips q01 and q03 in logs too", len(out_buf2.getvalue().strip().splitlines()) == 3)

        # Metrics average only over fully judged queries (exclude unjudged and partially judged).
        partial_cache = {
            "q01:1": 3,
            "q01:2": 0,
            "q02:3": 3,  # q02:4 missing -> partially judged, must be excluded
        }
        runs = {
            "q01": {"arm_a": [1, 2]},
            "q02": {"arm_a": [4, 3]},
            "q03": {"arm_a": [5, 6]},
        }
        table, judged_qids = compute_arm_metrics(queries, runs, pooled_by_q, partial_cache, arms=["arm_a"])
        check(
            "metrics average only over fully judged queries",
            judged_qids == ["q01"] and table["arm_a"] == {"recall@10": 1.0, "ndcg@10": 1.0, "mrr@10": 1.0},
        )

asyncio.run(_test_judge_timeout_cache_and_metrics())

with tempfile.TemporaryDirectory() as tmpdir:
    cache_file = pathlib.Path(tmpdir) / "judgements.json"
    empty_grades, empty_api = load_judge_cache(cache_file, "gemini-3-flash-preview")
    check("missing cache file loads empty grades", empty_grades == {} and empty_api is None)

    save_judge_cache(cache_file, "gemini-3-flash-preview", {"q01:1": 3}, api_model="gemini-3-flash-preview-001")
    loaded_grades, loaded_api = load_judge_cache(cache_file, "gemini-3-flash-preview")
    check("matching judge model loads cached grades", loaded_grades == {"q01:1": 3} and loaded_api == "gemini-3-flash-preview-001")

    mismatch_raised = False
    mismatch_msg = ""
    try:
        load_judge_cache(cache_file, "other-judge-model")
    except JudgeCacheMismatch as exc:
        mismatch_raised = True
        mismatch_msg = str(exc)
    check("cache stops on judge model mismatch and tells user to delete cache", mismatch_raised and "Delete" in mismatch_msg)

    legacy_file = pathlib.Path(tmpdir) / "legacy.json"
    legacy_file.write_text('{"q01:1": 2}', encoding="utf-8")
    legacy_mismatch = False
    try:
        load_judge_cache(legacy_file, "gemini-3-flash-preview")
    except JudgeCacheMismatch:
        legacy_mismatch = True
    check("cache without judge_model also stops as mismatch", legacy_mismatch)

print("\npersonalized matching & privacy")
check("weights sum to 1.0", abs((W_CE + W_SKILL + W_SENIORITY + W_RECENCY) - 1.0) < 1e-12)
check(
    "weights match fixed constants",
    W_CE == 0.55 and W_SKILL == 0.25 and W_SENIORITY == 0.10 and W_RECENCY == 0.10,
)

ref_now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
prof = ResumeProfile(
    skills=["python", "postgres", "docker", "go"],
    seniority="mid",
    years_experience=4,
    target_roles=["Backend Engineer"],
    work_mode="remote",
)
job_math = row(
    10,
    score=0.8,
    stack=["python", "postgres", "rust", "k8s"],
    seniority="mid",
    posted_at=ref_now - timedelta(days=30),
)
ranked_math, is_pers_math = personalize_rerank(prof, [job_math], top_n=5, now=ref_now)
expected_math = 0.55 * 0.8 + 0.25 * 0.5 + 0.10 * 1.0 + 0.10 * 0.5
check(
    "weighting math matches 0.55*ce + 0.25*skill + 0.10*seniority + 0.10*recency",
    is_pers_math and abs(ranked_math[0]["score"] - expected_math) < 1e-9,
)
check(
    "why_it_fits and whats_missing computed from stack in code",
    ranked_math[0]["why_it_fits"] == "Matches: python, postgres"
    and ranked_math[0]["whats_missing"] == "rust, k8s",
)

empty_skill_score, empty_matched, empty_missing = compute_skill_score(set(prof.skills), [])
check("empty stack scores skill 0.5", empty_skill_score == 0.5 and empty_matched == [] and empty_missing == [])
job_empty_stack = row(11, score=0.8, stack=[], seniority="mid", posted_at=ref_now)
ranked_empty, _ = personalize_rerank(prof, [job_empty_stack], top_n=5, now=ref_now)
expected_empty = 0.55 * 0.8 + 0.25 * 0.5 + 0.10 * 1.0 + 0.10 * 1.0
check("empty stack job uses 0.5 skill weight in final score", abs(ranked_empty[0]["score"] - expected_empty) < 1e-9)

check("seniority exact match is 1.0", compute_seniority_score("mid", "mid") == 1.0)
check("seniority staff matches staff+", compute_seniority_score("staff", "staff+") == 1.0)
check("seniority one level apart is 0.5", compute_seniority_score("mid", "senior") == 0.5)
check("seniority unknown on either side is 0.5", compute_seniority_score("unknown", "senior") == 0.5 and compute_seniority_score("mid", "unknown") == 0.5)
check("seniority two+ levels apart is 0.0", compute_seniority_score("intern", "mid") == 0.0 and compute_seniority_score("junior", "staff") == 0.0)
job_mismatch = row(12, score=0.8, stack=["python", "postgres", "docker", "go"], seniority="intern", posted_at=ref_now)
ranked_mismatch, _ = personalize_rerank(prof, [job_mismatch], top_n=5, now=ref_now)
expected_mismatch = 0.55 * 0.8 + 0.25 * 1.0 + 0.10 * 0.0 + 0.10 * 1.0
check("seniority mismatch contributes 0.0 to final score", abs(ranked_mismatch[0]["score"] - expected_mismatch) < 1e-9)
check("recency half-life at 30 days is 0.5", abs(compute_recency_score(ref_now - timedelta(days=30), now=ref_now) - 0.5) < 1e-9)

# Cold start: < 3 skills and None profile both rank by cross-encoder only and return personalized=False
ce_a = row(21, score=0.9, stack=["rust"], seniority="staff", posted_at=ref_now - timedelta(days=90))
ce_b = row(22, score=0.7, stack=["python", "sql"], seniority="mid", posted_at=ref_now)
few_skills = ResumeProfile(skills=["python", "sql"], seniority="mid", target_roles=["Engineer"], work_mode="remote")
cold_few, pers_few = personalize_rerank(few_skills, [ce_b, ce_a], top_n=5, now=ref_now)
cold_none, pers_none = personalize_rerank(None, [ce_b, ce_a], top_n=5, now=ref_now)
check(
    "cold start with <3 skills ranks by CE only and returns personalized=False",
    not pers_few and [r["id"] for r in cold_few] == [21, 22] and cold_few[0]["score"] == 0.9,
)
check(
    "cold start with None profile ranks by CE only and returns personalized=False",
    not pers_none and [r["id"] for r in cold_none] == [21, 22] and cold_none[0]["score"] == 0.9,
)

async def _test_extract_and_privacy():
    # Extraction failure returns None cleanly
    async def _boom(**_kwargs):
        raise RuntimeError("LLM unavailable")

    failed = await extract_resume_profile("some resume text" * 5, structured_fn=_boom)
    check("extraction failure returns None", failed is None)

    # Privacy test: sentinel in resume never appears in logs, stdout, stderr, retrieval query, or response
    import contextlib
    import app.main as main_mod

    sentinel = "CONFIDENTIAL_RESUME_SENTINEL_998877"
    resume_text = f"{sentinel} Senior Python and Postgres engineer with 6 years experience building APIs."

    class _ListHandler(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.DEBUG)
            self.messages: list[str] = []

        def emit(self, record):
            self.messages.append(self.format(record))

    handler = _ListHandler()
    root_logger = logging.getLogger()
    prev_level = root_logger.level
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(handler)

    orig_extract = main_mod.extract_resume_profile
    orig_embed = main_mod.embed_one
    orig_dense = main_mod.S.dense
    orig_lexical = main_mod.S.lexical
    orig_cross = main_mod.cross_rerank
    retrieval_queries: list[str] = []

    async def _fake_extract(_resume: str):
        return ResumeProfile(
            skills=["python", "postgres", "docker"],
            seniority="senior",
            years_experience=6,
            target_roles=["Backend Engineer"],
            work_mode="remote",
        )

    def _fake_embed(q: str):
        retrieval_queries.append(q)
        return [0.0] * 384

    def _fake_dense(_session, _vec, k=50):
        return [row(31, stack=["python", "postgres"], seniority="senior", posted_at=ref_now)]

    def _fake_lexical(_session, q: str, k=50):
        retrieval_queries.append(q)
        return [row(31, stack=["python", "postgres"], seniority="senior", posted_at=ref_now)]

    def _fake_cross(q: str, rows_in: list[dict], top_n: int = 30):
        retrieval_queries.append(q)
        out = []
        for r in rows_in[:top_n]:
            c = dict(r)
            c["score"] = 0.85
            out.append(c)
        return out

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    try:
        main_mod.extract_resume_profile = _fake_extract
        main_mod.embed_one = _fake_embed
        main_mod.S.dense = _fake_dense
        main_mod.S.lexical = _fake_lexical
        main_mod.cross_rerank = _fake_cross

        dummy_req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        # Bypass slowapi decorator wrapper by calling the wrapped function or hitting endpoint directly
        fn = getattr(main_mod.api_match, "__wrapped__", main_mod.api_match)
        body = main_mod.MatchRequest(resume=resume_text, top_k=5)
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            resp = await fn(dummy_req, body, session=None)
    finally:
        main_mod.extract_resume_profile = orig_extract
        main_mod.embed_one = orig_embed
        main_mod.S.dense = orig_dense
        main_mod.S.lexical = orig_lexical
        main_mod.cross_rerank = orig_cross
        root_logger.removeHandler(handler)
        root_logger.setLevel(prev_level)

    all_logs = "\n".join(handler.messages)
    resp_json = resp.model_dump_json()
    check(
        "resume text never appears in logs, stdout, stderr, retrieval, or response",
        sentinel not in all_logs
        and sentinel not in stdout_buf.getvalue()
        and sentinel not in stderr_buf.getvalue()
        and all(sentinel not in q for q in retrieval_queries)
        and sentinel not in resp_json
        and resp.personalized is True,
    )
    check(
        "retrieval query built from profile roles and skills",
        len(retrieval_queries) == 3
        and all("Backend Engineer" in q and "python" in q for q in retrieval_queries),
    )

asyncio.run(_test_extract_and_privacy())

print("\n" + ("ALL TESTS PASSED" if ok else "FAILURES PRESENT"))
sys.exit(0 if ok else 1)
