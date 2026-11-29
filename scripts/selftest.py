"""Logic tests that need no database and no API key.

Covers the two things most likely to be silently wrong: the fusion maths and
the ranking metrics. Run: python scripts/selftest.py
"""
import asyncio
from datetime import datetime, timedelta, timezone
import inspect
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
from app.llm import QuotaExhausted, RateLimiter, embed_batch, embed_one, structured
from app.rerank import cross_rerank
from app.schemas import BatchJobExtraction, IndexedJobExtraction, JobExtraction
from app.search import BM25Index, RRF_K, apply_filters, rrf, tokenize, tsrank
from app.sources import RawPosting, clean
from evals.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from evals.run_eval import (
    IndexedJudgement,
    JudgeCacheMismatch,
    ListwiseJudgement,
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

def _ij(idx: int, rel: int = 2) -> IndexedJudgement:
    return IndexedJudgement(index=idx, relevance=rel, reason=f"r{idx}")

parsed_ok = parse_listwise_judgements([_ij(2, 3), _ij(0, 1), _ij(1, 2)], 3)
check("listwise parse accepts shuffled indexes and orders by index", parsed_ok == [1, 2, 3])
check("listwise parse rejects missing index (short list)", parse_listwise_judgements([_ij(0), _ij(1)], 3) is None)
check("listwise parse rejects duplicate index", parse_listwise_judgements([_ij(0), _ij(0), _ij(2)], 3) is None)
check("listwise parse rejects out-of-range index", parse_listwise_judgements([_ij(0), _ij(1), _ij(3)], 3) is None)

async def _test_listwise_judge_call():
    captured: list[dict] = []

    async def _fake_judge_fn(model, system, user, schema, limiter=None):
        captured.append({"model": model, "user": user, "schema": schema, "limiter": limiter})
        payload_start = user.index("[\n")
        sent_items = __import__("json").loads(user[payload_start:])
        results = [
            IndexedJudgement(
                index=item["index"],
                relevance=3 if "H1B" in (item.get("visa") or "") else 1,
                reason="checked",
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
    user_txt = captured[0]["user"]
    check("judge input includes visa and intern_friendly without db id", '"visa"' in user_txt and '"intern_friendly"' in user_txt and '"id"' not in user_txt)

asyncio.run(_test_listwise_judge_call())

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

print("\n" + ("ALL TESTS PASSED" if ok else "FAILURES PRESENT"))
sys.exit(0 if ok else 1)
