"""Retrieval. Four arms so the eval can compare them honestly.

  dense   - pgvector cosine over the composed embedding document
  lexical - in-memory BM25Okapi over all rows (title, company, stack, summary, location, visa)
  hybrid  - the two fused with Reciprocal Rank Fusion
  rerank  - hybrid, then cross-encoder (or LLM for eval) scores the top candidates
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re

from rank_bm25 import BM25Okapi
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.ingest import is_expired

RRF_K = 60  # standard constant, damps the influence of top-1 in either list

_TOKEN_RE = re.compile(r"\.[a-z0-9]+|[a-z0-9]+(?:\.[a-z0-9]+)+|[a-z]+[+#]+|[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that keeps tech tokens like c++, c#, node.js, .net."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _row_bm25_text(row: dict) -> str:
    stack = row.get("stack") or []
    stack_str = stack if isinstance(stack, str) else " ".join(str(s) for s in stack if s)
    parts = [
        row.get("title") or "",
        row.get("company") or "",
        stack_str,
        row.get("summary") or "",
        row.get("location") or "",
        row.get("visa") or "",
    ]
    return " ".join(p for p in parts if p)


@dataclass
class Candidate:
    id: int
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    row: dict = field(default_factory=dict)


SELECT_COLS = """
    id, title, company, location, work_mode, seniority, stack, comp,
    summary, intern_friendly, posted_at, source_id, embed_text
"""

BM25_SQL = text(
    f"""
    SELECT {SELECT_COLS}, visa, is_job_posting, expires_at
    FROM jobs
    ORDER BY id
    """
)

DENSE_SQL = text(
    f"""
    SELECT {SELECT_COLS}, 1 - (embedding <=> CAST(:qvec AS vector)) AS score
    FROM jobs
    WHERE embedding IS NOT NULL
      AND is_job_posting
      AND (:include_expired OR expires_at IS NULL OR expires_at > now())
    ORDER BY embedding <=> CAST(:qvec AS vector)
    LIMIT :k
    """
)

TSRANK_SQL = text(
    f"""
    SELECT {SELECT_COLS},
           ts_rank_cd(search_doc, websearch_to_tsquery('english', :q)) AS score
    FROM jobs
    WHERE search_doc @@ websearch_to_tsquery('english', :q)
      AND is_job_posting
      AND (:include_expired OR expires_at IS NULL OR expires_at > now())
    ORDER BY score DESC
    LIMIT :k
    """
)


class BM25Index:
    """In-memory BM25Okapi index built over all rows; filters applied at query time."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = [dict(r) for r in rows]
        corpus = [tokenize(_row_bm25_text(r)) for r in self.rows]
        if self.rows and any(corpus):
            self._bm25: BM25Okapi | None = BM25Okapi(corpus)
        else:
            self._bm25 = None

    def search(
        self,
        q: str,
        k: int = 50,
        include_expired: bool = False,
        now: datetime | None = None,
    ) -> list[dict]:
        if self._bm25 is None or not q.strip():
            return []
        q_tokens = tokenize(q)
        if not q_tokens:
            return []

        check_now = datetime.now(timezone.utc) if now is None else now
        scores = self._bm25.get_scores(q_tokens)
        scored: list[tuple[float, int]] = []
        for idx, row in enumerate(self.rows):
            if not row.get("is_job_posting", True):
                continue
            if not include_expired and is_expired(row.get("expires_at"), now=check_now):
                continue
            doc_freq = self._bm25.doc_freqs[idx]
            if not any(t in doc_freq for t in q_tokens):
                continue
            scored.append((float(scores[idx]), idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        out = []
        for score, idx in scored[:k]:
            row = dict(self.rows[idx])
            row["score"] = score
            out.append(row)
        return out


_bm25_index: BM25Index | None = None


def _rows(result) -> list[dict]:
    return [dict(r._mapping) for r in result]


def build_bm25(session: Session) -> BM25Index:
    """Build the in-memory BM25 index over ALL rows in jobs."""
    global _bm25_index
    rows = _rows(session.execute(BM25_SQL))
    _bm25_index = BM25Index(rows)
    return _bm25_index


def dense(
    session: Session, qvec: list[float], k: int = 50, include_expired: bool = False
) -> list[dict]:
    return _rows(
        session.execute(
            DENSE_SQL,
            {"qvec": str(qvec), "k": k, "include_expired": include_expired},
        )
    )


def lexical(
    session: Session | None, q: str, k: int = 50, include_expired: bool = False
) -> list[dict]:
    idx = _bm25_index
    if idx is None:
        if session is None:
            return []
        idx = build_bm25(session)
    return idx.search(q, k=k, include_expired=include_expired)


def tsrank(
    session: Session, q: str, k: int = 50, include_expired: bool = False
) -> list[dict]:
    if not q.strip():
        return []
    return _rows(
        session.execute(
            TSRANK_SQL,
            {"q": q, "k": k, "include_expired": include_expired},
        )
    )


def rrf(dense_rows: list[dict], lexical_rows: list[dict], k: int = 50) -> list[dict]:
    """Reciprocal Rank Fusion.

    score(d) = sum over lists of 1 / (RRF_K + rank_in_that_list)

    Rank based rather than score based on purpose. Cosine similarity and
    ts_rank_cd are on completely different scales and neither is calibrated,
    so adding or averaging the raw numbers lets whichever has the wider range
    dominate. Ranks are comparable by construction.
    """
    acc: dict[int, Candidate] = {}

    for rank, row in enumerate(dense_rows, start=1):
        c = acc.setdefault(row["id"], Candidate(id=row["id"], score=0.0, row=row))
        c.dense_rank = rank
        c.score += 1.0 / (RRF_K + rank)

    for rank, row in enumerate(lexical_rows, start=1):
        c = acc.setdefault(row["id"], Candidate(id=row["id"], score=0.0, row=row))
        c.lexical_rank = rank
        c.score += 1.0 / (RRF_K + rank)
        if not c.row:
            c.row = row

    ordered = sorted(acc.values(), key=lambda c: c.score, reverse=True)[:k]
    out = []
    for c in ordered:
        row = dict(c.row)
        row["score"] = round(c.score, 6)
        row["dense_rank"] = c.dense_rank
        row["lexical_rank"] = c.lexical_rank
        out.append(row)
    return out


def apply_filters(
    rows: list[dict],
    work_mode: str | None = None,
    intern_only: bool = False,
) -> list[dict]:
    """Post filter rather than pre filter.

    Filtering inside the SQL would shrink the candidate pool before fusion and
    make the two lists disagree on what they were ranking. Candidate pools here
    are small enough (<= 50 each) that post filtering costs nothing.
    """
    out = rows
    if work_mode:
        out = [r for r in out if (r.get("work_mode") or "") == work_mode]
    if intern_only:
        out = [r for r in out if r.get("intern_friendly")]
    return out
