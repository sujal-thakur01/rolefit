# RoleFit

Semantic job search and resume matching over Hacker News "Who is hiring" threads.

---

## What it does

I built a search engine that sits on top of the monthly "Ask HN: Who is hiring?" threads. You type what you are looking for in plain English, and it returns the most relevant job postings, ranked by a pipeline that goes from keyword matching all the way to a local cross-encoder that reads both your query and each posting together before scoring.

There is also a resume tab. You paste your resume in, and the app pulls out your skills, seniority, and target roles, queries the index with that, and then scores every result against your profile to surface a "why it fits" and "what's missing" for each one.

---

## 📐 Why I built this

I kept running into the same problem while looking for roles myself: the search on most job boards is keyword literal. You type "Go engineer" and you get postings where "Go" appears once in a bullet, buried under ten pages of React jobs. I wanted something that understood what I was actually looking for, not just what I typed.

HN hiring threads felt like the right source. The postings are written by engineers, the signal-to-noise is high, and there is no corporate resume filter. The challenge is that everyone formats their posting differently, so the first thing the system has to do is read each comment and extract a consistent schema before anything else can work.

---

## 🏗 Architecture

```mermaid
flowchart TD
    A["HN Algolia API\n(fetch threads)"] --> B["sources.py\nHTML cleanup"]
    B --> C["Content hash\n+ expiry check\n(60-day TTL)"]
    C -->|new or changed| D["LLM extraction\n(batched, Gemini API)\ntitle, stack, summary,\nseniority, work_mode..."]
    C -->|unchanged| Z["skip"]
    D --> E["BAAI/bge-small-en-v1.5\n384-dim embeddings\n(sentence-transformers)"]
    E --> F[("PostgreSQL 16\npgvector HNSW\n+ tsvector FTS")]

    G["User query"] --> H["Embed query\n(same model)"]
    G --> I["Tokenize\n(BM25Okapi in-memory)"]

    H --> J["Dense retrieval\n(pgvector cosine, top 50)"]
    I --> K["Lexical retrieval\n(BM25, top 50)"]

    J --> L["Reciprocal Rank Fusion\nscore = Σ 1/(60 + rank)"]
    K --> L

    L --> M["cross-encoder/ms-marco-MiniLM-L-6-v2\n(scores top 30 pairs locally)"]
    M --> N["Top 10 results"]

    O["Resume text"] --> P["Gemini API\nResumeProfile extraction\nskills, seniority, target roles"]
    P --> Q["Build query\nfrom profile"]
    Q --> H
    Q --> I
    M --> R["Personalised rerank\nW_CE=0.55, W_skill=0.25,\nW_seniority=0.10, W_recency=0.10"]
    R --> S["Top 8 matches\nwhy_it_fits + whats_missing"]
```

---

## 📊 Results

I evaluated six retrieval arms on the same 15 queries. For each query, the top 10 from every arm are pooled, every document in that pool is graded 0 to 3 by an LLM, and all arms are scored against the same labels. This is standard IR pooling with an LLM in place of human assessors.

> [!IMPORTANT]
> The judge model and the `llm_rerank` arm are both `gemini-3.5-flash-lite`. The judge grading the arm it also powers means that arm's numbers are flattering. The `ce_rerank` arm uses a local cross-encoder and is not affected by this.

![Retrieval quality chart](docs/results.png)

| Arm | recall@10 | nDCG@10 | MRR@10 |
|---|---|---|---|
| tsrank (Postgres FTS) | 0.158 | 0.247 | 0.433 |
| BM25 (lexical) | 0.423 | 0.584 | 0.747 |
| dense (pgvector) | 0.479 | 0.629 | 0.778 |
| hybrid (BM25 + dense, RRF) | 0.502 | 0.695 | 0.865 |
| hybrid + ce_rerank | 0.601 | 0.805 | 0.933 |
| hybrid + llm_rerank | 0.654 | 0.889 | 1.000 |

All numbers are from `evals/results/metrics.json`. Queries: 15. Judge model: `gemini-3.5-flash-lite`.

---

## ⏱ Latency

`/api/search` in `rerank` mode (hybrid retrieval + cross-encoder reranking, top 10), measured over 45 requests after a 15-request warmup round, all inside Docker on the same machine.

![Latency chart](docs/latency.png)

| | p50 | p95 | p99 |
|---|---|---|---|
| Client (ms) | 178.8 | 210.6 | 219.5 |
| Server (ms) | 176.0 | 207.0 | 216.2 |

Hardware: Apple M4 Pro, 12 cores, Docker (aarch64), ~7.75 GiB VM memory limit.
All numbers from `evals/results/latency.json`.

---

## How it works

### Ingestion

The ingest pipeline fetches the most recent "Ask HN: Who is hiring?" threads from the HN Algolia API, cleans the HTML comments, and passes them to the Gemini API in batches of 10. The LLM reads each raw comment and writes back a strict Pydantic schema: title, company, location, work mode, seniority, stack, two-sentence summary, and a boolean for whether it is actually a job posting at all. Postings that have not changed since the last run are skipped by comparing a SHA-256 hash of the raw text. Each posting gets a 60-day expiry set at ingest time. The full ingest of 2,426 fetched postings, including LLM extraction and embedding, took 1,678.7 seconds (about 28 minutes). That resulted in 2,349 total indexed postings, of which 447 were active at eval time and 1,902 had expired.

### Retrieval

Two retrieval arms run in parallel. The dense arm embeds your query with the same `BAAI/bge-small-en-v1.5` model used at index time and does a cosine nearest-neighbour search using the pgvector HNSW index. The lexical arm runs BM25Okapi over an in-memory index built from each posting's title, company, stack, summary, location, and visa text. The two ranked lists are fused with Reciprocal Rank Fusion using the standard `k=60` constant. I use rank-based fusion rather than adding raw scores because cosine similarity and BM25 scores sit on completely different scales.

### Reranking

The fused top 50 candidates go to the cross-encoder. It reads every (query, posting) pair together — not independently as the bi-encoder did — which is slower but much more accurate at deciding which one is actually relevant. It scores the top 30 candidates and the top 10 go to the user. The model is `cross-encoder/ms-marco-MiniLM-L-6-v2`, running locally inside Docker with no external API call. The eval also ran an LLM reranker arm for comparison (see the results table above).

### Personalisation

When you use the resume tab, the resume text goes to the Gemini API once to extract a `ResumeProfile`: target roles, skills, seniority, and preferences. That profile builds a retrieval query and also drives a second reranking pass on top of the cross-encoder results. The final score is a weighted sum: cross-encoder score (0.55), skill overlap with the job's stack (0.25), seniority match (0.10), and posting recency with a 30-day half-life (0.10). These weights are fixed and were not tuned on data. The resume text is held in memory for the duration of that request and written nowhere.

### Evaluation

The eval harness pools the top 10 from all six retrieval arms for each of 15 queries, grades every document in that pool 0 to 3 using the Gemini API at temperature 0, and computes nDCG@10, MRR@10, and recall@10 for each arm against the shared grades. After the eval, 27 judgements were checked by a second LLM (Claude Sonnet 4.6 Thinking, not a human) and agreement was 0.74 on a relevant / not-relevant binary collapse. The eval writes `evals/results/sample_to_check.csv` for anyone who wants to grade the sample by hand instead.

---

## 🚀 Quick start

```bash
cp .env.example .env        # add OPENAI_API_KEY pointing at a Gemini-compatible endpoint
docker compose up -d        # starts Postgres 16 with pgvector and the FastAPI app

# ingest (the full run takes about 28 minutes; use --cap 100 to test first)
docker compose exec api python -m app.ingest

# the UI is at http://localhost:8000
```

The ingest command fetches the last 6 HN hiring threads by default. Add `--threads N` to fetch more. The app warms up the BM25 index, embedding model, and cross-encoder on startup, so the first request after a fresh start may be a few seconds slower than the numbers in the latency table above.

---

## ⚠️ Limits

**Small eval.** The numbers in the results table come from 15 queries judged by an LLM. That is small enough that a few queries going well or badly can move the aggregates noticeably.

**Conflict of interest in the LLM arm.** The judge and the `llm_rerank` arm both use `gemini-3.5-flash-lite`. A model grading its own outputs tends to be generous. The `ce_rerank` arm uses a completely separate local model and does not have this problem.

**Pooled recall, not full recall.** The recall figures are measured against what the arms themselves surfaced, not against the whole index. If none of the six arms retrieved a highly relevant job, it is invisible to the eval.

**Small active set.** The eval covered 2,350 indexed postings, but live search only serves the 447 that were active (not expired) at the time. Most postings expire within 60 days of their HN thread.

**Agreement checked by a second LLM.** The 74% agreement rate on 27 rows was produced by Claude Sonnet 4.6 Thinking, not by a human grading the sample manually.

**Personalisation weights are fixed.** The W_CE = 0.55, W_skill = 0.25, W_seniority = 0.10, W_recency = 0.10 combination in `personalize.py` was chosen manually and has never been evaluated. There is no data showing it beats any other weighting.

**Resume goes to Gemini.** The profile extraction step sends your resume text to the Gemini API. RoleFit does not store or log it on its side, but the API call does leave the local machine.

**A real failure case.** Query `q06` ("data engineer building pipelines over Postgres and Kafka") is the worst result in the eval. The highest grade any arm returned in its top 10 was 2 out of 3; there were no grade-3 "strongly relevant" results in the entire pooled candidate set of 26 documents. Nine of those 26 were grade 0. This means the pool did not contain a single posting that the judge considered a strong match for the query. The index covers data engineering roles but may not have had an active Postgres-and-Kafka-specific role at the time of the eval run. This kind of sparse-results failure is not visible in the nDCG or MRR numbers because those metrics normalise against whatever the best available grade is in the pool.

---

## 🛠 Tech stack

| Layer | What I used |
|---|---|
| Language | Python 3.12 |
| Web framework | FastAPI + Uvicorn |
| Database | PostgreSQL 16 with the pgvector extension |
| Vector index | HNSW (via pgvector) |
| Full text search | Postgres tsvector + GIN index |
| Lexical retrieval | BM25Okapi in-memory (rank_bm25) |
| Embedding model | BAAI/bge-small-en-v1.5 (384 dim, sentence-transformers) |
| Cross-encoder | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM (extract + rerank) | Gemini API via OpenAI-compatible endpoint |
| ORM | SQLAlchemy 2.0 |
| Rate limiting | slowapi (per-IP) |
| Containers | Docker Compose |

---

## Layout

```
app/
  config.py      settings and env vars
  db.py          engine, DDL, tsvector column, HNSW index
  sources.py     HN Algolia fetch and HTML cleanup
  schemas.py     Pydantic contracts for extraction, search, and reranking
  llm.py         OpenAI-compatible wrapper: retries, rate limiting, batching
  ingest.py      fetch → extract → embed → upsert
  search.py      dense, BM25, RRF fusion, filters
  rerank.py      cross-encoder and LLM reranking with why_it_fits / whats_missing
  personalize.py resume extraction, profile-to-query, weighted rerank
  main.py        FastAPI app: routes, rate limits, CORS, input caps

evals/
  metrics.py     nDCG@k, recall@k, MRR@k — pure functions
  run_eval.py    pooled judging harness
  queries.json   15 eval queries
  results/       metrics.json, latency.json, judgements.json, run logs

scripts/
  selftest.py    logic tests (no DB or API key needed)
  bench.py       latency measurement
  make_charts.py generates docs/results.png and docs/latency.png
```

---

## Screenshots

> **TODO:** Add two screenshots of the running app:
> - `docs/screenshot-search.png` — search results page
> - `docs/screenshot-match.png` — resume match tab showing why-it-fits and whats-missing
>
> Both files should go in the `docs/` folder and the image references below will then render automatically.

<!-- Uncomment once the screenshots exist:
![Search results](docs/screenshot-search.png)
![Resume match](docs/screenshot-match.png)
-->
