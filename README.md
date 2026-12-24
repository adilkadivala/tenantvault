# TenantVault: multi-tenant RAG with hybrid search + GraphRAG-lite

A multi-tenant retrieval-augmented generation service. Each tenant uploads PDF, Markdown or HTML
documents into an isolated workspace and asks questions. Answers stream back with inline
citations to the source chunks. Retrieval combines Okapi BM25 and dense vectors through
reciprocal rank fusion, reranks with a cross-encoder, and can walk a knowledge graph that Claude
extracts at ingestion. A LangGraph router picks vector, graph or both for each question.

**Live demo:** _not deployed yet_

Stack: Python 3.12, FastAPI, LangGraph, LangChain text splitters, Anthropic SDK
(`claude-sonnet-5-5` for answers, `claude-haiku-5-5` for routing, rewriting and graph extraction),
Postgres 17 + pgvector, fastembed (ONNX) for embeddings and the cross-encoder.

## Architecture

```mermaid
flowchart LR
  subgraph Client
    UI[Web UI<br/>upload + chat]:::c
    API[API client]:::c
  end

  subgraph FastAPI
    AUTH[API key -> tenant<br/>sha256 lookup]
    GUARD[Rate limits<br/>spend cap<br/>upload limits]
    DOCS[POST /documents<br/>GET /documents/:id/status]
    Q[POST /query<br/>SSE stream]
  end

  subgraph Ingestion["Ingestion worker (asyncio, Postgres job queue)"]
    P[Parse<br/>PDF / MD / HTML]
    CH[Chunk<br/>recursive or semantic]
    EMB[Embed<br/>bge-small-en-v1.5]
    GX[Graph extraction<br/>Claude Haiku 5.5]
  end

  subgraph LangGraph["Query graph (LangGraph)"]
    AN[analyze<br/>Haiku: route, rewrites, entities]
    HY[hybrid<br/>multi-query x BM25 + vector -> RRF]
    GR[graph<br/>entity match -> 2-hop walk]
    RR[fuse_rerank<br/>cross-encoder + reserved graph slots]
    GEN[generate<br/>Sonnet 5.5, cached system prompt,<br/>inline citations or refusal]
  end

  subgraph PG["Postgres + pgvector (RLS on every tenant table)"]
    T[(tenants)]
    D[(documents)]
    C[(chunks<br/>vector + tsvector)]
    E[(entities / relations)]
    J[(jobs)]
    U[(usage_daily)]
  end

  UI --> AUTH
  API --> AUTH
  AUTH --> GUARD
  GUARD --> DOCS
  GUARD --> Q
  DOCS -- enqueue --> J
  J -- SKIP LOCKED --> P --> CH --> EMB --> C
  CH --> GX --> E
  Q --> AN
  AN -- vector --> HY
  AN -- graph --> GR
  AN -- both --> HY & GR
  HY --> RR
  GR --> RR
  RR --> GEN
  HY -.-> C
  GR -.-> E
  GEN -. tokens, sources, route .-> UI
  GEN -. cost .-> U
  classDef c fill:#e3f0ec,stroke:#1f6f5c
```

Every tenant query and write runs inside `tenant_conn()` (`app/db.py`). That function opens a
transaction and calls `set_config('app.tenant_id', …, true)`. Postgres row-level security
policies on `documents`, `chunks`, `entities` and `relations` compare each row to that setting.
No retrieval query has a `WHERE tenant_id = …` clause: isolation lives in one place.

### Request flow for `POST /query`

1. **Auth:** the bearer key is hashed with SHA-256 and looked up in `tenants`.
2. **Guards:** sliding-window rate limits per tenant (and one shared limit for the public demo
   key), then the daily spend cap from `usage_daily`.
3. **analyze** (Haiku 5.5, structured output): picks a route (`vector` | `graph` | `both`), writes
   up to 3 query rewrites, and lists the named entities. The UI can force a route.
4. **hybrid:** runs BM25 and vector search for the original question and each rewrite in
   parallel, then fuses all lists with RRF (k = 60).
5. **graph:** fuzzy-matches the question's entities (pg_trgm) and walks 2 hops with a recursive
   CTE. It returns facts such as `Platform team -[built]-> Aurora (source [3])` and the chunks
   they came from.
6. **fuse_rerank:** the cross-encoder (ms-marco-MiniLM-L-6) reranks the hybrid candidates.
   Graph evidence chunks get reserved slots on top of the reranked top-N.
7. **generate** (Sonnet 5.5, streamed): uses only the numbered context and cites `[n]` after each
   claim. When the context is insufficient it returns a fixed refusal sentence. When nothing is
   retrieved it refuses without calling the model.

The SSE stream emits `route`, `graph`, `sources`, `token`, `done` (with cited source numbers,
refusal flag and token usage) and `error` events.

## API

| Method | Path | Notes |
|---|---|---|
| `POST` | `/tenants` | `{"name": "..."}` → `{tenant_id, api_key}`. The key is shown once; only its hash is stored. Public signup is IP-rate-limited; `X-Admin-Token` bypasses the limit. |
| `POST` | `/documents` | multipart `file` (+ `chunking=recursive\|semantic`). Returns `202 {document_id, status_url}`. Identical content is de-duplicated per tenant. |
| `GET` | `/documents` | Lists the tenant's documents. |
| `GET` | `/documents/{id}/status` | `queued → processing (parsing / chunking / embedding / extracting_graph) → ready \| failed`, with chunk, entity and relation counts. |
| `DELETE` | `/documents/{id}` | Right to erasure: chunks, vectors and relations cascade, and orphaned entities are removed. |
| `POST` | `/query` | `{"question", "mode": "auto\|vector\|graph\|both", "reranker": "cross-encoder\|claude\|none"}` → `text/event-stream`. |
| `GET` | `/health` | DB status, model names, today's spend against the cap. |
| `GET` | `/me` | The calling tenant and its spend today. |

Authenticate with `Authorization: Bearer <key>` or `X-API-Key: <key>`.

```bash
KEY=$(curl -s -X POST localhost:8000/tenants -H 'content-type: application/json' -d '{"name":"acme"}' | jq -r .api_key)
curl -s -X POST localhost:8000/documents -H "Authorization: Bearer $KEY" -F file=@handbook.pdf -F chunking=semantic
curl -N -X POST localhost:8000/query -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"question":"Who approves production changes?"}'
```

## Run locally

Requires Docker and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY (or set LLM_MODE=fake to run without one)
docker compose up -d db       # Postgres 17 + pgvector on localhost:5446
uv sync
uv run uvicorn app.main:app --reload
```

Open <http://localhost:8000>. On first start the app runs the migrations and creates the
restricted `rag_app` database role. It also seeds the read-only demo tenant from `demo_data/`
(a fictional company). The first start downloads the two ONNX models (about 200 MB).

Full stack in Docker: `docker compose --profile full up --build`.

### Offline eval

```bash
uv run python -m scripts.eval -k 3                  # hit@k, MRR, evidence recall per retriever config
uv run python -m scripts.eval -k 3 --faithfulness 6 # + generate answers and judge them with Haiku
```

The golden set (`scripts/eval_golden.json`) has 9 single-hop and 4 multi-hop questions over the
demo corpus, plus 2 out-of-scope questions that must be refused. A multi-hop question counts as
a hit only when **all** of its evidence passages are retrieved.

Results at k = 3. This run used the fake LLM: no query rewrites, and graph extraction from
capitalised-word co-occurrence instead of Claude.

| config | single-hop hit@3 | multi-hop hit@3 | MRR | evidence recall |
|---|---|---|---|---|
| BM25 only | 1.00 | 0.25 | 1.00 | 0.88 |
| dense only | 0.89 | 0.25 | 0.79 | 0.81 |
| hybrid (RRF) | 0.89 | 0.25 | 0.85 | 0.81 |
| hybrid + cross-encoder | 1.00 | 0.25 | 1.00 | 0.88 |
| full (router + graph) | 1.00 | **0.75** | 1.00 | 0.96 |

The table shows the main GraphRAG point. Reranking fixes ordering, but in multi-hop questions
the bridge passage is not similar to the question, so only the graph walk retrieves it. The
corpus is small (about 20 chunks), so treat these numbers as a smoke test, not a benchmark.

## Public demo guards

| Guard | Default | Where |
|---|---|---|
| Upload size | 5 MB. ASGI middleware rejects a larger `Content-Length` before reading the body and cuts off chunked bodies at the limit, so oversized uploads never reach the multipart parser or the disk. JSON bodies are capped at 64 KB. | all `POST` routes |
| PDF pages | 60 | parser |
| Documents per tenant | 20 | `POST /documents` |
| Tenants | 500 total; signup 3/hour per IP. The IP is the TCP peer, or the header named in `CLIENT_IP_HEADER` (`fly-client-ip` on Fly.io). `X-Forwarded-For` is never trusted, because clients can forge it. | `POST /tenants` |
| Query rate | 10/min per tenant; 30/min shared by all users of the demo key | `POST /query` |
| Upload rate | 10/hour per tenant | `POST /documents` |
| Spend cap | $3/day global; $0.50/day per tenant; $2/day for the shared demo tenant, which serves every visitor. Costs come from real `usage` token counts priced per model. | before each query and each graph-extraction batch |
| Demo tenant | Read-only shared tenant with a public key | seeded at startup |
| Graph extraction | First 60 chunks per document | ingestion |

When the cap is reached, queries return 429. Ingestion still finishes: the document stays
searchable by BM25 and vectors, and the status `error` field says the graph build stopped early.
The same applies when Claude is unreachable during graph extraction (an API error, a rate limit
or a missing key). Ingestion never fails because of an LLM call.

## Project layout

```
app/
  main.py          FastAPI routes, SSE, demo seeding, lifespan (migrate → pool → warmup → worker)
  db.py            pools, migrations, tenant_conn() = the isolation choke point
  schema.sql       tables, indexes, RLS policies
  security.py      API keys, tenant auth
  guards.py        rate limiter, spend ledger and cap
  embeddings.py    fastembed embeddings + cross-encoder (hash embedder for tests)
  llm.py           all Claude calls (+ FakeLLM)
  retrieval.py     vector, BM25 (SQL), RRF, graph walk
  pipeline.py      LangGraph query graph
  ingest/          parsers, chunking, background worker
  static/          UI (vanilla JS)
demo_data/         fictional company docs for the demo tenant
scripts/eval.py    offline retrieval + faithfulness eval
tests/             pytest (isolation, API, units)
```
