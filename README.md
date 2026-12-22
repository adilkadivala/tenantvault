# TenantVault: multi-tenant RAG with hybrid search + GraphRAG-lite

A multi-tenant retrieval-augmented generation service. Each tenant uploads PDF, Markdown or HTML
documents into an isolated workspace and asks questions. Answers stream back with inline
citations to the source chunks. Retrieval combines Okapi BM25 and dense vectors through
reciprocal rank fusion, reranks with a cross-encoder, and can walk a knowledge graph that Claude
extracts at ingestion. A LangGraph router picks vector, graph or both for each question.

**Live demo:** _not deployed yet (see [Deploy](#deploy))_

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

### Tests

```bash
docker compose up -d db
uv run pytest
```

The 36 tests use a throwaway `rag_test` database, a deterministic fake LLM and hash embeddings,
so they need no network and no API key. `tests/test_isolation.py` is the cross-tenant leak suite:

- tenant B's query never returns tenant A's chunks;
- BM25, vector and graph retrievers are scoped, and the same calls *do* find the data for tenant
  A, so the test is not vacuous;
- `GET`/`DELETE` on another tenant's document returns 404, the same as a missing document;
- raw SQL with no tenant set returns zero rows from every tenant table (fail closed);
- an `UPDATE` across tenants touches 0 rows, and an `INSERT` stamped with another tenant's id
  violates the `WITH CHECK` policy;
- the tenant setting does not leak to the next user of a pooled connection;
- the app's DB role is neither superuser nor `BYPASSRLS`. The app also checks this at startup and
  refuses to serve if it fails.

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

## Design decisions & interview talking points

Many of these follow *Cracking RAG and GraphRAG System Design Interviews*, *Multi-Tenant RAG with
System Architecture* and *Embedding Engineering* (in `../../learn/`).

### Tenant isolation: pool model with Postgres RLS

- **Silo, bridge or pool?** Separate databases per tenant (silo) give the strongest isolation but
  cost one database per tenant. Schema-per-tenant (bridge) makes migrations N times harder. This
  service uses the **pool** model: shared tables with `tenant_id` and RLS. That fits many small
  tenants. A regulated tenant could move to a silo later without changing the code, because the
  code never filters by tenant itself.
- **One enforcement point.** `tenant_conn()` is the only way to reach tenant data. The policies
  use `NULLIF(current_setting('app.tenant_id', true), '')::uuid`, so a missing setting gives
  NULL and matches nothing: the system fails closed. `set_config(…, true)` is transaction-local,
  so a pooled connection cannot carry tenant A's setting into tenant B's request.
- **`FORCE ROW LEVEL SECURITY` and a non-superuser role.** Superusers and table owners bypass RLS
  by default. The app connects as `rag_app` (NOSUPERUSER, NOBYPASSRLS), and startup asserts
  this. Migrations run as a separate owner role.
- **"What if a policy is accidentally `USING (true)`?"** The leak suite runs the same queries for
  both tenants and checks for a cross-tenant leak, so that regression fails CI. Remediation:
  revert the policy, check the audit logs for affected requests, rotate keys, and notify the
  affected tenants.
- **The vector-filter trap.** If you take the global top-K neighbours and then filter by tenant
  (post-filtering), a tenant that owns 0.5% of the corpus gets close to zero results. Pre-filtering
  an HNSW graph breaks the graph walk. This service uses pgvector 0.8's
  `hnsw.iterative_scan = relaxed_order`: the scan continues until enough rows pass the RLS
  filter, then re-sorts. At larger scale the next step is partial indexes or partitions per large
  tenant.
- **Per-tenant statistics.** BM25 IDF and average document length are computed under RLS, so
  each tenant gets its own statistics. One tenant's corpus never changes another tenant's
  ranking, and the statistics reveal nothing about other tenants' term distributions.
- **API keys.** The keys are 256-bit random tokens, so plain SHA-256 is enough: a slow KDF only
  matters for low-entropy passwords. Only the hash and an 8-character prefix are stored. An
  unknown key and a key for another tenant's document both give the same 401 or 404, so the API
  reveals nothing about other tenants.

### Ingestion

- **Background jobs in Postgres** (`jobs` table, `FOR UPDATE SKIP LOCKED`) instead of
  Celery/Redis. One less moving part, jobs survive restarts, and the same claim query works with
  several workers. Jobs stuck in `running` for more than 10 minutes are claimed again. Parse
  errors fail permanently; other errors retry up to 3 times. The worker itself runs under
  `tenant_conn`, so background code gets no isolation exemption.
- **Chunking.** The *recursive* strategy uses LangChain's markdown-aware splitter (700 characters,
  100 overlap) and tracks section and page offsets for citations. The *semantic* strategy embeds
  each sentence and cuts where the distance between neighbouring sentences is in the top 15%,
  with minimum and maximum sizes. Semantic chunks follow topic boundaries in prose. Recursive
  chunks are more predictable for tables and lists.
- **Contextual chunk headers.** The embedding input is `filename > section` + text. The LLM sees
  the raw text. This helps chunks like "it was replaced in March" match the right entity.
- **Idempotency.** Each upload gets a SHA-256 content hash, unique per tenant. A retry deletes
  the document's chunks before rebuilding them.

### Embeddings: fastembed (local ONNX) over Voyage AI

Claude has no embedding endpoint, so the choice was between Voyage AI (Anthropic's recommended
partner) and a local model. This service uses **`BAAI/bge-small-en-v1.5` (384 dimensions) via
fastembed** because:

- there is no second vendor key and no per-token embedding cost on a public demo;
- tenant text never leaves the process for embedding (a common enterprise requirement);
- ONNX Runtime needs no torch, so the image stays small, and the models are built into the image;
- query and passage embedding use the model's asymmetric prefixes (`query_embed` / `passage_embed`).

The trade-off: `voyage-3` scores higher on hard domain retrieval, and local embedding makes
ingestion CPU-bound. **Changing the embedding model means re-embedding every tenant,** because
vectors from different models do not share a space. So the model is a deployment setting, not a
per-tenant setting, and the column dimension is fixed in the migration.

### Retrieval

- **Real BM25 inside Postgres.** `ts_rank` has no IDF and no length normalisation, so it is not
  BM25. `BM25_SQL` in `app/retrieval.py` computes Okapi BM25 (k1 = 1.2, b = 0.75). It takes term
  frequency from tsvector positions, document frequency from GIN-indexed `@@` matches, and the
  average chunk length from a stored `doc_len`. Everything stays in one database under RLS.
- **RRF instead of score blending.** BM25 scores and cosine similarities are on different
  scales. RRF uses only ranks, so no calibration is needed, and k = 60 limits how much one
  retriever's top rank can dominate. The same fusion merges the lists from multiple queries.
- **Multi-query.** Haiku writes up to 3 rewrites (expands acronyms, splits multi-part questions).
  Each rewrite runs through both retrievers, and RRF rewards chunks that several of them find.
- **Reranker.** The default cross-encoder (ms-marco-MiniLM-L-6) runs locally in about 50 ms for
  20 candidates and costs nothing. `reranker=claude` sends the same candidates to Haiku with
  structured output, as a quality comparison.
- **Graph slots bypass the reranker.** See the eval: in a multi-hop chain the bridge passage
  rarely resembles the question, so the reranker would drop it.

### GraphRAG-lite

- At ingestion, Haiku 5.5 extracts entities and directed relations with structured output
  (JSON schema), in batches of 6 chunks. Each relation stores the `chunk_id` it came from, so
  every graph fact can be cited. Entities are de-duplicated per tenant by normalised name.
- At query time the graph route matches the question's entities with pg_trgm similarity, walks 2
  hops with a recursive CTE, and ranks the evidence chunks by `Σ 1/(1 + hop)`.
- **What this leaves out of full GraphRAG** (Microsoft style): community detection and community
  summaries for global ("what are the main themes") questions, and embedding-based entity
  resolution. Both would be the next steps. Local, entity-centred search covers the multi-hop
  "who / what connects to what" questions, which is where vector-only RAG fails.
- **Router.** The LangGraph conditional edge sends a question to `hybrid`, `graph` or both. Both
  branches run in parallel in the same step and join at `fuse_rerank`. If the router picks
  `graph` but finds no entities, the route is widened to `both`. If the analysis call fails (API
  error, timeout, missing key), the route defaults to `both` with no rewrites. A failed Claude
  rerank keeps the RRF order.

### Generation

- **Grounding contract.** Only the numbered context may be used. Every factual sentence ends in
  `[n]`. Graph facts carry the source number of their chunk, so a chain of reasoning cites each
  step. Insufficient context gives one fixed refusal sentence, which the API detects and flags
  (`done.refused`). With no context at all, the API refuses without calling the model.
- **Prompt injection.** Retrieved text is treated as untrusted data. The system prompt says that
  instructions inside the context must not be followed.
- **Prompt caching.** The system prompt is about 730 tokens (above the 512-token cache minimum), byte-stable, contains no tenant data
  and has an explicit `cache_control` breakpoint. Every query from every tenant reuses that
  prefix, at 0.05× input price on Sonnet 5.5. The volatile context and question come after the
  breakpoint. The Haiku extraction prompt is cached the same way, which matters when one document
  needs 10 extraction calls in a row.
- **Model choice.** Sonnet 5.5 at `effort=low` handles the answers: grounded short answers gain
  little from deep thinking, and low effort cuts time to first token. Haiku 5.5 handles the
  high-volume structured calls (about 20× cheaper). Sonnet requests opt into server-side refusal
  fallbacks (`fallbacks: "default"`), so a false-positive safety decline is retried on a
  fallback model instead of failing the request.
- **Cost attribution.** Each call's `usage` (input, output, cache read and cache write tokens)
  is priced per model and added to `usage_daily` per tenant. This feeds the spend cap and could
  feed showback or chargeback reports.

### What changes at scale

- Move the rate limiter to Redis (a sliding window in a Lua script) so limits are global across
  replicas.
- Run ingestion workers as a separate process group. The claim query already supports this.
- Use per-tenant HNSW partial indexes or partitions for very large tenants, and move noisy
  tenants to their own pool or database (the bridge or silo model).
- Batch graph extraction through the Message Batches API at 50% cost, because ingestion is not
  latency-sensitive.
- Add global GraphRAG (community summaries), an answer cache keyed on (tenant, normalised
  question, corpus version), and online evals that sample production queries.

## Deploy

_Pending host choice._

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
