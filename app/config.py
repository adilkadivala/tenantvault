"""Runtime configuration. Every knob is an env var so the demo and local dev share one code path."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Database -----------------------------------------------------------------
    # Owner/admin connection: runs migrations and creates the restricted app role.
    database_url: str = "postgresql://postgres:postgres@localhost:5446/rag"
    # Restricted, non-superuser, no-BYPASSRLS role used for every request.
    # If unset it is derived from database_url with user `app_db_user` / `app_db_password`.
    app_database_url: str | None = None
    app_db_user: str = "rag_app"
    app_db_password: str = "rag_app_dev_password"
    run_migrations: bool = True

    # --- Models -------------------------------------------------------------------
    anthropic_api_key: str | None = None
    llm_mode: str = "claude"  # "claude" | "fake" (fake = deterministic, no network; used by tests)
    generation_model: str = "claude-sonnet-5-5"
    fast_model: str = "claude-haiku-5-5"
    generation_effort: str = "low"  # RAG answers are short and grounded; low keeps latency down
    generation_max_tokens: int = 2048

    embedding_provider: str = "fastembed"  # "fastembed" | "hash" (hash = tests only)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker: str = "cross-encoder"  # "cross-encoder" | "claude" | "none"
    cross_encoder_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- Retrieval ----------------------------------------------------------------
    candidates_per_retriever: int = 20
    rrf_k: int = 60
    rerank_top_n: int = 6
    graph_hops: int = 2
    graph_max_chunks: int = 4
    graph_extraction_max_chunks: int = 60  # per document; bounds ingest spend
    chunk_size: int = 700
    chunk_overlap: int = 100

    # --- Public demo guards ---------------------------------------------------------
    max_upload_mb: float = 5.0
    max_pdf_pages: int = 60
    max_docs_per_tenant: int = 20
    max_tenants: int = 500
    public_signup: bool = True
    admin_token: str | None = None  # if set, POST /tenants also accepts X-Admin-Token
    query_rate_per_min: int = 10
    upload_rate_per_hour: int = 10
    signup_rate_per_hour: int = 3
    demo_query_rate_per_min: int = 30  # shared across all visitors using the demo key
    daily_spend_cap_usd: float = 3.0  # global, across all tenants
    tenant_daily_spend_cap_usd: float = 0.5
    demo_tenant_daily_spend_cap_usd: float = 2.0  # shared by all visitors of the public demo key

    demo_api_key: str | None = "demo-public-read-only-key"
    seed_demo: bool = True
    public_url: str | None = None
    # Header set (and overwritten) by the edge proxy that carries the real client IP, e.g.
    # "fly-client-ip" on Fly.io. Unset = use the TCP peer; never trust X-Forwarded-For blindly.
    client_ip_header: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
