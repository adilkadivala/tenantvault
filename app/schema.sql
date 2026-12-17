-- Idempotent schema. Run by the OWNER role at startup (app/db.py::migrate).
-- {dim} and {app_role} are substituted by migrate().

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS tenants (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name            text NOT NULL,
    api_key_hash    text NOT NULL UNIQUE,
    api_key_prefix  text NOT NULL,
    is_demo         boolean NOT NULL DEFAULT false,
    read_only       boolean NOT NULL DEFAULT false,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    filename        text NOT NULL,
    content_type    text NOT NULL,
    size_bytes      integer NOT NULL,
    sha256          text NOT NULL,
    chunking        text NOT NULL DEFAULT 'recursive',
    status          text NOT NULL DEFAULT 'queued',
    stage           text,
    error           text,
    chunk_count     integer NOT NULL DEFAULT 0,
    entity_count    integer NOT NULL DEFAULT 0,
    relation_count  integer NOT NULL DEFAULT 0,
    raw             bytea,           -- original upload, cleared after ingestion
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, sha256)
);
CREATE INDEX IF NOT EXISTS documents_tenant_idx ON documents (tenant_id);

CREATE TABLE IF NOT EXISTS chunks (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    document_id     uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord             integer NOT NULL,
    content         text NOT NULL,
    section         text,
    page            integer,
    embedding       vector({dim}) NOT NULL,
    tsv             tsvector NOT NULL,
    doc_len         integer NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_tenant_idx ON chunks (tenant_id, document_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS entities (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    name            text NOT NULL,
    norm_name       text NOT NULL,
    type            text NOT NULL DEFAULT 'thing',
    description     text,
    UNIQUE (tenant_id, norm_name)
);
CREATE INDEX IF NOT EXISTS entities_trgm_idx ON entities USING gin (norm_name gin_trgm_ops);

CREATE TABLE IF NOT EXISTS relations (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    src_id          uuid NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    dst_id          uuid NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    relation        text NOT NULL,
    chunk_id        uuid NOT NULL REFERENCES chunks(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS relations_src_idx ON relations (tenant_id, src_id);
CREATE INDEX IF NOT EXISTS relations_dst_idx ON relations (tenant_id, dst_id);

-- Job queue: ids only, no tenant content, so no RLS. Workers claim with SKIP LOCKED
-- and then do all tenant work inside tenant_conn(), i.e. under RLS.
CREATE TABLE IF NOT EXISTS jobs (
    id              bigserial PRIMARY KEY,
    tenant_id       uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    document_id     uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status          text NOT NULL DEFAULT 'queued',
    attempts        integer NOT NULL DEFAULT 0,
    started_at      timestamptz,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs (status, id);

-- Spend ledger for the cost cap. Counts only, no content.
CREATE TABLE IF NOT EXISTS usage_daily (
    tenant_id       uuid NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    day             date NOT NULL DEFAULT current_date,
    input_tokens    bigint NOT NULL DEFAULT 0,
    output_tokens   bigint NOT NULL DEFAULT 0,
    cache_read_tokens bigint NOT NULL DEFAULT 0,
    cost_usd        numeric(12, 6) NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, day)
);

-- ---------------------------------------------------------------------------------
-- Row-level security: the single place tenant isolation is enforced.
-- app.tenant_id is set per transaction by app/db.py::tenant_conn (SET LOCAL semantics).
-- Unset => NULL => no rows visible and no rows writable (fail closed).
-- FORCE makes the policy apply to the table owner too.
-- ---------------------------------------------------------------------------------
DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['documents', 'chunks', 'entities', 'relations'] LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation ON %I', t);
        EXECUTE format(
            'CREATE POLICY tenant_isolation ON %I
               USING (tenant_id = NULLIF(current_setting(''app.tenant_id'', true), '''')::uuid)
               WITH CHECK (tenant_id = NULLIF(current_setting(''app.tenant_id'', true), '''')::uuid)',
            t);
    END LOOP;
END $$;

GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {app_role};
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {app_role};
