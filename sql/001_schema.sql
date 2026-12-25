-- Schéma idempotent : peut être rejoué sans risque par `supportai init-db`.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS unaccent;

-- Français insensible aux accents : « verin » doit trouver « vérin ».
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_ts_config WHERE cfgname = 'fr_unaccent') THEN
        CREATE TEXT SEARCH CONFIGURATION fr_unaccent (COPY = french);
        ALTER TEXT SEARCH CONFIGURATION fr_unaccent
            ALTER MAPPING FOR hword, hword_part, word WITH unaccent, french_stem;
    END IF;
END $$;

-- ---------------------------------------------------------------- Corpus documentaire
CREATE TABLE IF NOT EXISTS documents (
    id              bigserial PRIMARY KEY,
    source          text NOT NULL,                       -- local | sharepoint | benchmark
    external_id     text NOT NULL,                       -- driveItem.id côté SharePoint
    collection      text NOT NULL DEFAULT 'manuals',
    name            text NOT NULL,
    path            text NOT NULL DEFAULT '',
    web_url         text,
    classification  text NOT NULL DEFAULT 'internal'
                    CHECK (classification IN ('public', 'internal', 'confidential')),
    version_tag     text,                                -- cTag SharePoint / mtime+taille en local
    content_hash    text,
    pipeline        text,                                -- parseur + modèle d'embedding utilisés
    lang            text,
    page_count      int,
    status          text NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'processing', 'indexed', 'needs_ocr', 'failed', 'deleted')),
    attempts        int NOT NULL DEFAULT 0,
    error           text,
    locked_at       timestamptz,
    updated_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source, external_id)
);
CREATE INDEX IF NOT EXISTS documents_status_idx ON documents (status);

CREATE TABLE IF NOT EXISTS chunks (
    id               bigserial PRIMARY KEY,
    document_id      bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ordinal          int NOT NULL,
    collection       text NOT NULL,
    classification   text NOT NULL,
    heading          text NOT NULL DEFAULT '',
    content          text NOT NULL,
    kind             text NOT NULL DEFAULT 'text' CHECK (kind IN ('text', 'table')),
    page_start       int,
    page_end         int,
    codes            text[] NOT NULL DEFAULT '{}',       -- codes défaut et références normalisés
    fts_config       regconfig NOT NULL DEFAULT 'simple',
    tsv              tsvector GENERATED ALWAYS AS (
                         setweight(to_tsvector(fts_config, heading), 'A')
                         || setweight(to_tsvector(fts_config, content), 'B')) STORED,
    embedding        vector(1024) NOT NULL,
    embedding_model  text NOT NULL,                      -- on ne compare jamais deux espaces vectoriels
    UNIQUE (document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_codes_idx ON chunks USING gin (codes);

-- PostgreSQL ne connaît pas la rareté des mots (pas d'IDF). On la calcule par collection, après ingestion :
-- elle sert à écarter les mots banals, qui ralentissent la requête et brouillent le classement.
CREATE TABLE IF NOT EXISTS lexeme_stats (
    collection  text NOT NULL,
    lexeme      text NOT NULL,                           -- '' : nombre total de chunks
    ndoc        int NOT NULL,
    PRIMARY KEY (collection, lexeme)
);

CREATE OR REPLACE FUNCTION refresh_lexeme_stats(target text) RETURNS void LANGUAGE sql AS $$
    SELECT pg_advisory_xact_lock(hashtext('lexeme_stats'));
    DELETE FROM lexeme_stats WHERE collection = target;
    INSERT INTO lexeme_stats
        SELECT target, word, ndoc FROM ts_stat(format('SELECT tsv FROM chunks WHERE collection = %L', target))
        WHERE word <> ''
        UNION ALL SELECT target, '', count(*)::int FROM chunks WHERE collection = target;
$$;

-- Mots utiles d'une requête : un ticket est une phrase entière, on garde ses termes les plus rares,
-- combinés ensuite par OU. Sans statistiques (base neuve), tous les termes sont conservés à égalité.
CREATE OR REPLACE FUNCTION query_terms(q text, target text, max_terms int)
RETURNS TABLE (term tsquery, idf float8) LANGUAGE sql STABLE AS $$
    WITH total AS (SELECT ndoc AS n FROM lexeme_stats WHERE collection = target AND lexeme = ''),
    words AS (
        SELECT DISTINCT lexeme FROM unnest(ARRAY['fr_unaccent', 'english', 'german']::regconfig[]) cfg,
             LATERAL unnest(to_tsvector(cfg, translate(q, '\', ' ')))
    )
    SELECT quote_literal(w.lexeme)::tsquery, ln(1 + coalesce(t.n, 1)::float8 / coalesce(s.ndoc, 1))
    FROM words w
    LEFT JOIN total t ON true
    LEFT JOIN lexeme_stats s ON s.collection = target AND s.lexeme = w.lexeme
    WHERE t.n IS NULL OR s.ndoc IS NOT NULL
    ORDER BY coalesce(s.ndoc, 0), length(w.lexeme) DESC, w.lexeme
    LIMIT max_terms
$$;

CREATE TABLE IF NOT EXISTS sync_state (
    source      text PRIMARY KEY,
    cursor      text,                                    -- deltaLink Microsoft Graph
    updated_at  timestamptz NOT NULL DEFAULT now()
);

-- Tickets déjà résolus (anonymisés avant insertion), consultables par l'agent N3.
CREATE TABLE IF NOT EXISTS resolved_tickets (
    ticket_id        text PRIMARY KEY,
    subject          text NOT NULL,
    problem          text NOT NULL,
    resolution       text NOT NULL,
    codes            text[] NOT NULL DEFAULT '{}',
    embedding        vector(1024) NOT NULL,
    embedding_model  text NOT NULL
);
CREATE INDEX IF NOT EXISTS resolved_codes_idx ON resolved_tickets USING gin (codes);

-- ---------------------------------------------------------------- Traitement des tickets
CREATE TABLE IF NOT EXISTS jobs (
    id          bigserial PRIMARY KEY,
    kind        text NOT NULL CHECK (kind IN ('process_ticket', 'resume_review')),
    dedup_key   text NOT NULL,
    payload     jsonb NOT NULL,
    status      text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'done', 'failed')),
    attempts    int NOT NULL DEFAULT 0,
    run_after   timestamptz NOT NULL DEFAULT now(),
    locked_at   timestamptz,
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now()
);
-- Un seul job en attente par clé : dix webhooks pour le même ticket ne font qu'un traitement.
CREATE UNIQUE INDEX IF NOT EXISTS jobs_dedup_idx ON jobs (kind, dedup_key) WHERE status = 'queued';
CREATE INDEX IF NOT EXISTS jobs_claim_idx ON jobs (run_after) WHERE status IN ('queued', 'running');

CREATE TABLE IF NOT EXISTS reviews (
    id           bigserial PRIMARY KEY,
    thread_id    text NOT NULL UNIQUE,                   -- thread LangGraph suspendu
    ticket_id    text NOT NULL,
    level        text NOT NULL,
    payload      jsonb NOT NULL,                         -- ticket, route, brouillon, sources, alertes
    status       text NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'approved', 'edited', 'rejected', 'superseded')),
    reviewer     text,
    final_text   text,
    comment      text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    decided_at   timestamptz
);
CREATE INDEX IF NOT EXISTS reviews_pending_idx ON reviews (created_at) WHERE status = 'pending';

-- Garantit au plus un envoi par relecture, même si le worker redémarre au mauvais moment.
CREATE TABLE IF NOT EXISTS publications (
    thread_id   text PRIMARY KEY,
    ticket_id   text NOT NULL,
    status      text NOT NULL CHECK (status IN ('sending', 'sent', 'uncertain')),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          bigserial PRIMARY KEY,
    at          timestamptz NOT NULL DEFAULT now(),
    ticket_id   text,
    actor       text NOT NULL,
    event       text NOT NULL,
    details     jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS audit_ticket_idx ON audit_log (ticket_id, at);
