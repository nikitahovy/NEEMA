-- faceid schema — Phase 0
-- Idempotent: safe to run repeatedly. Applied to Supabase over SUPABASE_DB_URL.

create extension if not exists vector;

-- Consent record. Enrollment MUST reference one of these (enforced in app layer, Phase 3).
create table if not exists consent (
    id          bigint generated always as identity primary key,
    subject_ref text        not null,               -- opaque handle for the human subject
    purpose     text        not null,               -- why this biometric is held
    granted_at  timestamptz not null default now(),
    expires_at  timestamptz,                         -- null = no expiry
    source      text,                                -- how consent was captured
    created_at  timestamptz not null default now()
);

-- Enrolled identities ("digital twins"). One-to-one with a consent record.
create table if not exists identities (
    id           bigint generated always as identity primary key,
    name         text        not null,
    consent_ref  bigint      not null references consent(id) on delete restrict,
    active       boolean     not null default true,
    created_at   timestamptz not null default now()
);

-- 512-d L2-normalized ArcFace vectors. Multiple per identity (several reference images).
create table if not exists embeddings (
    id                bigint generated always as identity primary key,
    identity_id       bigint      not null references identities(id) on delete cascade,
    vector            vector(512) not null,
    source_image_hash text        not null,          -- sha256 of the source image; raw image not stored
    created_at        timestamptz not null default now()
);

-- Append-only query audit. Every /match writes a row. No raw biometrics stored.
create table if not exists audit (
    id                bigint generated always as identity primary key,
    ts                timestamptz not null default now(),
    operator          text,
    query_image_hash  text        not null,
    matched_identity  bigint      references identities(id) on delete set null,
    score             double precision,
    decision          text        not null           -- 'identity' | 'unknown'
);

create index if not exists idx_identities_consent on identities(consent_ref);
create index if not exists idx_embeddings_identity on embeddings(identity_id);
create index if not exists idx_audit_ts            on audit(ts);
-- ANN index over embeddings (cosine). Built now; used from Phase 3 onward.
create index if not exists idx_embeddings_vector
    on embeddings using hnsw (vector vector_cosine_ops);
