-- faceid schema — Phase 8 (authentication). Idempotent.
-- API-key credentials, stored HASHED (never plaintext). One row per issued operator credential.

create table if not exists principals (
    id         bigint generated always as identity primary key,
    label      text,
    role       text        not null,            -- admin | operator | viewer
    key_hash   text        not null unique,      -- sha256(raw key); the raw key is never stored
    active     boolean     not null default true,
    created_at timestamptz not null default now()
);

create index if not exists idx_principals_key_hash on principals(key_hash);
