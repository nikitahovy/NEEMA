-- faceid schema — Phase 3 additions. Idempotent.

-- Store the embedding model version alongside every vector (guardrail: refuse cross-version search).
alter table embeddings add column if not exists embedding_version text not null default 'unknown';

-- The audit log now records enroll/purge actions too, not just match queries.
alter table audit add column if not exists action text not null default 'match';  -- match|enroll|purge
alter table audit add column if not exists detail text;                            -- durable freeform (e.g. purged id)
alter table audit alter column query_image_hash drop not null;                     -- enroll/purge have no query image
alter table audit alter column decision drop not null;
