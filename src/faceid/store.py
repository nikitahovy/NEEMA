"""Gallery persistence.

`GalleryStore` is the interface; two backends sit behind it (config `FACEID_STORE_BACKEND`):
  - InMemoryStore : ephemeral, used for fast deterministic tests and offline runs.
  - PostgresStore : Supabase (identities / consent / embeddings vector(512) / audit).

The consent check does NOT live here — it is enforced in `gallery.Gallery.enroll` so no store can
bypass it. Stores only persist. Every store records enroll/purge in the audit log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

import numpy as np

from faceid.config import Settings, get_settings
from faceid.consent import Consent


@dataclass
class IdentityInfo:
    id: int
    name: str
    active: bool
    consent_status: str  # 'active' | 'expired'
    num_embeddings: int = 0


@dataclass
class EmbeddingRow:
    identity_id: int
    vector: np.ndarray
    version: str


@runtime_checkable
class GalleryStore(Protocol):
    def enroll_identity(
        self, name: str, consent: Consent, vectors: np.ndarray, version: str,
        source_hashes: list[str],
    ) -> int: ...
    def get_gallery(self, now: datetime | None = None) -> list[EmbeddingRow]: ...
    def active_identity_ids(self, now: datetime | None = None) -> set[int]: ...
    def deactivate_expired(self, now: datetime | None = None) -> list[int]: ...
    def list_identities(self, now: datetime) -> list[IdentityInfo]: ...
    def purge_identity(self, identity_id: int) -> int: ...
    def write_audit(self, *, action: str, operator: str | None = None, detail: str | None = None,
                    matched_identity: int | None = None, query_image_hash: str | None = None,
                    score: float | None = None, decision: str | None = None) -> None: ...
    def gallery_versions(self) -> set[str]: ...


def _consent_status(consent: Consent, now: datetime) -> str:
    return "expired" if consent.is_expired(now) else "active"


def _default_now(now: datetime | None) -> datetime:
    from datetime import timezone
    return now or datetime.now(tz=timezone.utc)


# --------------------------------------------------------------------------------- in-memory
class InMemoryStore:
    def __init__(self):
        self._identities: dict[int, dict[str, Any]] = {}
        self._embeddings: list[EmbeddingRow] = []
        self._audit: list[dict[str, Any]] = []
        self._next_id = 1

    def enroll_identity(self, name, consent, vectors, version, source_hashes) -> int:
        identity_id = self._next_id
        self._next_id += 1
        self._identities[identity_id] = {"name": name, "consent": consent, "active": True}
        for i, vec in enumerate(np.atleast_2d(np.asarray(vectors, dtype=np.float32))):
            self._embeddings.append(EmbeddingRow(identity_id, np.asarray(vec, np.float32), version))
        return identity_id

    def get_gallery(self, now=None) -> list[EmbeddingRow]:
        # Only embeddings of identities that are active AND whose consent is unexpired at `now`.
        active = self.active_identity_ids(now)
        return [e for e in self._embeddings if e.identity_id in active]

    def active_identity_ids(self, now=None) -> set[int]:
        now = _default_now(now)
        return {
            iid for iid, rec in self._identities.items()
            if rec["active"] and not rec["consent"].is_expired(now)
        }

    def deactivate_expired(self, now=None) -> list[int]:
        now = _default_now(now)
        expired = [
            iid for iid, rec in self._identities.items()
            if rec["active"] and rec["consent"].is_expired(now)
        ]
        for iid in expired:
            self._identities[iid]["active"] = False
        return expired

    def list_identities(self, now) -> list[IdentityInfo]:
        out = []
        for identity_id, rec in self._identities.items():
            n = sum(1 for e in self._embeddings if e.identity_id == identity_id)
            status = _consent_status(rec["consent"], now)
            out.append(IdentityInfo(identity_id, rec["name"], rec["active"] and status == "active",
                                    status, n))
        return out

    def purge_identity(self, identity_id) -> int:
        removed = sum(1 for e in self._embeddings if e.identity_id == identity_id)
        self._embeddings = [e for e in self._embeddings if e.identity_id != identity_id]
        self._identities.pop(identity_id, None)
        return removed

    def write_audit(self, *, action, operator=None, detail=None, matched_identity=None,
                    query_image_hash=None, score=None, decision=None) -> None:
        self._audit.append({
            "action": action, "operator": operator, "detail": detail,
            "matched_identity": matched_identity, "query_image_hash": query_image_hash,
            "score": score, "decision": decision,
        })

    def gallery_versions(self) -> set[str]:
        return {e.version for e in self._embeddings}

    def audit_rows(self) -> list[dict[str, Any]]:
        return list(self._audit)


# --------------------------------------------------------------------------------- Postgres
class PostgresStore:
    """Supabase-backed store. Requires SUPABASE_DB_URL and the Phase 0/3 schema."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def _vec_literal(self, vec: np.ndarray) -> str:
        return "[" + ",".join(f"{float(x):.8f}" for x in np.asarray(vec).ravel()) + "]"

    def enroll_identity(self, name, consent, vectors, version, source_hashes) -> int:
        from faceid.db import connect

        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "insert into consent (subject_ref, purpose, granted_at, expires_at, source) "
                "values (%s,%s,%s,%s,%s) returning id",
                (consent.subject_ref, consent.purpose, consent.granted_at,
                 consent.expires_at, consent.source),
            )
            consent_id = cur.fetchone()[0]
            cur.execute(
                "insert into identities (name, consent_ref, active) values (%s,%s,true) returning id",
                (name, consent_id),
            )
            identity_id = cur.fetchone()[0]
            for i, vec in enumerate(vectors):
                shash = source_hashes[i] if i < len(source_hashes) else ""
                cur.execute(
                    "insert into embeddings (identity_id, vector, source_image_hash, "
                    "embedding_version) values (%s, %s::vector, %s, %s)",
                    (identity_id, self._vec_literal(vec), shash, version),
                )
            conn.commit()
        return identity_id

    def get_gallery(self, now=None) -> list[EmbeddingRow]:
        from faceid.db import connect

        now = _default_now(now)
        with connect() as conn, conn.cursor() as cur:
            # active AND consent unexpired at `now` — expiry enforced at query time, not just enroll.
            cur.execute(
                "select e.identity_id, e.vector, e.embedding_version from embeddings e "
                "join identities i on i.id = e.identity_id "
                "join consent c on c.id = i.consent_ref "
                "where i.active and (c.expires_at is null or c.expires_at > %s)",
                (now,),
            )
            rows = cur.fetchall()
        out = []
        for identity_id, vec, version in rows:
            arr = np.array([float(x) for x in str(vec).strip("[]").split(",")], dtype=np.float32)
            out.append(EmbeddingRow(int(identity_id), arr, version))
        return out

    def active_identity_ids(self, now=None) -> set[int]:
        from faceid.db import connect

        now = _default_now(now)
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "select i.id from identities i join consent c on c.id = i.consent_ref "
                "where i.active and (c.expires_at is null or c.expires_at > %s)",
                (now,),
            )
            return {int(r[0]) for r in cur.fetchall()}

    def deactivate_expired(self, now=None) -> list[int]:
        from faceid.db import connect

        now = _default_now(now)
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "update identities i set active = false from consent c "
                "where c.id = i.consent_ref and i.active "
                "and c.expires_at is not null and c.expires_at <= %s returning i.id",
                (now,),
            )
            ids = [int(r[0]) for r in cur.fetchall()]
            conn.commit()
        return ids

    def list_identities(self, now) -> list[IdentityInfo]:
        from faceid.db import connect

        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "select i.id, i.name, i.active, c.expires_at, "
                "(select count(*) from embeddings e where e.identity_id = i.id) "
                "from identities i join consent c on c.id = i.consent_ref"
            )
            rows = cur.fetchall()
        out = []
        for identity_id, name, active, expires_at, n in rows:
            status = "expired" if (expires_at is not None and now >= expires_at) else "active"
            out.append(IdentityInfo(int(identity_id), name, bool(active) and status == "active",
                                    status, int(n)))
        return out

    def purge_identity(self, identity_id) -> int:
        from faceid.db import connect

        with connect() as conn, conn.cursor() as cur:
            cur.execute("select count(*) from embeddings where identity_id = %s", (identity_id,))
            removed = int(cur.fetchone()[0])
            cur.execute("select consent_ref from identities where id = %s", (identity_id,))
            row = cur.fetchone()
            # embeddings cascade on identity delete; then remove the consent PII record.
            cur.execute("delete from identities where id = %s", (identity_id,))
            if row is not None:
                cur.execute("delete from consent where id = %s", (row[0],))
            conn.commit()
        return removed

    def write_audit(self, *, action, operator=None, detail=None, matched_identity=None,
                    query_image_hash=None, score=None, decision=None) -> None:
        from faceid.db import connect

        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "insert into audit (action, operator, detail, matched_identity, "
                "query_image_hash, score, decision) values (%s,%s,%s,%s,%s,%s,%s)",
                (action, operator, detail, matched_identity, query_image_hash, score, decision),
            )
            conn.commit()

    def gallery_versions(self) -> set[str]:
        from faceid.db import connect

        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "select distinct e.embedding_version from embeddings e "
                "join identities i on i.id = e.identity_id where i.active"
            )
            return {r[0] for r in cur.fetchall()}

    def search_cosine(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        from faceid.db import connect

        qlit = self._vec_literal(query)
        with connect() as conn, conn.cursor() as cur:
            # 1 - cosine_distance = cosine similarity; group by identity, take best per identity.
            cur.execute(
                "select e.identity_id, max(1 - (e.vector <=> %s::vector)) as sim "
                "from embeddings e join identities i on i.id = e.identity_id where i.active "
                "group by e.identity_id order by sim desc limit %s",
                (qlit, k),
            )
            return [(int(r[0]), float(r[1])) for r in cur.fetchall()]


def get_store(settings: Settings | None = None) -> GalleryStore:
    settings = settings or get_settings()
    backend = settings.store_backend.lower()
    if backend == "memory":
        return InMemoryStore()
    if backend == "postgres":
        return PostgresStore(settings)
    raise ValueError(f"unknown store backend {backend!r}; expected 'postgres' or 'memory'")
