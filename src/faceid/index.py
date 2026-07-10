"""ANN index over enrolled embeddings.

Exact cosine similarity via FAISS `IndexFlatIP` on L2-normalized vectors (normalized inner product
== cosine). FAISS (default) and pgvector sit behind one `Index`-shaped interface, chosen by config
(`FACEID_INDEX_BACKEND`), mirroring the detector backend pattern.

Version guard (hard requirement): the gallery is single-version. Adding a vector with a different
embedding version, or searching with a query embedded by a different version, raises
`VersionMismatch` — a cross-version cosine score is meaningless.
"""

from __future__ import annotations

import numpy as np

from faceid.config import Settings, get_settings


class VersionMismatch(RuntimeError):
    """Query or added vectors use a different embedding version than the gallery."""


class FaissIndex:
    def __init__(self, dim: int):
        import faiss

        self.dim = dim
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self._version: str | None = None

    @classmethod
    def build_from_store(cls, store, dim: int | None = None, now=None) -> "FaissIndex":
        """Load enrolled embeddings (active + consent-unexpired at `now`) into a fresh index."""
        rows = store.get_gallery(now)
        if dim is None:
            dim = int(rows[0].vector.shape[0]) if rows else get_settings().embedding_dim
        idx = cls(dim)
        # Group by identity so each add() carries one identity_id + its vectors.
        by_identity: dict[int, list[np.ndarray]] = {}
        versions = {r.version for r in rows}
        if len(versions) > 1:
            raise VersionMismatch(f"gallery contains mixed embedding versions: {sorted(versions)}")
        for r in rows:
            by_identity.setdefault(r.identity_id, []).append(r.vector)
        for identity_id, vecs in by_identity.items():
            idx.add(identity_id, np.vstack(vecs), version=next(iter(versions)))
        return idx

    def add(self, identity_id: int, vectors: np.ndarray, version: str) -> None:
        if self._version is None:
            self._version = version
        elif version != self._version:
            raise VersionMismatch(
                f"gallery version is {self._version!r}, cannot add {version!r}"
            )
        vectors = np.ascontiguousarray(np.atleast_2d(vectors), dtype=np.float32)
        ids = np.full(vectors.shape[0], int(identity_id), dtype=np.int64)
        self._index.add_with_ids(vectors, ids)

    def search(self, query: np.ndarray, k: int, query_version: str) -> list[tuple[int, float]]:
        if len(self) == 0:
            return []
        if query_version != self._version:
            raise VersionMismatch(
                f"query version {query_version!r} != gallery version {self._version!r}; "
                "re-embed the query with the gallery's model or re-enroll the gallery"
            )
        q = np.ascontiguousarray(np.atleast_2d(query), dtype=np.float32)
        k = min(k, len(self))
        scores, ids = self._index.search(q, k)
        out: list[tuple[int, float]] = []
        for identity_id, score in zip(ids[0], scores[0]):
            if identity_id != -1:
                out.append((int(identity_id), float(score)))
        return out

    @property
    def version(self) -> str | None:
        return self._version

    def __len__(self) -> int:
        return int(self._index.ntotal)


class PgvectorIndex:
    """pgvector-backed search: cosine over the embeddings table in Supabase.

    No local index to build — the vectors live in Postgres. `add` is a no-op (enrollment already
    wrote the rows via the store); `search` runs a cosine query. Same version guard.
    """

    def __init__(self, store, settings: Settings | None = None):
        self.store = store
        self.settings = settings or get_settings()
        self._version: str | None = None
        versions = store.gallery_versions()
        if len(versions) > 1:
            raise VersionMismatch(f"gallery contains mixed embedding versions: {sorted(versions)}")
        self._version = next(iter(versions)) if versions else None

    def add(self, identity_id: int, vectors: np.ndarray, version: str) -> None:  # pragma: no cover
        if self._version is None:
            self._version = version
        elif version != self._version:
            raise VersionMismatch(f"gallery version is {self._version!r}, cannot add {version!r}")

    def search(self, query: np.ndarray, k: int, query_version: str) -> list[tuple[int, float]]:
        if self._version is None:
            return []
        if query_version != self._version:
            raise VersionMismatch(
                f"query version {query_version!r} != gallery version {self._version!r}"
            )
        return self.store.search_cosine(np.asarray(query, dtype=np.float32), k)

    def __len__(self) -> int:  # pragma: no cover - convenience
        return sum(1 for _ in self.store.get_gallery())


def get_index(dim: int | None = None, store=None, settings: Settings | None = None, now=None):
    """Factory. FAISS is the default; pgvector when configured (needs a store)."""
    settings = settings or get_settings()
    backend = settings.index_backend.lower()
    if backend == "faiss":
        if store is not None:
            return FaissIndex.build_from_store(store, dim, now)
        return FaissIndex(dim or settings.embedding_dim)
    if backend == "pgvector":
        if store is None:
            raise ValueError("pgvector index requires a store")
        return PgvectorIndex(store, settings)
    raise ValueError(f"unknown index backend {backend!r}; expected 'faiss' or 'pgvector'")
