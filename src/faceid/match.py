"""Phase 4 — matching + threshold decision.

`identify()` runs detect -> align -> embed -> index.search, then decides: the top hit is a match
only if its score meets the configured threshold; otherwise the outcome is `unknown` — a
first-class result, not an error. A confident "I don't know" beats a wrong identity.

Every call writes a match audit row (query hash, decision, matched id, score). The raw query image
is never stored — only its SHA-256 hash.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from faceid.config import Settings, get_settings
from faceid.detect import Detector, align_face, get_detector
from faceid.embed import Embedder
from faceid.index import get_index
from faceid.store import GalleryStore, get_store

IDENTITY = "identity"
UNKNOWN = "unknown"


@dataclass
class Candidate:
    identity_id: int
    score: float


@dataclass
class MatchResult:
    decision: str  # 'identity' | 'unknown'
    identity_id: int | None
    score: float | None
    candidates: list[Candidate]
    query_image_hash: str


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


class Matcher:
    def __init__(
        self,
        store: GalleryStore | None = None,
        index=None,
        detector: Detector | None = None,
        embedder: Embedder | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.store = store or get_store(self.settings)
        self.detector = detector or get_detector(self.settings)
        self.embedder = embedder or Embedder(self.settings)
        # Build the search index from the gallery once (call rebuild() after enroll/purge).
        self.index = index or get_index(store=self.store, settings=self.settings)

    def rebuild(self) -> None:
        self.index = get_index(store=self.store, settings=self.settings)

    # ------------------------------------------------------------------ read + hash
    @staticmethod
    def _read(image) -> tuple[np.ndarray, str]:
        """Accept a path or a BGR ndarray. Return (image, sha256 hex). Hash only — never stored raw."""
        if isinstance(image, (str, Path)):
            data = Path(image).read_bytes()
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"could not read image: {image}")
            return img, hashlib.sha256(data).hexdigest()
        img = np.asarray(image)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("could not encode query image for hashing")
        return img, hashlib.sha256(buf.tobytes()).hexdigest()

    # ------------------------------------------------------------------ identify
    def identify(self, image, k: int = 5, operator: str = "system", now=None) -> MatchResult:
        img, query_hash = self._read(image)
        faces = self.detector.detect(img)

        if not faces:
            return self._finish(UNKNOWN, None, None, [], query_hash, operator)

        largest = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
        crop = align_face(img, largest, self.settings.image_size)
        query = self.embedder.embed(crop)

        # Query-time consent-expiry enforcement: an identity whose consent has lapsed as of `now`
        # is dropped from the candidate set even if it still sits in the (possibly stale) index.
        # This is the authoritative check — the gallery self-corrects without a reconcile pass.
        active = self.store.active_identity_ids(now)

        # Over-fetch so expired hits don't crowd out valid ones, then filter and trim to k.
        raw = self.index.search(query, k=max(k * 2, k + 5), query_version=self.embedder.version())
        candidates = [Candidate(identity_id=i, score=s) for i, s in raw if i in active][:k]

        threshold = self.settings.match_threshold
        if candidates and candidates[0].score >= threshold:
            top = candidates[0]
            return self._finish(IDENTITY, top.identity_id, top.score, candidates, query_hash, operator)

        top_score = candidates[0].score if candidates else None
        return self._finish(UNKNOWN, None, top_score, candidates, query_hash, operator)

    # ------------------------------------------------------------------ audit + build
    def _finish(self, decision, identity_id, score, candidates, query_hash, operator) -> MatchResult:
        self.store.write_audit(
            action="match", operator=operator, query_image_hash=query_hash,
            matched_identity=identity_id, score=score, decision=decision,
        )
        return MatchResult(
            decision=decision, identity_id=identity_id, score=score,
            candidates=candidates, query_image_hash=query_hash,
        )
