"""Consent-gated gallery: enroll / purge / list.

Orchestrates detect -> align -> embed (reusing Phase 1/2) and persistence (`store`). The consent
guardrail is enforced HERE, before any biometric is computed or stored — no store, backend, or
flag can bypass it. Every enroll and purge writes an audit row.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from faceid.config import Settings, get_settings
from faceid.consent import Consent, validate_consent
from faceid.detect import Detector, align_face, get_detector
from faceid.embed import Embedder
from faceid.store import GalleryStore, IdentityInfo, get_store


class EnrollmentError(RuntimeError):
    """An image could not be enrolled (unreadable or no face)."""


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


class Gallery:
    def __init__(
        self,
        store: GalleryStore | None = None,
        detector: Detector | None = None,
        embedder: Embedder | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.store = store or get_store(self.settings)
        self.detector = detector or get_detector(self.settings)
        self.embedder = embedder or Embedder(self.settings)

    # ------------------------------------------------------------------ enroll
    def enroll(
        self,
        name: str,
        image_paths: list[str],
        consent: Consent | None,
        operator: str = "system",
        now: datetime | None = None,
    ) -> int:
        now = now or _utcnow()
        # GUARDRAIL: refuse before touching any biometric.
        validate_consent(consent, now)
        if not image_paths:
            raise EnrollmentError("enrollment requires at least one image")

        vectors: list[np.ndarray] = []
        source_hashes: list[str] = []
        for path in image_paths:
            crop, image_hash = self._prepare(path)
            vectors.append(self.embedder.embed(crop))
            source_hashes.append(image_hash)

        version = self.embedder.version()
        identity_id = self.store.enroll_identity(
            name, consent, np.vstack(vectors), version, source_hashes
        )
        self.store.write_audit(
            action="enroll", operator=operator,
            detail=f"identity={identity_id} name={name!r} images={len(image_paths)} version={version}",
            matched_identity=identity_id,
        )
        return identity_id

    def _prepare(self, path: str) -> tuple[np.ndarray, str]:
        """Read image -> hash bytes -> detect largest face -> aligned 112x112 crop."""
        data = Path(path).read_bytes()
        image_hash = hashlib.sha256(data).hexdigest()
        image = cv2.imread(path)
        if image is None:
            raise EnrollmentError(f"could not read image: {path}")
        faces = self.detector.detect(image)
        if not faces:
            raise EnrollmentError(f"no face detected in {path}")
        largest = max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
        return align_face(image, largest, self.settings.image_size), image_hash

    # ------------------------------------------------------------------ purge
    def purge(self, identity_id: int, operator: str = "system") -> int:
        """Remove all traces of an identity and write a durable purge audit row."""
        removed = self.store.purge_identity(identity_id)
        # detail records the id as text so the audit survives the identity's deletion.
        self.store.write_audit(
            action="purge", operator=operator,
            detail=f"identity={identity_id} embeddings_removed={removed}",
        )
        return removed

    # ------------------------------------------------------------------ list
    def list_identities(self, now: datetime | None = None) -> list[IdentityInfo]:
        return self.store.list_identities(now or _utcnow())
