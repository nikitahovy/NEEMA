"""FastAPI serving layer. Thin plumbing over the tested Gallery/Matcher.

Contract:
  POST   /enroll        multipart: images[] + name + consent_ref  -> {identity_id}
  POST   /match         multipart: image                          -> {decision, identity_id, score, candidates, query_image_hash}
  GET    /identities    -> [{id, name, active, consent_status, num_embeddings}]
  DELETE /identity/{id} -> {purged, embeddings_removed, audit}

Guardrails: consent gate stays in the gallery layer; consent-refused and no-face are clean 4xx (not
500); `unknown` is a 200; raw uploads are never persisted (hash only); /match is rate-limited.
"""

from __future__ import annotations

import tempfile
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile

from faceid.config import get_settings
from faceid.consent import Consent, ConsentError
from faceid.gallery import EnrollmentError, Gallery
from faceid.match import Matcher
from faceid.store import GalleryStore, get_store

app = FastAPI(title="faceid", description="Consent-gated, closed-gallery face identification.")


def get_store_dep() -> GalleryStore:
    """Store dependency — overridden in tests to inject an in-memory store."""
    return get_store(get_settings())


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


# --------------------------------------------------------------------------- rate limiting
# Basic in-memory fixed-window limiter for the abuse-sensitive /match endpoint.
# TODO(prod): replace with a shared store (Redis) so limits hold across workers/replicas,
# and key on API principal, not just client IP.
_RATE_MAX = 60          # requests
_RATE_WINDOW = 60.0     # seconds
_hits: dict[str, list[float]] = defaultdict(list)


def _rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _hits[client]
    window[:] = [t for t in window if now - t < _RATE_WINDOW]
    if len(window) >= _RATE_MAX:
        raise HTTPException(status_code=429, detail="rate limit exceeded on /match; slow down")
    window.append(now)


# --------------------------------------------------------------------------- endpoints
@app.post("/enroll")
def enroll(
    name: str = Form(...),
    consent_ref: str = Form(...),
    purpose: str = Form("enrollment"),
    expires_days: int | None = Form(None),
    images: list[UploadFile] = File(...),
    store: GalleryStore = Depends(get_store_dep),
) -> dict:
    consent = Consent(
        subject_ref=consent_ref, purpose=purpose, granted_at=_utcnow(),
        expires_at=(_utcnow() + timedelta(days=expires_days)) if expires_days else None,
        source="api",
    )
    gallery = Gallery(store=store, settings=get_settings())
    # Uploads are written to transient temp files for detection, then deleted — never persisted.
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, up in enumerate(images):
            p = Path(td) / f"img{i}_{up.filename or 'upload'}"
            p.write_bytes(up.file.read())
            paths.append(str(p))
        try:
            identity_id = gallery.enroll(name, paths, consent=consent, operator="api",
                                         now=_utcnow())
        except ConsentError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except EnrollmentError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return {"identity_id": identity_id, "name": name}


@app.post("/match")
def match(
    request: Request,
    image: UploadFile = File(...),
    k: int = Form(5),
    store: GalleryStore = Depends(get_store_dep),
) -> dict:
    _rate_limit(request)
    data = image.file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode uploaded image")
    matcher = Matcher(store=store, settings=get_settings())
    result = matcher.identify(img, k=k, operator="api")  # ndarray path: no temp file, hash only
    return {
        "decision": result.decision,
        "identity_id": result.identity_id,
        "score": result.score,
        "candidates": [{"identity_id": c.identity_id, "score": c.score} for c in result.candidates],
        "query_image_hash": result.query_image_hash,
    }


@app.get("/identities")
def identities(store: GalleryStore = Depends(get_store_dep)) -> list[dict]:
    gallery = Gallery(store=store, settings=get_settings())
    return [
        {"id": i.id, "name": i.name, "active": i.active,
         "consent_status": i.consent_status, "num_embeddings": i.num_embeddings}
        for i in gallery.list_identities(now=_utcnow())
    ]


@app.delete("/identity/{identity_id}")
def delete_identity(identity_id: int, store: GalleryStore = Depends(get_store_dep)) -> dict:
    gallery = Gallery(store=store, settings=get_settings())
    removed = gallery.purge(identity_id, operator="api")
    return {"purged": identity_id, "embeddings_removed": removed,
            "audit": f"purge recorded for identity {identity_id}"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
