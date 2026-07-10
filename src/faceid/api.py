"""FastAPI serving layer. Thin plumbing over the tested Gallery/Matcher, behind real auth.

Every endpoint authenticates (401 on missing/invalid credential) then authorizes the specific
action via the single `authz.require` policy point (403 when the role lacks it). Audit rows record
the AUTHENTICATED principal_id, never a spoofable header. /match is rate-limited by principal.

  POST   /enroll        (ENROLL)             multipart images[]+name+consent_ref -> {identity_id}
  POST   /match         (MATCH)              multipart image -> {decision,...}
  GET    /identities    (LIST)
  DELETE /identity/{id} (PURGE)
  POST   /reconcile     (RECONCILE)
  POST   /credentials   (MANAGE_CREDENTIALS) -> {principal_id, api_key}   (raw key shown once)
  DELETE /credentials/{id} (MANAGE_CREDENTIALS)
  GET    /health        (public)
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from faceid.auth import Authenticator, CredentialStore, Principal, get_credential_store
from faceid.authz import Action, Unauthorized, require
from faceid.config import get_settings
from faceid.consent import Consent, ConsentError
from faceid.gallery import EnrollmentError, Gallery
from faceid.match import Matcher
from faceid.ratelimit import get_rate_limiter
from faceid.store import GalleryStore, get_store

app = FastAPI(title="faceid", description="Consent-gated, closed-gallery face identification.")

_limiter = get_rate_limiter(get_settings())


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


# --------------------------------------------------------------------------- dependencies
def get_store_dep() -> GalleryStore:
    return get_store(get_settings())


def get_cred_store_dep() -> CredentialStore:
    return get_credential_store(get_settings())


def _extract_key(request: Request) -> str | None:
    key = request.headers.get("x-api-key")
    if key:
        return key
    authz = request.headers.get("authorization", "")
    if authz.lower().startswith("bearer "):
        return authz[7:]
    return None


def authenticate(request: Request,
                 cred_store: CredentialStore = Depends(get_cred_store_dep)) -> Principal:
    """Reject before any endpoint logic runs if the credential is missing/invalid/deactivated."""
    principal = Authenticator(cred_store).verify(_extract_key(request))
    if principal is None:
        raise HTTPException(status_code=401, detail="missing or invalid credential")
    return principal


def authorize(action: Action):
    """Dependency factory: authenticate, then enforce the single authz policy for `action`."""
    def dep(principal: Principal = Depends(authenticate)) -> Principal:
        try:
            require(principal, action)
        except Unauthorized as e:
            raise HTTPException(status_code=403, detail=str(e))
        return principal
    return dep


# --------------------------------------------------------------------------- endpoints
@app.post("/enroll")
def enroll(
    name: str = Form(...),
    consent_ref: str = Form(...),
    purpose: str = Form("enrollment"),
    expires_days: int | None = Form(None),
    images: list[UploadFile] = File(...),
    store: GalleryStore = Depends(get_store_dep),
    principal: Principal = Depends(authorize(Action.ENROLL)),
) -> dict:
    consent = Consent(
        subject_ref=consent_ref, purpose=purpose, granted_at=_utcnow(),
        expires_at=(_utcnow() + timedelta(days=expires_days)) if expires_days else None,
        source="api",
    )
    gallery = Gallery(store=store, settings=get_settings())
    with tempfile.TemporaryDirectory() as td:  # transient; uploads never persisted
        paths = []
        for i, up in enumerate(images):
            p = Path(td) / f"img{i}_{up.filename or 'upload'}"
            p.write_bytes(up.file.read())
            paths.append(str(p))
        try:
            identity_id = gallery.enroll(name, paths, consent=consent,
                                         operator=str(principal.principal_id), now=_utcnow())
        except ConsentError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except EnrollmentError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return {"identity_id": identity_id, "name": name}


@app.post("/match")
def match(
    image: UploadFile = File(...),
    k: int = Form(5),
    store: GalleryStore = Depends(get_store_dep),
    principal: Principal = Depends(authorize(Action.MATCH)),
) -> dict:
    # Rate-limit by the AUTHENTICATED principal (not a spoofable IP/header).
    if not _limiter.allow(f"principal:{principal.principal_id}"):
        raise HTTPException(status_code=429, detail="rate limit exceeded on /match; slow down")
    data = image.file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode uploaded image")
    matcher = Matcher(store=store, settings=get_settings())
    result = matcher.identify(img, k=k, operator=str(principal.principal_id))
    return {
        "decision": result.decision,
        "identity_id": result.identity_id,
        "score": result.score,
        "candidates": [{"identity_id": c.identity_id, "score": c.score} for c in result.candidates],
        "query_image_hash": result.query_image_hash,
    }


@app.get("/identities")
def identities(store: GalleryStore = Depends(get_store_dep),
               principal: Principal = Depends(authorize(Action.LIST))) -> list[dict]:
    gallery = Gallery(store=store, settings=get_settings())
    return [
        {"id": i.id, "name": i.name, "active": i.active,
         "consent_status": i.consent_status, "num_embeddings": i.num_embeddings}
        for i in gallery.list_identities(now=_utcnow())
    ]


@app.delete("/identity/{identity_id}")
def delete_identity(identity_id: int, store: GalleryStore = Depends(get_store_dep),
                    principal: Principal = Depends(authorize(Action.PURGE))) -> dict:
    gallery = Gallery(store=store, settings=get_settings())
    removed = gallery.purge(identity_id, operator=str(principal.principal_id))
    return {"purged": identity_id, "embeddings_removed": removed,
            "audit": f"purge recorded for identity {identity_id}"}


@app.post("/reconcile")
def reconcile(store: GalleryStore = Depends(get_store_dep),
              principal: Principal = Depends(authorize(Action.RECONCILE))) -> dict:
    gallery = Gallery(store=store, settings=get_settings())
    ids = gallery.reconcile(now=_utcnow(), operator=str(principal.principal_id))
    return {"deactivated": ids}


class CredentialRequest(BaseModel):
    role: str
    label: str | None = None


@app.post("/credentials")
def issue_credential(body: CredentialRequest,
                     cred_store: CredentialStore = Depends(get_cred_store_dep),
                     principal: Principal = Depends(authorize(Action.MANAGE_CREDENTIALS))) -> dict:
    try:
        new_principal, raw_key = Authenticator(cred_store).issue(body.role, body.label)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # raw key returned exactly once; only its hash is stored
    return {"principal_id": new_principal.principal_id, "role": new_principal.role,
            "api_key": raw_key}


@app.delete("/credentials/{principal_id}")
def revoke_credential(principal_id: int,
                      cred_store: CredentialStore = Depends(get_cred_store_dep),
                      principal: Principal = Depends(authorize(Action.MANAGE_CREDENTIALS))) -> dict:
    Authenticator(cred_store).revoke(principal_id)
    return {"revoked": principal_id}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
