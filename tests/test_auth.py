"""Phase 8 — authentication + RBAC. No path runs without an authenticated, authorized principal."""

from datetime import datetime, timedelta, timezone

import numpy as np
import cv2
import pytest
from fastapi.testclient import TestClient

from faceid import api
from faceid.auth import (
    Authenticator,
    InMemoryCredentialStore,
    Principal,
    hash_key,
)
from faceid.authz import ROLE_ACTIONS, Action, Unauthorized, require
from faceid.store import InMemoryStore

NOW = datetime(2026, 7, 10, tzinfo=timezone.utc)

EXPECTED_MATRIX = {
    "admin": {Action.ENROLL, Action.MATCH, Action.LIST, Action.PURGE, Action.RECONCILE,
              Action.MANAGE_CREDENTIALS},
    "operator": {Action.ENROLL, Action.MATCH, Action.LIST, Action.RECONCILE},
    "viewer": {Action.MATCH, Action.LIST},
}


# --------------------------------------------------------------------- authz matrix (one point)
def test_role_action_matrix_is_exact():
    for role, allowed in EXPECTED_MATRIX.items():
        p = Principal(principal_id=1, role=role, active=True)
        for action in Action:
            if action in allowed:
                require(p, action)  # must not raise
            else:
                with pytest.raises(Unauthorized):
                    require(p, action)


def test_require_rejects_none_and_unknown_role():
    with pytest.raises(Unauthorized):
        require(None, Action.MATCH)
    with pytest.raises(Unauthorized):
        require(Principal(1, "wizard", True), Action.MATCH)


# --------------------------------------------------------------------- authenticator
@pytest.fixture
def authn():
    return Authenticator(InMemoryCredentialStore())


def test_key_is_hashed_at_rest(authn):
    principal, raw = authn.issue("operator", "op-1")
    # the raw key is returned once and never stored; only its hash lives in the store
    stored = authn.store.get_by_hash(hash_key(raw))
    assert stored is not None and stored.principal_id == principal.principal_id
    assert authn.store.get_by_hash(raw) is None  # raw is not a lookup key


def test_verify_valid_invalid_and_deactivated(authn):
    principal, raw = authn.issue("operator", "op-1")
    assert authn.verify(raw).principal_id == principal.principal_id
    assert authn.verify("fkey_not_a_real_key") is None
    assert authn.verify("") is None
    assert authn.verify(None) is None
    authn.revoke(principal.principal_id)
    assert authn.verify(raw) is None  # deactivated -> rejected


def test_bootstrap_admin_only_once(authn):
    raw = authn.bootstrap_admin()
    assert raw is not None
    assert authn.verify(raw).role == "admin"
    assert authn.bootstrap_admin() is None  # refuses a second bootstrap once an admin exists


# --------------------------------------------------------------------- API auth wiring
def _blank_jpg():
    ok, buf = cv2.imencode(".jpg", np.full((200, 200, 3), 127, np.uint8))
    return buf.tobytes()


@pytest.fixture
def api_ctx(monkeypatch):
    creds = InMemoryCredentialStore()
    authn = Authenticator(creds)
    keys = {r: authn.issue(r, r)[1] for r in ("admin", "operator", "viewer")}
    dp, raw_dead = authn.issue("operator", "dead")
    authn.revoke(dp.principal_id)
    keys["deactivated"] = raw_dead

    gstore = InMemoryStore()
    api.app.dependency_overrides[api.get_store_dep] = lambda: gstore
    api.app.dependency_overrides[api.get_cred_store_dep] = lambda: creds
    client = TestClient(api.app)
    yield client, keys, gstore, creds
    api.app.dependency_overrides.clear()


def _hdr(key):
    return {"X-API-Key": key}


def test_no_or_bad_or_deactivated_credential_is_401(api_ctx):
    client, keys, *_ = api_ctx
    img = _blank_jpg()
    assert client.post("/match", files={"image": ("q.jpg", img, "image/jpeg")}).status_code == 401
    assert client.post("/match", files={"image": ("q.jpg", img, "image/jpeg")},
                       headers=_hdr("fkey_bogus")).status_code == 401
    assert client.post("/match", files={"image": ("q.jpg", img, "image/jpeg")},
                       headers=_hdr(keys["deactivated"])).status_code == 401


def test_viewer_forbidden_from_enroll_and_purge(api_ctx):
    client, keys, *_ = api_ctx
    r = client.post("/enroll", data={"name": "x", "consent_ref": "s"},
                    files=[("images", ("a.jpg", _blank_jpg(), "image/jpeg"))],
                    headers=_hdr(keys["viewer"]))
    assert r.status_code == 403
    assert client.delete("/identity/1", headers=_hdr(keys["viewer"])).status_code == 403


def test_operator_forbidden_from_managing_credentials(api_ctx):
    client, keys, *_ = api_ctx
    r = client.post("/credentials", json={"role": "viewer", "label": "v"},
                    headers=_hdr(keys["operator"]))
    assert r.status_code == 403


def test_admin_can_issue_credentials(api_ctx):
    client, keys, *_ = api_ctx
    r = client.post("/credentials", json={"role": "operator", "label": "new-op"},
                    headers=_hdr(keys["admin"]))
    assert r.status_code == 200
    assert r.json()["api_key"].startswith("fkey_")  # returned once


def test_viewer_can_match(api_ctx):
    client, keys, *_ = api_ctx
    r = client.post("/match", files={"image": ("q.jpg", _blank_jpg(), "image/jpeg")},
                    headers=_hdr(keys["viewer"]))
    assert r.status_code == 200
    assert r.json()["decision"] == "unknown"  # empty gallery


def test_audit_records_authenticated_principal(api_ctx, labeled_faces):
    client, keys, gstore, creds = api_ctx
    op_principal = creds.get_by_hash(hash_key(keys["operator"]))
    with open(labeled_faces[0][0], "rb") as fh:
        r = client.post("/enroll", data={"name": "p0", "consent_ref": "s0"},
                        files=[("images", ("a.jpg", fh, "image/jpeg"))],
                        headers=_hdr(keys["operator"]))
    assert r.status_code == 200
    enroll_audits = [a for a in gstore.audit_rows() if a["action"] == "enroll"]
    assert enroll_audits and enroll_audits[0]["operator"] == str(op_principal.principal_id)


def test_rate_limiter_buckets_by_principal(api_ctx, monkeypatch):
    from faceid.ratelimit import InMemoryRateLimiter
    monkeypatch.setattr(api, "_limiter", InMemoryRateLimiter(max_requests=2, window_s=60))
    client, keys, *_ = api_ctx
    img = _blank_jpg()

    def hit(key):
        return client.post("/match", files={"image": ("q.jpg", img, "image/jpeg")},
                           headers=_hdr(key)).status_code

    assert hit(keys["operator"]) == 200
    assert hit(keys["operator"]) == 200
    assert hit(keys["operator"]) == 429          # operator's 3rd blocked
    assert hit(keys["viewer"]) == 200            # different principal has its own bucket


def test_consent_gate_still_enforced_under_auth(api_ctx):
    client, keys, *_ = api_ctx
    r = client.post("/enroll", data={"name": "x", "consent_ref": ""},  # empty consent
                    files=[("images", ("a.jpg", _blank_jpg(), "image/jpeg"))],
                    headers=_hdr(keys["operator"]))
    assert 400 <= r.status_code < 500  # consent refusal survives auth
