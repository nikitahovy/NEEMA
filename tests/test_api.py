"""Phase 5 — FastAPI. Consent-refused and unknown are clean 4xx/200, never 500. Hash-only."""

import pytest
from fastapi.testclient import TestClient

from faceid import api
from faceid.auth import Authenticator, InMemoryCredentialStore
from faceid.store import InMemoryStore


@pytest.fixture
def client():
    store = InMemoryStore()
    creds = InMemoryCredentialStore()
    _, raw = Authenticator(creds).issue("admin", "test-admin")  # real authenticated principal
    api.app.dependency_overrides[api.get_store_dep] = lambda: store
    api.app.dependency_overrides[api.get_cred_store_dep] = lambda: creds
    with TestClient(api.app, headers={"X-API-Key": raw}) as c:
        yield c
    api.app.dependency_overrides.clear()


def _enroll(client, name, consent_ref, path):
    with open(path, "rb") as fh:
        return client.post(
            "/enroll",
            data={"name": name, "consent_ref": consent_ref},
            files=[("images", ("a.jpg", fh, "image/jpeg"))],
        )


def _match(client, path):
    with open(path, "rb") as fh:
        return client.post("/match", files={"image": ("q.jpg", fh, "image/jpeg")})


def test_enroll_then_match_same_person(client, labeled_faces):
    r = _enroll(client, "person0", "subject-0", labeled_faces[0][0])
    assert r.status_code == 200, r.text
    identity_id = r.json()["identity_id"]

    m = _match(client, labeled_faces[0][1])
    assert m.status_code == 200, m.text
    body = m.json()
    assert body["decision"] == "identity"
    assert body["identity_id"] == identity_id


def test_enroll_without_consent_is_4xx(client, labeled_faces):
    r = _enroll(client, "person0", "", labeled_faces[0][0])
    assert 400 <= r.status_code < 500
    assert "consent" in r.text.lower()


def test_match_unknown_is_200_not_error(client, labeled_faces):
    _enroll(client, "person0", "subject-0", labeled_faces[0][0])
    m = _match(client, labeled_faces[4][0])  # not enrolled
    assert m.status_code == 200
    assert m.json()["decision"] == "unknown"
    assert m.json()["identity_id"] is None


def test_delete_then_match_unknown(client, labeled_faces):
    r = _enroll(client, "person0", "subject-0", labeled_faces[0][0])
    identity_id = r.json()["identity_id"]
    d = client.delete(f"/identity/{identity_id}")
    assert d.status_code == 200
    assert "audit" in d.json()

    m = _match(client, labeled_faces[0][1])
    assert m.status_code == 200
    assert m.json()["decision"] == "unknown"


def test_match_response_has_hash_not_raw_image(client, labeled_faces):
    _enroll(client, "person0", "subject-0", labeled_faces[0][0])
    m = _match(client, labeled_faces[0][1])
    body = m.json()
    assert len(body["query_image_hash"]) == 64
    # no raw image smuggled back
    for k in ("image", "image_b64", "raw", "bytes"):
        assert k not in body


def test_identities_lists_consent_status(client, labeled_faces):
    _enroll(client, "person0", "subject-0", labeled_faces[0][0])
    r = client.get("/identities")
    assert r.status_code == 200
    items = r.json()
    assert any(i["name"] == "person0" and i["consent_status"] == "active" for i in items)
