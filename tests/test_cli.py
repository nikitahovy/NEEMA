"""Phase 5 — CLI. Plumbing over Gallery/Matcher; consent gate and hash-only preserved."""

import re

import pytest
from typer.testing import CliRunner

from faceid import cli
from faceid.auth import Authenticator, InMemoryCredentialStore
from faceid.store import InMemoryStore

runner = CliRunner()


@pytest.fixture
def store(monkeypatch):
    """All CLI commands in a test share one in-memory store, run as a real authenticated admin."""
    s = InMemoryStore()
    monkeypatch.setattr(cli, "_store", lambda: s)
    creds = InMemoryCredentialStore()
    _, raw = Authenticator(creds).issue("admin", "test-admin")
    monkeypatch.setattr(cli, "_cred_store", lambda: creds)
    monkeypatch.setenv("FACEID_API_KEY", raw)  # no bypass: commands authenticate this key
    return s


def _enroll(name, consent, path):
    return runner.invoke(cli.app, ["enroll", "--name", name, "--consent", consent, path])


def _id_from(output):
    m = re.search(r"identity_id:\s*(\d+)", output)
    assert m, f"no identity_id in output: {output}"
    return int(m.group(1))


def test_enroll_then_match_same_person(store, labeled_faces):
    r = _enroll("person0", "subject-0", labeled_faces[0][0])
    assert r.exit_code == 0, r.output
    identity_id = _id_from(r.output)

    m = runner.invoke(cli.app, ["match", labeled_faces[0][1]])
    assert m.exit_code == 0, m.output
    assert "identity" in m.output.lower()
    assert str(identity_id) in m.output


def test_enroll_without_consent_refused(store, labeled_faces):
    r = _enroll("person0", "", labeled_faces[0][0])  # empty consent ref
    assert r.exit_code != 0
    assert "consent" in r.output.lower()


def test_match_unknown_face_is_not_error(store, labeled_faces):
    _enroll("person0", "subject-0", labeled_faces[0][0])
    m = runner.invoke(cli.app, ["match", labeled_faces[4][0]])  # person4 not enrolled
    assert m.exit_code == 0
    assert "unknown" in m.output.lower()


def test_purge_then_match_unknown(store, labeled_faces):
    r = _enroll("person0", "subject-0", labeled_faces[0][0])
    identity_id = _id_from(r.output)
    p = runner.invoke(cli.app, ["purge", str(identity_id), "--yes"])
    assert p.exit_code == 0, p.output
    m = runner.invoke(cli.app, ["match", labeled_faces[0][1]])
    assert m.exit_code == 0
    assert "unknown" in m.output.lower()


def test_list_shows_consent_status(store, labeled_faces):
    _enroll("person0", "subject-0", labeled_faces[0][0])
    r = runner.invoke(cli.app, ["list"])
    assert r.exit_code == 0
    assert "person0" in r.output
    assert "active" in r.output.lower()
