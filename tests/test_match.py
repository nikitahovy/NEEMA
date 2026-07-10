"""Phase 4 — matching + threshold decision. `unknown` is a first-class outcome."""

from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from faceid.config import get_settings
from faceid.consent import Consent
from faceid.gallery import Gallery
from faceid.index import VersionMismatch
from faceid.match import MatchResult, Matcher
from faceid.store import InMemoryStore

NOW = datetime(2026, 7, 9, tzinfo=timezone.utc)


def _consent(sub):
    return Consent(sub, "access-control", granted_at=NOW,
                   expires_at=NOW + timedelta(days=365), source="form")


@pytest.fixture
def matcher(labeled_faces):
    """Enroll people 0,1,2 (image_a only). People 3,4 stay unenrolled."""
    store = InMemoryStore()
    gallery = Gallery(store=store, settings=get_settings())
    ids = {}
    for k in range(3):
        ids[k] = gallery.enroll(f"person{k}", [labeled_faces[k][0]], consent=_consent(f"s{k}"),
                                now=NOW)
    m = Matcher(store=store, settings=get_settings())
    m.enrolled_ids = ids  # attach for assertions
    return m


def test_enrolled_subject_matches_correct_identity(matcher, labeled_faces):
    # query with the held-out second photo (image_b) of person0
    result = matcher.identify(labeled_faces[0][1], k=5)
    assert isinstance(result, MatchResult)
    assert result.decision == "identity"
    assert result.identity_id == matcher.enrolled_ids[0]
    assert result.score >= get_settings().match_threshold


def test_non_enrolled_face_is_unknown(matcher, labeled_faces):
    # person4 was never enrolled
    result = matcher.identify(labeled_faces[4][0], k=5)
    assert result.decision == "unknown"
    assert result.identity_id is None


def test_topk_returned_and_ordered(matcher, labeled_faces):
    result = matcher.identify(labeled_faces[0][1], k=3)
    scores = [c.score for c in result.candidates]
    assert 0 < len(result.candidates) <= 3
    assert scores == sorted(scores, reverse=True)


def test_identify_writes_audit(matcher, labeled_faces):
    matcher.identify(labeled_faces[0][1])
    matches = [a for a in matcher.store.audit_rows() if a["action"] == "match"]
    assert len(matches) == 1
    row = matches[0]
    assert row["query_image_hash"]  # hash recorded
    assert row["decision"] in ("identity", "unknown")


def test_audit_stores_hash_not_raw_image(matcher, labeled_faces):
    matcher.identify(labeled_faces[0][1])
    row = [a for a in matcher.store.audit_rows() if a["action"] == "match"][0]
    assert isinstance(row["query_image_hash"], str) and len(row["query_image_hash"]) == 64


def test_version_guard_refuses_mismatched_query(matcher, labeled_faces):
    class _StubEmbedder:
        def __init__(self, real):
            self._real = real
        def version(self):
            return "other/model"
        def embed(self, crop):
            return self._real.embed(crop)

    matcher.embedder = _StubEmbedder(matcher.embedder)
    with pytest.raises(VersionMismatch):
        matcher.identify(labeled_faces[0][1])


def test_threshold_comes_from_config(matcher, labeled_faces):
    """Raising the threshold above the genuine score flips identity -> unknown."""
    high = get_settings().model_copy(update={"match_threshold": 0.999})
    matcher.settings = high
    result = matcher.identify(labeled_faces[0][1])
    # a genuine second photo scores high but < 0.999, so it must become unknown
    assert result.decision == "unknown"
