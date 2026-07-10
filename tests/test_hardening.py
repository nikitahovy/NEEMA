"""Phase 7 — hardening. Consent/privacy guarantees enforced at RUNTIME, not just structurally."""

import io
import logging
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from faceid.config import get_settings
from faceid.consent import Consent
from faceid.gallery import Gallery
from faceid.log import RawDataRedactionFilter, get_logger
from faceid.match import Matcher
from faceid.ratelimit import InMemoryRateLimiter
from faceid.store import InMemoryStore

NOW = datetime(2026, 7, 9, tzinfo=timezone.utc)


def _consent(sub, days):
    return Consent(sub, "access-control", granted_at=NOW,
                   expires_at=NOW + timedelta(days=days), source="form")


@pytest.fixture
def gallery():
    return Gallery(store=InMemoryStore(), settings=get_settings())


# ---------------------------------------------------------------- consent expiry at query time
def test_expired_consent_returns_unknown_and_lists_expired(gallery, labeled_faces):
    gallery.enroll("person0", [labeled_faces[0][0]], consent=_consent("s0", days=10), now=NOW)
    matcher = Matcher(store=gallery.store, settings=get_settings())

    valid = matcher.identify(labeled_faces[0][1], now=NOW)
    assert valid.decision == "identity"

    later = NOW + timedelta(days=30)  # consent expired 20 days ago
    expired = matcher.identify(labeled_faces[0][1], now=later)
    assert expired.decision == "unknown"
    assert expired.identity_id is None

    listed = gallery.list_identities(now=later)
    assert listed[0].consent_status == "expired"


# ---------------------------------------------------------------- reconcile sweep
def test_reconcile_deactivates_expired_and_audits(gallery, labeled_faces):
    gallery.enroll("person0", [labeled_faces[0][0]], consent=_consent("s0", days=10), now=NOW)
    later = NOW + timedelta(days=30)

    deactivated = gallery.reconcile(now=later, operator="ops")
    assert len(deactivated) == 1

    listed = gallery.list_identities(now=later)
    assert listed[0].active is False
    assert any(a["action"] == "deactivate" for a in gallery.store.audit_rows())


# ---------------------------------------------------------------- right to be forgotten
def test_purge_leaves_no_traces_and_audit_is_pii_free(gallery, labeled_faces):
    secret_name = "SECRET_RTBF_Name"
    identity_id = gallery.enroll(secret_name, [labeled_faces[0][0]],
                                 consent=_consent("subject-rtbf", days=365), now=NOW)
    gallery.purge(identity_id, operator="ops")

    # no biometric or identity trace remains
    assert gallery.store.get_gallery(now=NOW) == []
    assert all(i.id != identity_id for i in gallery.list_identities(now=NOW))

    purge_rows = [a for a in gallery.store.audit_rows() if a["action"] == "purge"]
    assert purge_rows, "purge must write an audit row"
    row = purge_rows[0]
    # accountability id survives...
    assert str(identity_id) in str(row.get("detail"))
    # ...but no PII (name) and no biometric anywhere in the audit row
    for a in gallery.store.audit_rows():
        blob = str(a)
        assert secret_name not in blob
        assert "ndarray" not in blob
        assert not re.search(r"0\.\d{4,}", blob)  # no raw embedding floats


def test_audit_has_no_update_or_delete_path():
    # append-only in intent: no mutation/removal API beyond the documented purge record.
    assert not hasattr(InMemoryStore, "update_audit")
    assert not hasattr(InMemoryStore, "delete_audit")


# ---------------------------------------------------------------- structural hash-only logging
def test_logs_contain_no_raw_image_or_embedding():
    buf = io.StringIO()
    logger = get_logger("faceid.hardening_test")
    handler = logging.StreamHandler(buf)
    handler.addFilter(RawDataRedactionFilter())  # defense in depth: also on the handler
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    embedding = np.random.rand(512).astype(np.float32)
    image_bytes = b"\xff\xd8\xff" + b"RAWJPEGBYTES" * 40

    logger.info("query embedding=%s", embedding)
    logger.info("uploaded image=%s", image_bytes)
    logger.info("safe hash=%s", "a" * 64)  # a hash is fine and must survive

    out = buf.getvalue()
    assert "REDACTED" in out
    assert "RAWJPEGBYTES" not in out
    assert not re.search(r"0\.\d{4,}", out)  # no embedding float values leaked
    assert "a" * 64 in out                    # the hash line is not over-redacted


# ---------------------------------------------------------------- rate limiting
def test_rate_limiter_blocks_past_limit_keyed_by_principal():
    rl = InMemoryRateLimiter(max_requests=3, window_s=60)
    assert all(rl.allow("alice") for _ in range(3))
    assert rl.allow("alice") is False          # 4th blocked
    assert rl.allow("bob") is True             # different principal is independent
