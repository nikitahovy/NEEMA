"""Phase 3 — consent-gated gallery. Consent enforcement is the point of these tests.

Fixtures build real enrollable images on disk: three distinct faces from the `t1` group photo,
each saved as a padded sub-image (so the detector re-finds one face per file) plus a perturbed
"second capture" — giving 3 identities x 2 images through the real detect->align->embed path.
"""

from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest
from insightface.data import get_image

from faceid.config import get_settings
from faceid.consent import Consent, ConsentError
from faceid.detect import InsightFaceDetector, align_face
from faceid.embed import Embedder
from faceid.gallery import Gallery
from faceid.index import FaissIndex
from faceid.store import InMemoryStore

NOW = datetime(2026, 7, 9, tzinfo=timezone.utc)


def _valid_consent(subject="subject-a", days=365):
    return Consent(
        subject_ref=subject,
        purpose="access-control",
        granted_at=NOW,
        expires_at=NOW + timedelta(days=days),
        source="signed-form",
    )


def _perturb(img):
    out = cv2.convertScaleAbs(img, alpha=1.05, beta=12)
    return cv2.GaussianBlur(out, (3, 3), 0)


@pytest.fixture(scope="module")
def enroll_images(tmp_path_factory):
    """3 identities x 2 images (padded face + perturbed copy) written to disk. Returns paths."""
    d = tmp_path_factory.mktemp("enroll")
    img = get_image("t1")
    det = InsightFaceDetector(get_settings())
    faces = sorted(det.detect(img), key=lambda f: f.box[0])
    assert len(faces) >= 3
    h, w = img.shape[:2]
    people = {}
    for k in range(3):
        x1, y1, x2, y2 = faces[k].box
        pw, ph = (x2 - x1) * 0.6, (y2 - y1) * 0.6
        cx1, cy1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
        cx2, cy2 = min(w, int(x2 + pw)), min(h, int(y2 + ph))
        sub = img[cy1:cy2, cx1:cx2]
        pa, pb = d / f"id{k}_a.jpg", d / f"id{k}_b.jpg"
        cv2.imwrite(str(pa), sub)
        cv2.imwrite(str(pb), _perturb(sub))
        people[k] = [str(pa), str(pb)]
    return people


@pytest.fixture
def gallery():
    return Gallery(store=InMemoryStore(), settings=get_settings())


# ------------------------------------------------------------------ consent enforcement
def test_enroll_without_consent_raises(gallery, enroll_images):
    with pytest.raises(ConsentError):
        gallery.enroll("Alice", enroll_images[0], consent=None, now=NOW)


def test_enroll_with_expired_consent_raises(gallery, enroll_images):
    expired = Consent("subject-x", "access-control", granted_at=NOW - timedelta(days=800),
                      expires_at=NOW - timedelta(days=1), source="form")
    with pytest.raises(ConsentError):
        gallery.enroll("Bob", enroll_images[1], consent=expired, now=NOW)


def test_enroll_with_blank_consent_fields_raises(gallery, enroll_images):
    bad = Consent(subject_ref="", purpose="", granted_at=NOW, expires_at=None)
    with pytest.raises(ConsentError):
        gallery.enroll("Carol", enroll_images[2], consent=bad, now=NOW)


# ------------------------------------------------------------------ enroll + index size
def test_enroll_builds_gallery_of_expected_size(gallery, enroll_images):
    for k in range(3):
        gallery.enroll(f"person{k}", enroll_images[k], consent=_valid_consent(f"subject-{k}"), now=NOW)
    idx = FaissIndex.build_from_store(gallery.store)
    assert len(idx) == 6  # 3 identities x 2 images
    assert len(gallery.list_identities(now=NOW)) == 3


def test_every_enroll_writes_audit(gallery, enroll_images):
    gallery.enroll("person0", enroll_images[0], consent=_valid_consent(), now=NOW)
    enroll_audits = [a for a in gallery.store.audit_rows() if a["action"] == "enroll"]
    assert len(enroll_audits) == 1


# ------------------------------------------------------------------ purge = provably complete
def test_purge_removes_all_traces_and_audits(gallery, enroll_images):
    ids = {k: gallery.enroll(f"person{k}", enroll_images[k], consent=_valid_consent(f"s{k}"), now=NOW)
           for k in range(3)}
    embedder = Embedder(get_settings())
    det = InsightFaceDetector(get_settings())

    def query_vec(path):
        im = cv2.imread(path)
        f = max(det.detect(im), key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
        return embedder.embed(align_face(im, f, 112))

    q = query_vec(enroll_images[1][0])
    idx = FaissIndex.build_from_store(gallery.store)
    assert idx.search(q, k=1, query_version=embedder.version())[0][0] == ids[1]

    gallery.purge(ids[1], operator="tester")

    # store has no trace of identity 1
    assert all(row.identity_id != ids[1] for row in gallery.store.get_gallery())
    assert all(i.id != ids[1] for i in gallery.list_identities(now=NOW))
    # re-query against the rebuilt index does not return the purged identity
    idx2 = FaissIndex.build_from_store(gallery.store)
    assert all(identity != ids[1] for identity, _ in idx2.search(q, k=5, query_version=embedder.version()))
    # a purge audit row was written and durably records the id
    purge_audits = [a for a in gallery.store.audit_rows() if a["action"] == "purge"]
    assert any(str(ids[1]) in str(a.get("detail", "")) for a in purge_audits)


# ------------------------------------------------------------------ consent status in listing
def test_list_surfaces_consent_status(gallery, enroll_images):
    gallery.enroll("shortlived", enroll_images[0],
                   consent=_valid_consent("s0", days=10), now=NOW)
    active = gallery.list_identities(now=NOW)
    assert active[0].consent_status == "active"
    later = gallery.list_identities(now=NOW + timedelta(days=30))
    assert later[0].consent_status == "expired"
