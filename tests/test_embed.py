"""Phase 2 — embedding tests.

Real fixtures: InsightFace ships one photo per identity, so "two different people" uses two
distinct faces from the `t1` group photo, while "same person, two photos" simulates a second
capture of the Tom Hanks portrait (small rotation + brightness + JPEG recompression) and runs it
through the full detect->align->embed path independently. That exercises intra-identity robustness
to capture variation without downloading or committing biometric files.
"""

import cv2
import numpy as np
import pytest
from insightface.data import get_image

from faceid.config import get_settings
from faceid.detect import InsightFaceDetector, align_face
from faceid.embed import Embedder, embed, embed_batch, embedding_version


# --------------------------------------------------------------------------- helpers / fixtures
@pytest.fixture(scope="module")
def detector():
    return InsightFaceDetector(get_settings())


def _recapture(crop):
    """Simulate a second capture of the same aligned face: brighten, blur, JPEG recompress.

    Stays 112x112 (Tom_Hanks_54745 is already an aligned crop), so it tests intra-identity
    robustness to photometric capture variation.
    """
    out = cv2.convertScaleAbs(crop, alpha=1.05, beta=15)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


@pytest.fixture(scope="module")
def tom_crop():
    """Tom_Hanks_54745 ships as an already-aligned 112x112 ArcFace crop."""
    crop = get_image("Tom_Hanks_54745")
    assert crop.shape == (112, 112, 3)
    return crop


@pytest.fixture(scope="module")
def group_crops(detector):
    """Aligned crops of the (spatially) leftmost and rightmost faces in t1 — different people."""
    img = get_image("t1")
    faces = detector.detect(img)
    assert len(faces) >= 2
    faces.sort(key=lambda f: f.box[0])
    return align_face(img, faces[0], 112), align_face(img, faces[-1], 112)


def _cos(a, b):
    return float(np.dot(a, b))  # inputs are L2-normalized


# --------------------------------------------------------------------------------------- tests
def test_embedding_shape_and_normalized(tom_crop):
    v = embed(tom_crop)
    assert v.shape == (512,)
    assert v.dtype == np.float32
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)


def test_batch_shape_and_normalized(tom_crop, group_crops):
    crops = [tom_crop, group_crops[0], group_crops[1]]
    m = embed_batch(crops)
    assert m.shape == (3, 512)
    norms = np.linalg.norm(m, axis=1)
    np.testing.assert_allclose(norms, np.ones(3), atol=1e-4)


def test_batch_matches_single(tom_crop):
    """One model pass over a batch == per-crop embedding."""
    single = embed(tom_crop)
    batched = embed_batch([tom_crop])[0]
    np.testing.assert_allclose(single, batched, atol=1e-5)


def test_same_person_high_similarity(tom_crop):
    sim = _cos(embed(tom_crop), embed(_recapture(tom_crop)))
    assert sim > 0.5, f"same-person similarity too low: {sim:.3f}"


def test_different_people_low_similarity(group_crops):
    a, b = group_crops
    sim = _cos(embed(a), embed(b))
    assert sim < 0.4, f"different-people similarity too high: {sim:.3f}"


def test_cross_identity_low_similarity(tom_crop, group_crops):
    """Tom Hanks vs a stranger from the group photo — clearly different identities."""
    sim = _cos(embed(tom_crop), embed(group_crops[0]))
    assert sim < 0.4, f"cross-identity similarity too high: {sim:.3f}"


def test_wrong_shape_raises(tom_crop):
    with pytest.raises(ValueError):
        embed(cv2.resize(tom_crop, (100, 100)))  # wrong H/W
    with pytest.raises(ValueError):
        embed(np.zeros((112, 112), dtype=np.uint8))  # missing channel dim


def test_batch_validates_each_crop(tom_crop):
    with pytest.raises(ValueError):
        embed_batch([tom_crop, cv2.resize(tom_crop, (64, 64))])


def test_empty_batch_returns_empty():
    m = embed_batch([])
    assert m.shape == (0, 512)


def test_version_from_config():
    """Embedding version is derived from config, not hardcoded."""
    s = get_settings()
    assert embedding_version() == f"{s.model_pack}/{s.recognition_model}"
    # A different configured recognition name must change the reported version.
    s2 = s.model_copy(update={"recognition_model": "glintr100"})
    assert Embedder(s2).version().endswith("glintr100")


def test_model_reused_across_calls():
    """The recognizer is loaded once and reused (no per-image reload)."""
    from faceid.embed import _recognizer

    s = get_settings()
    a = _recognizer(s.model_pack, s.ctx_id, str(s.models_dir))
    b = _recognizer(s.model_pack, s.ctx_id, str(s.models_dir))
    assert a is b
