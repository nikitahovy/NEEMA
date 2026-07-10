import json
import os

import numpy as np
import pytest

from faceid.config import get_settings
from faceid.detect import (
    InsightFaceDetector,
    NimDetector,
    align_face,
    get_detector,
)


@pytest.fixture(scope="module")
def face_image():
    """InsightFace's bundled sample portrait (BGR). No download, known face."""
    from insightface.data import get_image

    return get_image("t1")


@pytest.fixture(scope="module")
def no_face_image():
    """A flat gray image — contains no face."""
    return np.full((480, 640, 3), 127, dtype=np.uint8)


@pytest.fixture(scope="module")
def insight_detector():
    return InsightFaceDetector(get_settings())


# ---------------------------------------------------------------- InsightFace backend
def test_insightface_detects_face(insight_detector, face_image):
    faces = insight_detector.detect(face_image)
    assert len(faces) >= 1
    f = faces[0]
    assert f.landmarks.shape == (5, 2)
    assert 0.0 <= f.det_score <= 1.0


def test_insightface_alignment_shape(insight_detector, face_image):
    faces = insight_detector.detect(face_image)
    crop = align_face(face_image, faces[0], get_settings().image_size)
    assert crop.shape == (112, 112, 3)
    assert crop.dtype == np.uint8


def test_insightface_no_face_returns_empty(insight_detector, no_face_image):
    assert insight_detector.detect(no_face_image) == []


# ---------------------------------------------------------------- NIM backend (mocked)
class _FakeResp:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    """Stand-in httpx client: returns preset boxes, records the call."""

    def __init__(self, payload: dict):
        self._payload = payload
        self.calls = []

    def post(self, url, json=None, headers=None):  # noqa: A002
        self.calls.append({"url": url, "json": json, "headers": headers})
        return _FakeResp(self._payload)


def _nim_settings():
    return get_settings().model_copy(
        update={
            "detector_backend": "nim",
            "nvidia_nim_endpoint": "https://example.test/facedetect",
            "nvidia_nim_api_key": "nvapi-fake",
        }
    )


def test_nim_parsing_and_landmark_step(insight_detector, face_image):
    """NIM returns boxes only; the local landmark step + alignment must yield a 112x112 crop.

    We seed the fake NIM response with the *real* face box (from InsightFace) so the IoU
    landmark-matching finds the corresponding SCRFD landmarks.
    """
    truth = insight_detector.detect(face_image)[0]
    x1, y1, x2, y2 = [float(v) for v in truth.box]
    payload = {"bounding_boxes": [{"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2, "confidence": 0.97}]}

    det = NimDetector(_nim_settings(), http_client=_FakeClient(payload))
    faces = det.detect(face_image)

    assert len(faces) == 1
    assert faces[0].det_score == pytest.approx(0.97)
    # Borrowed landmarks should match SCRFD's for the same face.
    np.testing.assert_allclose(faces[0].landmarks, truth.landmarks, rtol=0, atol=1.0)
    crop = align_face(face_image, faces[0], 112)
    assert crop.shape == (112, 112, 3)


def test_nim_empty_response_returns_empty(face_image):
    det = NimDetector(_nim_settings(), http_client=_FakeClient({"bounding_boxes": []}))
    assert det.detect(face_image) == []


def test_nim_normalized_coords_scaled(insight_detector, face_image):
    """Boxes given as normalized (0..1) coords are scaled back to pixels."""
    h, w = face_image.shape[:2]
    truth = insight_detector.detect(face_image)[0]
    x1, y1, x2, y2 = [float(v) for v in truth.box]
    payload = {
        "bounding_boxes": [
            {"x_min": x1 / w, "y_min": y1 / h, "x_max": x2 / w, "y_max": y2 / h, "confidence": 0.9}
        ]
    }
    det = NimDetector(_nim_settings(), http_client=_FakeClient(payload))
    faces = det.detect(face_image)
    assert len(faces) == 1


# ---------------------------------------------------------------- NIM backend (live, opt-in)
# Opt-in: build.nvidia.com has NO hosted face-detect NIM, so key presence isn't enough.
# Set FACEID_NIM_LIVE=1 only when NVIDIA_NIM_ENDPOINT points at a real (self-hosted) FaceDetect NIM.
@pytest.mark.skipif(
    os.getenv("FACEID_NIM_LIVE") != "1",
    reason="set FACEID_NIM_LIVE=1 with a real self-hosted FaceDetect NIM endpoint to run",
)
def test_nim_live(face_image):
    det = get_detector(get_settings().model_copy(update={"detector_backend": "nim"}))
    faces = det.detect(face_image)
    assert len(faces) >= 1
    crop = align_face(face_image, faces[0], 112)
    assert crop.shape == (112, 112, 3)


# ---------------------------------------------------------------- backend swap is config-only
def test_backend_swap_is_config_only(face_image):
    s_if = get_settings().model_copy(update={"detector_backend": "insightface"})
    assert type(get_detector(s_if)).__name__ == "InsightFaceDetector"
