from faceid.config import get_settings
from faceid.detect import InsightFaceDetector, NimDetector, get_detector
from faceid.detect import NimDetectionError
import pytest


def test_defaults_load():
    s = get_settings()
    assert s.detector_backend == "insightface"
    assert s.model_pack == "buffalo_l"
    assert s.image_size == 112
    assert s.match_top_k == 5


def test_factory_insightface():
    s = get_settings().model_copy(update={"detector_backend": "insightface"})
    assert isinstance(get_detector(s), InsightFaceDetector)


def test_factory_unknown_raises():
    s = get_settings().model_copy(update={"detector_backend": "bogus"})
    with pytest.raises(ValueError):
        get_detector(s)


def test_factory_nim_requires_creds():
    s = get_settings().model_copy(
        update={"detector_backend": "nim", "nvidia_nim_endpoint": None, "nvidia_nim_api_key": None}
    )
    with pytest.raises(NimDetectionError):
        get_detector(s)
