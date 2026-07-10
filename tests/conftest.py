"""Shared test fixtures.

`labeled_faces` extracts up to 5 distinct faces from the InsightFace `t1` group photo, saving each
as a padded sub-image (so the 640px detector re-finds one face per file) plus a perturbed
"second capture". Returns {k: [image_a_path, image_b_path]} — image_a for enrollment, image_b as a
held-out genuine second photo for matching.
"""

import cv2
import pytest
from insightface.data import get_image

from faceid.config import get_settings
from faceid.detect import InsightFaceDetector


def _perturb(img):
    out = cv2.convertScaleAbs(img, alpha=1.05, beta=12)
    return cv2.GaussianBlur(out, (3, 3), 0)


@pytest.fixture(scope="session")
def labeled_faces(tmp_path_factory):
    d = tmp_path_factory.mktemp("faces")
    img = get_image("t1")
    det = InsightFaceDetector(get_settings())
    faces = sorted(det.detect(img), key=lambda f: f.box[0])
    assert len(faces) >= 5, f"need >=5 faces in t1, found {len(faces)}"
    h, w = img.shape[:2]
    people = {}
    for k in range(5):
        x1, y1, x2, y2 = faces[k].box
        pw, ph = (x2 - x1) * 0.6, (y2 - y1) * 0.6
        sub = img[max(0, int(y1 - ph)):min(h, int(y2 + ph)),
                  max(0, int(x1 - pw)):min(w, int(x2 + pw))]
        pa, pb = d / f"id{k}_a.jpg", d / f"id{k}_b.jpg"
        cv2.imwrite(str(pa), sub)
        cv2.imwrite(str(pb), _perturb(sub))
        people[k] = [str(pa), str(pb)]
    return people
