"""Manual Phase 1 check: run the configured backend on an image, report faces + crop shape.

    uv run python scripts/detect_demo.py path/to/face.jpg
    FACEID_DETECTOR_BACKEND=nim uv run python scripts/detect_demo.py path/to/face.jpg

With no image path, uses InsightFace's bundled sample face.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402

from faceid.config import get_settings  # noqa: E402
from faceid.detect import align_face, get_detector  # noqa: E402


def main(argv: list[str]) -> int:
    s = get_settings()
    if len(argv) >= 2:
        img = cv2.imread(argv[1])
        if img is None:
            print(f"could not read image: {argv[1]}")
            return 2
        src = argv[1]
    else:
        from insightface.data import get_image

        img = get_image("t1")  # bundled sample, BGR
        src = "insightface sample 't1'"

    print(f"backend = {s.detector_backend}   image = {src}   shape = {img.shape}")
    det = get_detector(s)
    faces = det.detect(img)
    print(f"faces detected: {len(faces)}")
    for i, f in enumerate(faces):
        crop = align_face(img, f, s.image_size)
        box = [round(float(x), 1) for x in f.box]
        print(f"  face[{i}] score={f.det_score:.3f} box={box} aligned_crop={crop.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
