"""Phase 1 — face detection + alignment.

A `Detector` takes a BGR image (numpy HxWx3, OpenCV convention) and returns a list of `Face`
objects (bounding box, detection score, 5-point landmarks). Alignment to the canonical
112x112 ArcFace crop is a shared helper (`align_face`) used by every backend, so crops are
byte-for-byte comparable regardless of which detector produced the landmarks.

Two backends, chosen by config (`FACEID_DETECTOR_BACKEND`):
  - InsightFaceDetector  : RetinaFace/SCRFD, offline, returns boxes + 5 landmarks in one call.
  - NimDetector          : NVIDIA NIM (build.nvidia.com) returns boxes only; a local landmark
                           step supplies the 5 points alignment needs (see below).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
from insightface.utils import face_align

from faceid.config import Settings, get_settings


@dataclass
class Face:
    """A detected face. Coordinates are in the source image's pixel space."""

    box: np.ndarray  # (4,) float32: x1, y1, x2, y2
    det_score: float
    landmarks: np.ndarray  # (5, 2) float32: left-eye, right-eye, nose, left-mouth, right-mouth


@runtime_checkable
class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Face]:
        """Return all faces found in `image` (BGR). Empty list if none."""
        ...


# --------------------------------------------------------------------------------------
# Shared alignment
# --------------------------------------------------------------------------------------
def align_face(image: np.ndarray, face: Face, image_size: int = 112) -> np.ndarray:
    """Warp `face` to the canonical ArcFace crop using its 5 landmarks.

    Returns an (image_size, image_size, 3) BGR array. Uses insightface's `norm_crop`,
    the same routine InsightFace uses internally for recognition — identical for every
    backend, since both feed it the same 5-point landmark convention.
    """
    return face_align.norm_crop(image, landmark=face.landmarks, image_size=image_size)


def align_faces(image: np.ndarray, faces: list[Face], image_size: int = 112) -> list[np.ndarray]:
    return [align_face(image, f, image_size) for f in faces]


# --------------------------------------------------------------------------------------
# Shared InsightFace model bundle (loads buffalo_l once; downloads on first use)
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _face_app(pack: str, det_w: int, det_h: int, ctx_id: int, root: str):
    """Lazy singleton InsightFace app (SCRFD detector + landmarks). CPU when ctx_id < 0.

    `root` keeps the model pack inside the project (gitignored) rather than ~/.insightface.
    """
    from insightface.app import FaceAnalysis

    providers = ["CPUExecutionProvider"] if ctx_id < 0 else [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    # Only the detection module is needed for Phase 1; skip recognition/genderage to stay light.
    app = FaceAnalysis(
        name=pack, root=root, allowed_modules=["detection"], providers=providers
    )
    app.prepare(ctx_id=ctx_id, det_size=(det_w, det_h))
    return app


# --------------------------------------------------------------------------------------
# Backend 1: InsightFace (default, offline)
# --------------------------------------------------------------------------------------
class InsightFaceDetector:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def _app(self):
        s = self.settings
        return _face_app(s.model_pack, s.det_size[0], s.det_size[1], s.ctx_id, str(s.models_dir))

    def detect(self, image: np.ndarray) -> list[Face]:
        faces = self._app().get(image)
        out: list[Face] = []
        for f in faces:
            out.append(
                Face(
                    box=np.asarray(f.bbox, dtype=np.float32),
                    det_score=float(f.det_score),
                    landmarks=np.asarray(f.kps, dtype=np.float32),
                )
            )
        return out


# --------------------------------------------------------------------------------------
# Backend 2: NVIDIA NIM (build.nvidia.com) — boxes only + local landmark step
# --------------------------------------------------------------------------------------
def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (area_a + area_b - inter + 1e-9))


class NimDetectionError(RuntimeError):
    """The NIM endpoint returned an unusable response."""


class NimDetector:
    """Detection via NVIDIA NIM; landmarks via a local step.

    NVIDIA's FaceDetect NIM returns bounding boxes + confidence only — no landmarks. ArcFace
    alignment needs 5 points, so we source them locally: a single SCRFD pass over the image
    yields (box, kps) candidates, and each NIM box is matched to the best-overlapping SCRFD
    detection by IoU to borrow its landmarks. On a real GPU deployment you'd swap this landmark
    step for a dedicated landmark model behind the same `_landmarks_for_boxes` method; the NIM
    call and parsing are unchanged.
    """

    IOU_MATCH = 0.3

    def __init__(self, settings: Settings | None = None, http_client=None):
        self.settings = settings or get_settings()
        if not self.settings.nvidia_nim_endpoint or not self.settings.nvidia_nim_api_key:
            raise NimDetectionError(
                "NimDetector needs NVIDIA_NIM_ENDPOINT and NVIDIA_NIM_API_KEY (set them in .env)."
            )
        self._client = http_client  # inject for tests; else lazily create httpx client

    # ---- HTTP ----
    def _post(self, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.settings.nvidia_nim_api_key}",
            "Accept": "application/json",
        }
        if self._client is not None:
            resp = self._client.post(
                self.settings.nvidia_nim_endpoint, json=payload, headers=headers
            )
        else:
            import httpx

            resp = httpx.post(
                self.settings.nvidia_nim_endpoint,
                json=payload,
                headers=headers,
                timeout=self.settings.nim_timeout_s,
            )
        if resp.status_code >= 400:
            raise NimDetectionError(f"NIM HTTP {resp.status_code}: {resp.text[:500]}")
        return resp.json()

    @staticmethod
    def _encode(image: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", image)
        if not ok:
            raise NimDetectionError("failed to JPEG-encode image for NIM")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    # ---- Response parsing (defensive: NIM payload shapes vary) ----
    @staticmethod
    def _parse_boxes(payload: dict, img_w: int, img_h: int) -> list[tuple[np.ndarray, float]]:
        """Extract [(box xyxy, score)] from a NIM response. Handles common shapes."""
        # Find the list of detections under any of the usual keys.
        dets = None
        for key in ("bounding_boxes", "boxes", "detections", "predictions", "data"):
            if isinstance(payload.get(key), list):
                dets = payload[key]
                break
        if dets is None and isinstance(payload.get("data"), dict):
            for key in ("bounding_boxes", "boxes", "detections"):
                if isinstance(payload["data"].get(key), list):
                    dets = payload["data"][key]
                    break
        if dets is None:
            raise NimDetectionError(
                f"could not locate detections in NIM response; keys={list(payload)[:10]}"
            )

        out: list[tuple[np.ndarray, float]] = []
        for d in dets:
            score = float(d.get("confidence", d.get("score", d.get("probability", 1.0))))
            box = NimDetector._extract_box(d, img_w, img_h)
            if box is not None:
                out.append((box, score))
        return out

    @staticmethod
    def _extract_box(d: dict, img_w: int, img_h: int) -> np.ndarray | None:
        # xyxy keys
        if all(k in d for k in ("x_min", "y_min", "x_max", "y_max")):
            b = np.array([d["x_min"], d["y_min"], d["x_max"], d["y_max"]], dtype=np.float32)
        elif all(k in d for k in ("left", "top", "right", "bottom")):
            b = np.array([d["left"], d["top"], d["right"], d["bottom"]], dtype=np.float32)
        # xywh
        elif all(k in d for k in ("x", "y", "width", "height")):
            b = np.array(
                [d["x"], d["y"], d["x"] + d["width"], d["y"] + d["height"]], dtype=np.float32
            )
        elif isinstance(d.get("bbox"), (list, tuple)) and len(d["bbox"]) == 4:
            x, y, w, h = d["bbox"]
            b = np.array([x, y, x + w, y + h], dtype=np.float32)
        else:
            return None
        # If coords look normalized (<=1), scale to pixels.
        if float(b.max()) <= 1.5:
            b = b * np.array([img_w, img_h, img_w, img_h], dtype=np.float32)
        return b

    # ---- Landmark step ----
    def _landmarks_for_boxes(
        self, image: np.ndarray, boxes: list[np.ndarray]
    ) -> list[np.ndarray | None]:
        s = self.settings
        app = _face_app(s.model_pack, s.det_size[0], s.det_size[1], s.ctx_id, str(s.models_dir))
        candidates = [
            (np.asarray(f.bbox, dtype=np.float32), np.asarray(f.kps, dtype=np.float32))
            for f in app.get(image)
        ]
        result: list[np.ndarray | None] = []
        for box in boxes:
            best_kps, best_iou = None, self.IOU_MATCH
            for cbox, ckps in candidates:
                v = _iou(box, cbox)
                if v >= best_iou:
                    best_iou, best_kps = v, ckps
            result.append(best_kps)
        return result

    def detect(self, image: np.ndarray) -> list[Face]:
        h, w = image.shape[:2]
        payload = {"input": [{"type": "image_url", "url": f"data:image/jpeg;base64,{self._encode(image)}"}]}
        parsed = self._parse_boxes(self._post(payload), w, h)
        if not parsed:
            return []
        boxes = [b for b, _ in parsed]
        kps_list = self._landmarks_for_boxes(image, boxes)
        out: list[Face] = []
        for (box, score), kps in zip(parsed, kps_list):
            if kps is None:  # no landmarks -> cannot align; drop this box
                continue
            out.append(Face(box=box, det_score=score, landmarks=kps))
        return out


# --------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------
def get_detector(settings: Settings | None = None) -> Detector:
    settings = settings or get_settings()
    backend = settings.detector_backend.lower()
    if backend == "insightface":
        return InsightFaceDetector(settings)
    if backend == "nim":
        return NimDetector(settings)
    raise ValueError(
        f"unknown detector backend {backend!r}; expected 'insightface' or 'nim'"
    )
