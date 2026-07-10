"""Phase 2 — embedding.

Turn an aligned 112x112 crop (BGR, from `detect.align_face`) into a 512-d L2-normalized ArcFace
identity vector. The recognition model is discovered in the configured pack and loaded once, then
reused across every call. The embedding *version* is pulled from config (`model_pack` +
`recognition_model`) — changing it invalidates a gallery, so it must be recorded, never hardcoded.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from insightface import model_zoo

from faceid.config import Settings, get_settings

# Silence ORT's benign dynamic-batch output-shape warning (batch>1 vs exported [1,512] metadata).
ort.set_default_logger_severity(3)

# Model packs bundle several ONNX files; these are never the recognition model.
_NON_RECOGNITION = {"det_10g", "1k3d68", "2d106det", "genderage", "scrfd_10g_bnkps"}


class EmbeddingError(RuntimeError):
    """The recognition model is missing, mismatched, or produced the wrong shape."""


@lru_cache(maxsize=4)
def _recognizer(pack: str, ctx_id: int, root: str):
    """Load the recognition (ArcFace) model from the pack, once. CPU when ctx_id < 0."""
    pack_dir = Path(root) / "models" / pack
    onnx_files = sorted(pack_dir.glob("*.onnx"))
    if not onnx_files:
        raise EmbeddingError(f"no ONNX models found in {pack_dir} (is the pack downloaded?)")

    providers = ["CPUExecutionProvider"] if ctx_id < 0 else [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    # Try likely recognition files before the known non-recognition ones (avoids loading the
    # heavy landmark model just to inspect its taskname).
    ordered = [f for f in onnx_files if f.stem not in _NON_RECOGNITION] + [
        f for f in onnx_files if f.stem in _NON_RECOGNITION
    ]
    for f in ordered:
        model = model_zoo.get_model(str(f), providers=providers)
        if getattr(model, "taskname", None) == "recognition":
            model.prepare(ctx_id=ctx_id)
            return model
    raise EmbeddingError(f"no recognition model found in {pack_dir}")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


class Embedder:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def _model(self):
        s = self.settings
        model = _recognizer(s.model_pack, s.ctx_id, str(s.models_dir))
        dim = int(model.output_shape[-1])
        if dim != s.embedding_dim:
            raise EmbeddingError(
                f"recognition model output dim {dim} != configured embedding_dim {s.embedding_dim}"
            )
        return model

    def _validate(self, crop: np.ndarray) -> None:
        n = self.settings.image_size
        if not isinstance(crop, np.ndarray) or crop.shape != (n, n, 3):
            got = getattr(crop, "shape", type(crop).__name__)
            raise ValueError(
                f"embed expects an aligned ({n}, {n}, 3) BGR crop, got {got}. "
                "Align with detect.align_face first — this does not silently resize."
            )

    def embed(self, crop: np.ndarray) -> np.ndarray:
        """Single aligned crop -> (512,) L2-normalized vector."""
        self._validate(crop)
        feats = self._model().get_feat([crop])  # (1, D)
        return _l2_normalize(feats)[0]

    def embed_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        """List of aligned crops -> (N, 512) L2-normalized matrix, in one model pass."""
        if len(crops) == 0:
            return np.zeros((0, self.settings.embedding_dim), dtype=np.float32)
        for c in crops:
            self._validate(c)
        feats = self._model().get_feat(list(crops))  # (N, D)
        return _l2_normalize(feats)

    def version(self) -> str:
        """Versioned embedding identity for gallery stamping. Pulled from config."""
        return f"{self.settings.model_pack}/{self.settings.recognition_model}"


@lru_cache(maxsize=1)
def _default_embedder() -> Embedder:
    return Embedder()


def embed(crop: np.ndarray) -> np.ndarray:
    return _default_embedder().embed(crop)


def embed_batch(crops: list[np.ndarray]) -> np.ndarray:
    return _default_embedder().embed_batch(crops)


def embedding_version() -> str:
    return _default_embedder().version()
