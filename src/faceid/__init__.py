"""faceid — consent-gated, closed-gallery face identification pipeline."""

import os as _os
from pathlib import Path as _Path

# Keep the InsightFace model pack inside the project's gitignored data/models/ (contained,
# removable with the repo) rather than ~/.insightface. Must be set before insightface imports.
_os.environ.setdefault(
    "INSIGHTFACE_HOME", str(_Path(__file__).resolve().parents[2] / "data" / "models")
)

__version__ = "0.1.0"
