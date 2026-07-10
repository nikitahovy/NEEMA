"""Structural hash-only logging.

Raw biometrics must never reach a log line. `RawDataRedactionFilter` scrubs any log record whose
message or args carry a numpy array, bytes, or memoryview — replacing them with a `[REDACTED:...]`
marker before formatting. Attach it to loggers AND handlers (defense in depth) so an accidental
`logger.info("emb=%s", embedding)` cannot leak the vector or image bytes. Hashes (plain strings)
pass through untouched.
"""

from __future__ import annotations

import logging
import re

import numpy as np

_REDACT = "[REDACTED:%s]"
# Raw API keys look like "fkey_<token>" (see faceid.auth.KEY_PREFIX) — never let one reach a log.
_KEY_RE = re.compile(r"fkey_[A-Za-z0-9_\-]+")


def _scrub(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _REDACT % "bytes"
    if isinstance(value, np.ndarray):
        return _REDACT % "ndarray"
    if isinstance(value, str) and _KEY_RE.search(value):
        return _KEY_RE.sub(_REDACT % "api_key", value)
    return value


class RawDataRedactionFilter(logging.Filter):
    """Drop raw image/embedding data from log records; keep everything else."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _scrub(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(_scrub(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: _scrub(v) for k, v in record.args.items()}
        return True  # never suppress; only redact


def get_logger(name: str = "faceid") -> logging.Logger:
    """Return a logger guaranteed to carry the redaction filter."""
    logger = logging.getLogger(name)
    if not any(isinstance(f, RawDataRedactionFilter) for f in logger.filters):
        logger.addFilter(RawDataRedactionFilter())
    return logger
