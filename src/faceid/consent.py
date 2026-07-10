"""Consent records and validation. Enrollment is refused unless a valid consent record is present.

This is the enforcement point for the pipeline's core guardrail: no consent, no enrollment. The
check lives here (not in any storage backend) so no store or flag can bypass it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


class ConsentError(RuntimeError):
    """Raised when a consent record is missing, incomplete, or expired."""


@dataclass
class Consent:
    subject_ref: str
    purpose: str
    granted_at: datetime
    expires_at: datetime | None = None
    source: str | None = None

    def is_expired(self, now: datetime) -> bool:
        return self.expires_at is not None and now >= self.expires_at


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def validate_consent(consent: Consent | None, now: datetime | None = None) -> Consent:
    """Return the consent if valid; otherwise raise ConsentError. `now` defaults to UTC now."""
    now = now or _utcnow()
    if consent is None:
        raise ConsentError("enrollment refused: no consent record provided")
    if not isinstance(consent, Consent):
        raise ConsentError(f"enrollment refused: consent must be a Consent, got {type(consent)!r}")
    if not consent.subject_ref or not consent.subject_ref.strip():
        raise ConsentError("enrollment refused: consent.subject_ref is required")
    if not consent.purpose or not consent.purpose.strip():
        raise ConsentError("enrollment refused: consent.purpose is required")
    if consent.granted_at is None:
        raise ConsentError("enrollment refused: consent.granted_at is required")
    if consent.is_expired(now):
        raise ConsentError(
            f"enrollment refused: consent expired at {consent.expires_at} (now {now})"
        )
    return consent
