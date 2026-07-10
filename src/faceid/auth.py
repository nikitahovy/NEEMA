"""Authentication — real credentials, not trust-the-header.

API keys are issued per operator and stored **hashed** (SHA-256) at rest; the raw key is shown
once at issuance and never persisted or logged. `Authenticator.verify()` maps a raw key to a
`Principal` (id, role, active); missing/invalid/deactivated -> None. Credentials live in the same
two-backend store abstraction as the gallery (InMemory + Postgres), so auth enforces identically
across deployments.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from faceid.config import Settings, get_settings

KEY_PREFIX = "fkey_"


@dataclass
class Principal:
    principal_id: int
    role: str
    active: bool
    label: str | None = None


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


# --------------------------------------------------------------------------- credential stores
@runtime_checkable
class CredentialStore(Protocol):
    def add(self, key_hash: str, role: str, label: str | None) -> int: ...
    def get_by_hash(self, key_hash: str) -> Principal | None: ...
    def set_active(self, principal_id: int, active: bool) -> None: ...
    def list_principals(self) -> list[Principal]: ...
    def count_by_role(self, role: str) -> int: ...


class InMemoryCredentialStore:
    def __init__(self):
        self._rows: dict[int, dict] = {}
        self._by_hash: dict[str, int] = {}
        self._next_id = 1

    def add(self, key_hash, role, label) -> int:
        pid = self._next_id
        self._next_id += 1
        self._rows[pid] = {"role": role, "label": label, "key_hash": key_hash, "active": True}
        self._by_hash[key_hash] = pid
        return pid

    def get_by_hash(self, key_hash) -> Principal | None:
        pid = self._by_hash.get(key_hash)
        if pid is None:
            return None
        r = self._rows[pid]
        return Principal(pid, r["role"], r["active"], r["label"])

    def set_active(self, principal_id, active) -> None:
        if principal_id in self._rows:
            self._rows[principal_id]["active"] = active

    def list_principals(self) -> list[Principal]:
        return [Principal(pid, r["role"], r["active"], r["label"]) for pid, r in self._rows.items()]

    def count_by_role(self, role) -> int:
        return sum(1 for r in self._rows.values() if r["role"] == role and r["active"])


class PostgresCredentialStore:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def add(self, key_hash, role, label) -> int:
        from faceid.db import connect
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "insert into principals (key_hash, role, label, active) values (%s,%s,%s,true) "
                "returning id", (key_hash, role, label),
            )
            pid = int(cur.fetchone()[0])
            conn.commit()
        return pid

    def get_by_hash(self, key_hash) -> Principal | None:
        from faceid.db import connect
        with connect() as conn, conn.cursor() as cur:
            cur.execute("select id, role, active, label from principals where key_hash = %s",
                        (key_hash,))
            row = cur.fetchone()
        return Principal(int(row[0]), row[1], bool(row[2]), row[3]) if row else None

    def set_active(self, principal_id, active) -> None:
        from faceid.db import connect
        with connect() as conn, conn.cursor() as cur:
            cur.execute("update principals set active = %s where id = %s", (active, principal_id))
            conn.commit()

    def list_principals(self) -> list[Principal]:
        from faceid.db import connect
        with connect() as conn, conn.cursor() as cur:
            cur.execute("select id, role, active, label from principals order by id")
            return [Principal(int(r[0]), r[1], bool(r[2]), r[3]) for r in cur.fetchall()]

    def count_by_role(self, role) -> int:
        from faceid.db import connect
        with connect() as conn, conn.cursor() as cur:
            cur.execute("select count(*) from principals where role = %s and active", (role,))
            return int(cur.fetchone()[0])


def get_credential_store(settings: Settings | None = None) -> CredentialStore:
    settings = settings or get_settings()
    backend = settings.store_backend.lower()
    if backend == "memory":
        return InMemoryCredentialStore()
    if backend == "postgres":
        return PostgresCredentialStore(settings)
    raise ValueError(f"unknown store backend {backend!r}; expected 'postgres' or 'memory'")


# --------------------------------------------------------------------------- authenticator
class Authenticator:
    VALID_ROLES = ("admin", "operator", "viewer")

    def __init__(self, cred_store: CredentialStore | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = cred_store or get_credential_store(self.settings)

    def verify(self, raw_key: str | None) -> Principal | None:
        """Raw key -> Principal, or None if missing/invalid/deactivated."""
        if not raw_key:
            return None
        principal = self.store.get_by_hash(hash_key(raw_key))
        if principal is None or not principal.active:
            return None
        return principal

    def issue(self, role: str, label: str | None = None) -> tuple[Principal, str]:
        if role not in self.VALID_ROLES:
            raise ValueError(f"unknown role {role!r}; expected one of {self.VALID_ROLES}")
        raw = generate_key()
        pid = self.store.add(hash_key(raw), role, label)
        return Principal(pid, role, True, label), raw

    def revoke(self, principal_id: int) -> None:
        self.store.set_active(principal_id, False)

    def bootstrap_admin(self, label: str = "bootstrap-admin") -> str | None:
        """Create the first admin credential and return its raw key ONCE. Refuse if one exists."""
        if self.store.count_by_role("admin") > 0:
            return None
        _, raw = self.issue("admin", label)
        return raw
