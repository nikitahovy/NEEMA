"""Live Phase 8 parity check against Supabase: hashed credentials, verify, revoke, roles.

    uv run python scripts/phase8_live_check.py

Issues admin/operator/viewer credentials in Postgres, proves keys are stored HASHED (raw absent),
verifies auth + role policy, revokes and confirms rejection, then cleans up the test rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from faceid.auth import Authenticator, PostgresCredentialStore, hash_key  # noqa: E402
from faceid.authz import Action, can  # noqa: E402
from faceid.db import connect  # noqa: E402

LABEL = "p8-live-check"


def _cleanup():
    with connect() as c, c.cursor() as cur:
        cur.execute("delete from principals where label = %s", (LABEL,))
        c.commit()


def main() -> int:
    _cleanup()
    authn = Authenticator(PostgresCredentialStore())

    p_admin, raw_admin = authn.issue("admin", LABEL)
    p_op, raw_op = authn.issue("operator", LABEL)
    p_view, raw_view = authn.issue("viewer", LABEL)
    print(f"issued admin={p_admin.principal_id} operator={p_op.principal_id} viewer={p_view.principal_id}")

    # stored HASHED, raw absent
    with connect() as c, c.cursor() as cur:
        cur.execute("select key_hash from principals where id = %s", (p_op.principal_id,))
        stored_hash = cur.fetchone()[0]
    hashed_ok = stored_hash == hash_key(raw_op) and raw_op not in stored_hash
    print(f"hashed at rest: {hashed_ok}")

    # verify + role policy
    v_admin = authn.verify(raw_admin)
    v_op = authn.verify(raw_op)
    v_view = authn.verify(raw_view)
    verify_ok = (v_admin.role == "admin" and v_op.role == "operator" and v_view.role == "viewer"
                 and authn.verify("fkey_bogus") is None and authn.verify(None) is None)
    print(f"verify ok: {verify_ok}")

    policy_ok = (can(v_admin, Action.MANAGE_CREDENTIALS)
                 and not can(v_op, Action.MANAGE_CREDENTIALS)
                 and can(v_op, Action.ENROLL)
                 and not can(v_view, Action.ENROLL)
                 and can(v_view, Action.MATCH))
    print(f"role policy ok: {policy_ok}")

    # revoke -> rejected
    authn.revoke(p_op.principal_id)
    revoke_ok = authn.verify(raw_op) is None
    print(f"revoke rejects: {revoke_ok}")

    _cleanup()
    remaining = len(PostgresCredentialStore().list_principals())
    ok = hashed_ok and verify_ok and policy_ok and revoke_ok
    print(f"cleaned up (principals with our label removed). total principals now: {remaining}")
    print("\nPARITY OK" if ok else "\nPARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
