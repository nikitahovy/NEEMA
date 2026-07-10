"""Apply migrations to Supabase. Idempotent — safe to re-run.

Usage:
    uv run python scripts/db_init.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from faceid.db import connect  # noqa: E402

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "migrations"
EXPECTED_TABLES = {"consent", "identities", "embeddings", "audit"}


def apply_migrations() -> None:
    sql_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not sql_files:
        raise SystemExit(f"No migrations found in {MIGRATIONS_DIR}")

    with connect() as conn:
        with conn.cursor() as cur:
            for f in sql_files:
                print(f"applying {f.name} ...")
                cur.execute(f.read_text())
            conn.commit()

            # Verify.
            cur.execute("select extname from pg_extension where extname = 'vector';")
            has_vector = cur.fetchone() is not None
            cur.execute(
                "select table_name from information_schema.tables "
                "where table_schema = 'public';"
            )
            tables = {r[0] for r in cur.fetchall()}

    print(f"\npgvector extension: {'OK' if has_vector else 'MISSING'}")
    missing = EXPECTED_TABLES - tables
    present = sorted(EXPECTED_TABLES & tables)
    print(f"tables present: {present}")
    if missing or not has_vector:
        raise SystemExit(f"Schema incomplete. missing tables={sorted(missing)}")
    print("\nSchema OK.")


if __name__ == "__main__":
    apply_migrations()
