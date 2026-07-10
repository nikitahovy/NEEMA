"""Supabase/Postgres connection helper (psycopg 3)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import psycopg

from faceid.config import get_settings


class MissingDBConfig(RuntimeError):
    """SUPABASE_DB_URL is not set."""


def get_db_url() -> str:
    url = get_settings().supabase_db_url
    if not url:
        raise MissingDBConfig(
            "SUPABASE_DB_URL is not set. Copy .env.example to .env and add your "
            "Supabase connection string."
        )
    return url


@contextlib.contextmanager
def connect() -> Iterator[psycopg.Connection]:
    """Yield a live connection to Supabase Postgres."""
    conn = psycopg.connect(get_db_url())
    try:
        yield conn
    finally:
        conn.close()
