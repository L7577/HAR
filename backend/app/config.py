"""Application configuration via environment variables."""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Celery
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")

# Upload
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/tmp/har-uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Database — PostgreSQL when DATABASE_URL is set, SQLite otherwise
DATABASE_URL = os.getenv("DATABASE_URL", "")
DATABASE_PATH = os.getenv("DATABASE_PATH", str(BASE_DIR / "har.db"))


class _PGWrapper:
    """Thin wrapper giving psycopg2 connection a sqlite3-style interface."""
    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql, params=None):
        cur = self._conn.cursor()
        cur.execute(sql.replace("?", "%s"), params or ())
        return cur

    def commit(self):
        self._conn.commit()

    def close(self):
        self._conn.close()


@contextmanager
def get_db():
    """Get a database connection. PostgreSQL if DATABASE_URL set, else SQLite.

    Always use ? placeholders in SQL — they are auto-converted to %s for PostgreSQL.
    """
    if DATABASE_URL:
        import psycopg2
        raw = psycopg2.connect(DATABASE_URL)
        conn = _PGWrapper(raw)
    else:
        import sqlite3
        conn = sqlite3.connect(DATABASE_PATH)
    try:
        yield conn
    finally:
        conn.close()


# CORS
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
