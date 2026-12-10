"""Postgres connection + schema bootstrap.

Schema is applied from Python (not docker-entrypoint-initdb.d) so the exact same
path runs locally and against the GitHub Actions service container.
"""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from claims_assistant.config import get_settings

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def connect() -> psycopg.Connection:
    conn = psycopg.connect(get_settings().database_url)
    # Extension must exist before register_vector can look up the type OID.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema() -> None:
    with connect() as conn:
        for sql_file in sorted(SQL_DIR.glob("*.sql")):
            conn.execute(sql_file.read_text())


if __name__ == "__main__":
    init_schema()
    print(f"schema applied from {SQL_DIR}")
