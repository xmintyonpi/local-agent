"""SQLite connection + idempotent schema init for Milestone 1."""
from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path

SCHEMA_VERSION = 1

# Applied on every open, in this order.
PRAGMAS = (
    "PRAGMA journal_mode = WAL;",
    "PRAGMA foreign_keys = ON;",
    "PRAGMA busy_timeout = 5000;",
    "PRAGMA synchronous = NORMAL;",
    "PRAGMA temp_store = MEMORY;",
    "PRAGMA cache_size = -8000;",
    "PRAGMA wal_autocheckpoint = 1000;",
)


class SchemaVersionError(RuntimeError):
    pass


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the single-file DB and apply the Milestone 1 pragmas."""
    conn = sqlite3.connect(str(path), isolation_level=None, timeout=5.0)
    conn.row_factory = sqlite3.Row
    for pragma in PRAGMAS:
        conn.execute(pragma)
    # Defensive: make sure FK enforcement is really on for this connection.
    if conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        conn.close()
        raise RuntimeError("SQLite foreign_keys could not be enabled")
    return conn


def schema_sql() -> str:
    return resources.files(__package__).joinpath("schema.sql").read_text(encoding="utf-8")


def get_user_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def _ensure_additions(conn: sqlite3.Connection) -> None:
    """Idempotent additive upgrade for DBs created by the earlier v1 schema (user_version stays 1).

    Adds the aliases table, the coverage/requested_count/span_count ledger columns, the covering
    idx_edges_dst and the commits/touched/covers tables if missing.
    Never drops or rewrites existing rows (missing/aliases/ledger survive).
    """
    conn.execute("CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY, target TEXT NOT NULL)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_aliases_target ON aliases(target)")
    cols = _columns(conn, "query_ledger")
    adds = {
        "coverage": "ALTER TABLE query_ledger ADD COLUMN coverage REAL CHECK (coverage IS NULL OR (coverage >= 0 AND coverage <= 1))",
        "requested_count": "ALTER TABLE query_ledger ADD COLUMN requested_count INTEGER NOT NULL DEFAULT 0 CHECK (requested_count >= 0)",
        "span_count": "ALTER TABLE query_ledger ADD COLUMN span_count INTEGER NOT NULL DEFAULT 0 CHECK (span_count >= 0)",
    }
    for col, sql in adds.items():
        if cols and col not in cols:
            conn.execute(sql)
    _ensure_impact_additions(conn)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _ensure_impact_additions(conn: sqlite3.Connection) -> None:
    """Additive upgrade: covering idx_edges_dst(dst, kind, src) + commits/touched/covers tables.

    An older idx_edges_dst that only covers (dst) is dropped and recreated on (dst, kind, src) so
    EXPLAIN QUERY PLAN reports USING COVERING INDEX idx_edges_dst for reverse 'calls' walks.
    """
    if _table_exists(conn, "edges"):
        cols = [r[2] for r in conn.execute("PRAGMA index_info(idx_edges_dst)")]
        if cols and cols != ["dst", "kind", "src"]:
            conn.execute("DROP INDEX idx_edges_dst")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst, kind, src)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS commits (sha TEXT PRIMARY KEY, ts INTEGER NOT NULL, msg TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS touched ("
        " sha TEXT NOT NULL REFERENCES commits(sha) ON DELETE CASCADE,"
        " file TEXT NOT NULL,"
        " added INTEGER NOT NULL DEFAULT 0,"
        " removed INTEGER NOT NULL DEFAULT 0,"
        " PRIMARY KEY (sha, file))"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_touched_file ON touched(file)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS covers (test_file TEXT NOT NULL, file TEXT NOT NULL,"
        " PRIMARY KEY (test_file, file))"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_covers_file ON covers(file)")


def init_db(conn: sqlite3.Connection) -> int:
    """Create the schema if the DB is empty; no-op if already at SCHEMA_VERSION. Returns version."""
    version = get_user_version(conn)
    if version == SCHEMA_VERSION:
        _ensure_additions(conn)
        return version
    if version > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"database user_version={version} is newer than supported {SCHEMA_VERSION}"
        )
    if version == 0:
        # executescript issues its own COMMIT first; the DDL itself is idempotent (IF NOT EXISTS).
        conn.executescript("BEGIN;\n" + schema_sql() + f"\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;")
        return get_user_version(conn)
    raise SchemaVersionError(f"no migration path from user_version={version}")


def open_db(path: str | Path) -> sqlite3.Connection:
    conn = connect(path)
    init_db(conn)
    return conn


def fts_integrity_ok(conn: sqlite3.Connection) -> bool:
    """Internal FTS5 integrity check (rank 0: does not compare against external content,
    which intentionally excludes superseded chunks)."""
    try:
        conn.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('integrity-check', 0)")
        return True
    except sqlite3.DatabaseError:
        return False
