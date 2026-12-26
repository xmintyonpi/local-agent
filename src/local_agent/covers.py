"""Advisory test -> file coverage map built from transitive 'imports' edges.

`covers(test_file, file)` says "test_file reaches file through up to `hops` import edges". It is a hint
for ranking (test_weight), never a proof that the test exercises the file.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

DEFAULT_HOPS = 3
_TEST_SUFFIXES = (".py",)


def _norm(p: str) -> str:
    p = p.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def active_files(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT path FROM sources WHERE superseded_by IS NULL")}


def is_test_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    if not name.endswith(_TEST_SUFFIXES):
        return False
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in "/" + path or path.startswith("tests/")


def collect_test_files(conn: sqlite3.Connection, root: str | Path, timeout: float = 120.0) -> tuple[list[str], str]:
    """Test files from `pytest --collect-only -q` in root, restricted to ACTIVE sources.

    Falls back to scanning active sources named test_*.py / *_test.py (or under tests/) when pytest is
    unavailable, fails, or collects nothing that maps to an indexed file. Returns (files, method).
    """
    root = Path(root)
    active = active_files(conn)
    found: list[str] = []
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
            cwd=str(root), capture_output=True, text=True, timeout=timeout,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        for line in proc.stdout.splitlines():
            if "::" not in line:
                continue
            tf = _norm(line.split("::", 1)[0])
            if tf in active and tf not in found:
                found.append(tf)
    except (OSError, subprocess.SubprocessError):
        found = []
    if found:
        return sorted(found), "pytest"
    return sorted(p for p in active if is_test_file(p)), "scan"


_IMPORTS_SQL = (
    "SELECT DISTINCT dst_s.file FROM edges e"
    " JOIN symbols src_s ON src_s.id = e.src"
    " JOIN symbols dst_s ON dst_s.id = e.dst"
    " JOIN sources s_src ON s_src.id = src_s.source_id"
    " JOIN sources s_dst ON s_dst.id = dst_s.source_id"
    " WHERE src_s.file IN ({fq}) AND e.kind = 'imports'"
    " AND s_src.superseded_by IS NULL AND s_dst.superseded_by IS NULL"
)


def imported_closure(conn: sqlite3.Connection, start: str, hops: int = DEFAULT_HOPS) -> set[str]:
    """Files reachable from `start` via up to `hops` 'imports' edges (start itself excluded)."""
    frontier, seen = [start], {start}
    for _ in range(int(hops)):
        if not frontier:
            break
        fq = ",".join("?" * len(frontier))
        nxt = [r[0] for r in conn.execute(_IMPORTS_SQL.format(fq=fq), frontier)]
        frontier = []
        for f in nxt:
            if f not in seen:
                seen.add(f)
                frontier.append(f)
    seen.discard(start)
    return seen


def build_covers(conn: sqlite3.Connection, root: str | Path, hops: int = DEFAULT_HOPS) -> dict:
    """Rebuild the covers table. Returns {test_files, covers_rows, method}."""
    tests, method = collect_test_files(conn, root)
    rows = [(tf, f) for tf in tests for f in sorted(imported_closure(conn, tf, hops))]
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM covers")
        conn.executemany("INSERT OR IGNORE INTO covers(test_file, file) VALUES (?, ?)", rows)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return {"test_files": len(tests), "covers_rows": len(rows), "method": method, "files": tests}


def test_weight_map(conn: sqlite3.Connection, files) -> dict[str, int]:
    """{file: 0 if some test covers it, else 1}. One query for the whole set."""
    files = list(dict.fromkeys(files))
    if not files:
        return {}
    q = ",".join("?" * len(files))
    covered = {r[0] for r in conn.execute(f"SELECT DISTINCT file FROM covers WHERE file IN ({q})", files)}
    return {f: (0 if f in covered else 1) for f in files}
