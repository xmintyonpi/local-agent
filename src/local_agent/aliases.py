"""Alias suggestions for unresolved identifiers (missing -> aliases), with dry-run / apply / audit."""
from __future__ import annotations

import difflib
import sqlite3

DEFAULT_MIN_COUNT = 2
CUTOFF = 0.78
REVIEW_N = 2  # dry-run shows the top 2 candidates


def normalize_name(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "")


def active_symbol_names(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT sym.name FROM symbols sym JOIN sources s ON s.id = sym.source_id"
        " WHERE s.superseded_by IS NULL AND sym.kind != 'module' ORDER BY sym.name"
    )]


def suggest(conn: sqlite3.Connection, min_count: int = DEFAULT_MIN_COUNT) -> list[dict]:
    """For each missing ident with count >= min_count, the top 2 close symbol names (review only)."""
    names = active_symbol_names(conn)
    norm_to_names: dict[str, list[str]] = {}
    for n in names:
        norm_to_names.setdefault(normalize_name(n), []).append(n)
    keys = list(norm_to_names)
    out = []
    for row in conn.execute(
        "SELECT ident, count FROM missing WHERE count >= ? ORDER BY count DESC, ident", (min_count,)
    ).fetchall():
        ident = row["ident"]
        matches = difflib.get_close_matches(normalize_name(ident), keys, n=REVIEW_N, cutoff=CUTOFF)
        cands = []
        for m in matches:
            for real in norm_to_names[m]:
                if real not in cands:
                    cands.append(real)
        cands = cands[:REVIEW_N]
        existing = conn.execute("SELECT target FROM aliases WHERE alias = ?", (ident,)).fetchone()
        out.append({
            "ident": ident, "count": row["count"], "candidates": cands,
            "existing_alias": existing[0] if existing else None,
        })
    return out


def apply(conn: sqlite3.Connection, min_count: int = DEFAULT_MIN_COUNT) -> list[dict]:
    """Insert ONLY the top-1 candidate per ident (never the 2nd), skipping ident == target.

    Existing aliases are left untouched (INSERT OR IGNORE), so a later run cannot overwrite them.
    """
    applied = []
    conn.execute("BEGIN IMMEDIATE")
    try:
        for s in suggest(conn, min_count):
            if not s["candidates"]:
                continue
            target = s["candidates"][0]
            if s["ident"] == target:
                continue
            cur = conn.execute(
                "INSERT OR IGNORE INTO aliases(alias, target) VALUES (?, ?)", (s["ident"], target)
            )
            if cur.rowcount == 1:
                applied.append({"alias": s["ident"], "target": target})
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return applied


def audit(conn: sqlite3.Connection) -> list[dict]:
    """Aliases whose target no longer names any ACTIVE symbol."""
    return [dict(r) for r in conn.execute(
        "SELECT a.alias, a.target FROM aliases a WHERE NOT EXISTS ("
        "  SELECT 1 FROM symbols sym JOIN sources s ON s.id = sym.source_id"
        "  WHERE s.superseded_by IS NULL AND sym.kind != 'module' AND sym.name = a.target)"
        " ORDER BY a.alias"
    )]


def list_aliases(conn: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT alias, target FROM aliases ORDER BY alias")]


def prune_aliases(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """Delete aliases whose target is not the name of any ACTIVE symbol; return the pruned (alias, target) rows.

    Run only against a fully built index: against a half-built index it would delete valid aliases.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        stale = [(r[0], r[1]) for r in conn.execute(
            "SELECT a.alias, a.target FROM aliases a WHERE NOT EXISTS ("
            "  SELECT 1 FROM symbols sym JOIN sources s ON s.id = sym.source_id"
            "  WHERE s.superseded_by IS NULL AND sym.name = a.target)"
            " ORDER BY a.alias"
        )]
        conn.executemany("DELETE FROM aliases WHERE alias = ?", [(a,) for a, _ in stale])
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return stale
