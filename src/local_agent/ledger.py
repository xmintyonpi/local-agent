"""Transactional query ledger (Milestone 1)."""
from __future__ import annotations

import sqlite3

JUDGMENTS = ("good", "wrong", "escalate")


class LedgerError(ValueError):
    pass


def record_query(
    conn: sqlite3.Connection,
    *,
    query: str,
    rung: int,
    latency_ms: int,
    citations: list | None = None,
    citation_count: int | None = None,
    model_version: str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    top_score: float | None = None,
    abstained: bool = False,
    abstention_reason: str | None = None,
    escalated_from_id: int | None = None,
    coverage: float | None = None,
    requested_count: int = 0,
    span_count: int | None = None,
) -> int:
    """Insert query_ledger + all ledger_citations atomically.

    citations: iterable of (chunk_id, rank, score), (chunk_id, rank) or chunk_id.
    Asserts citation_count == len(citations) (SQLite cannot CHECK cross-table counts).
    """
    citations = list(citations or [])
    norm = []
    for i, c in enumerate(citations):
        if isinstance(c, int):
            norm.append((c, i + 1, None))
        else:
            c = tuple(c)
            rank = c[1] if len(c) > 1 and c[1] is not None else i + 1
            score = c[2] if len(c) > 2 else None
            norm.append((c[0], rank, score))
    count = len(norm)
    if citation_count is not None and citation_count != count:
        raise LedgerError(f"citation_count {citation_count} != len(citations) {count}")
    if len({c[0] for c in norm}) != count:
        raise LedgerError("duplicate chunk_id in citations")
    if conn.in_transaction:
        raise LedgerError("record_query must start its own transaction")
    conn.execute("BEGIN IMMEDIATE")
    try:
        cur = conn.execute(
            "INSERT INTO query_ledger(query, rung, model_version, prompt_tokens, completion_tokens, latency_ms,"
            " top_score, citation_count, abstained, abstention_reason, escalated_from_id,"
            " coverage, requested_count, span_count)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (query, rung, model_version, prompt_tokens, completion_tokens, latency_ms, top_score, count,
             1 if abstained else 0, abstention_reason, escalated_from_id,
             coverage, requested_count, count if span_count is None else span_count),
        )
        ledger_id = int(cur.lastrowid)
        for chunk_id, rank, score in norm:
            conn.execute(
                "INSERT INTO ledger_citations(ledger_id, chunk_id, rank, score) VALUES (?, ?, ?, ?)",
                (ledger_id, chunk_id, rank, score),
            )
        actual = conn.execute("SELECT COUNT(*) FROM ledger_citations WHERE ledger_id = ?", (ledger_id,)).fetchone()[0]
        stored = conn.execute("SELECT citation_count FROM query_ledger WHERE id = ?", (ledger_id,)).fetchone()[0]
        if actual != stored:
            raise LedgerError(f"citation_count {stored} != stored citations {actual}")
        conn.execute("COMMIT")
        return ledger_id
    except Exception:
        conn.execute("ROLLBACK")
        raise


def record_judgment(conn: sqlite3.Connection, ledger_id: int, judgment: str) -> None:
    if judgment not in JUDGMENTS:
        raise LedgerError(f"judgment must be one of {JUDGMENTS}")
    cur = conn.execute("UPDATE query_ledger SET user_judgment = ? WHERE id = ?", (judgment, ledger_id))
    if cur.rowcount != 1:
        raise LedgerError(f"no ledger row with id {ledger_id}")


def list_ledger(conn: sqlite3.Connection, limit: int = 50) -> list[dict]:
    rows = conn.execute("SELECT * FROM query_ledger ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["citations"] = [
            dict(c) for c in conn.execute(
                "SELECT lc.chunk_id, lc.rank, lc.score, s.path, c.start_line, c.end_line,"
                " s.superseded_by IS NOT NULL AS superseded"
                " FROM ledger_citations lc JOIN chunks c ON c.id = lc.chunk_id JOIN sources s ON s.id = c.source_id"
                " WHERE lc.ledger_id = ? ORDER BY lc.rank", (r["id"],))
        ]
        out.append(d)
    return out
