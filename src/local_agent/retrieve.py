"""Retrieval, deterministic coverage gate, and closed-set citation verification (Milestone 1).

Zero embeddings: code queries are answered from the symbol/edge graph (exact lookup + 2-hop walk),
prose queries from FTS5. Every piece of evidence resolves to a chunks.id with file:line provenance.
"""
from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import ledger

DEFAULT_LIMIT = 20
MAX_HOPS = 2
DEFAULT_ABSTAIN_BELOW = 0.60
DEFAULT_ESCALATE_BELOW = 0.85
MAX_IDENTIFIERS = 12
DEFAULT_PER_NAME = 3


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        v = float(raw)
    except ValueError:
        return default
    return v if 0.0 <= v <= 1.0 else default


def get_thresholds(abstain_below: float | None = None, escalate_below: float | None = None) -> tuple[float, float]:
    """Explicit arg > env ABSTAIN_BELOW / ESCALATE_BELOW > defaults (0.60 / 0.85)."""
    a = abstain_below if abstain_below is not None else _env_float("ABSTAIN_BELOW", DEFAULT_ABSTAIN_BELOW)
    e = escalate_below if escalate_below is not None else _env_float("ESCALATE_BELOW", DEFAULT_ESCALATE_BELOW)
    return a, e


# Backwards-compatible names (defaults; the gate reads env at call time).
COVERAGE_ABSTAIN_BELOW = DEFAULT_ABSTAIN_BELOW
COVERAGE_LOCAL_AT = DEFAULT_ESCALATE_BELOW
DEFAULT_MIN_FTS_SCORE = 0.0  # FTS score = -bm25 (higher is better)

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where", "why", "how", "what",
    "which", "who", "whom", "whose", "is", "are", "was", "were", "be", "been", "being", "am", "do",
    "does", "did", "doing", "have", "has", "had", "having", "can", "could", "should", "would", "will",
    "shall", "may", "might", "must", "of", "to", "in", "on", "at", "by", "for", "with", "about",
    "from", "into", "onto", "over", "under", "between", "through", "as", "it", "its", "this", "that",
    "these", "those", "there", "here", "i", "you", "we", "they", "he", "she", "me", "my", "our",
    "your", "their", "them", "us", "not", "no", "yes", "so", "than", "too", "very", "just", "also",
    "please", "explain", "show", "tell", "describe", "give", "find", "get", "use", "used", "using",
    "work", "works", "mean", "means", "make", "need", "want", "know", "called", "call", "calls",
    "function", "functions", "method", "methods", "class", "classes", "code", "file", "files",
    "defined", "definition", "implement", "implemented", "implementation", "any", "all",
    "some", "each", "more", "most", "other", "such", "only", "same", "like", "up", "out", "off",
}

_BACKTICK = re.compile(r"\x60([^\x60\n]+)\x60")
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*(?:(?:\.|/)[A-Za-z0-9_\-]+)*\.[A-Za-z0-9]+|[A-Za-z_][A-Za-z0-9_\-]*[A-Za-z0-9_]|--[A-Za-z][A-Za-z0-9\-]*")
_FILE_EXT = re.compile(r"\.(py|pyi|js|mjs|cjs|jsx|ts|tsx|lisp|lsp|cl|scm|ss|el|c|h|md|txt|rst|sql|json|toml)$", re.I)


def _is_code_like(tok: str) -> bool:
    if tok.startswith("--"):
        return True
    if "_" in tok or "-" in tok or "." in tok or "/" in tok:
        return True
    if re.search(r"[a-z][A-Z]", tok) or re.search(r"[A-Z][a-z]+[A-Z]", tok):
        return True
    if len(tok) >= 2 and tok.isupper():
        return True
    return False


def extract_identifiers(query: str, conn: sqlite3.Connection | None = None) -> list[str]:
    """Candidate code identifiers from a query, in order, de-duplicated.

    Code-like tokens (snake_case, kebab-case / Lisp symbols, camelCase, dotted names, file refs,
    --flags, backticked text) always count. Plain words count only if they name an active symbol.
    """
    found: list[str] = []

    def push(tok: str):
        tok = tok.strip().strip(",;:!?()[]{}'\"").rstrip(".")
        if tok and tok not in found:
            found.append(tok)

    masked = query
    for m in _BACKTICK.finditer(query):
        inner = m.group(1).strip()
        for part in inner.split():
            part = part.rstrip("()").lstrip("(")
            if part:
                push(part)
        masked = masked.replace(m.group(0), " ")
    plain: list[str] = []
    for m in _TOKEN.finditer(masked):
        tok = m.group(0)
        if tok.lower() in STOPWORDS and not _is_code_like(tok):
            continue
        if _is_code_like(tok):
            push(tok)
        elif len(tok) >= 3:
            plain.append(tok)
    if conn is not None and plain:
        for w in plain:
            hit = conn.execute(
                "SELECT 1 FROM symbols sym JOIN sources s ON s.id = sym.source_id"
                " WHERE sym.name = ? AND sym.kind != 'module' AND s.superseded_by IS NULL LIMIT 1",
                (w,),
            ).fetchone()
            if not hit and _has_aliases(conn):
                hit = conn.execute("SELECT 1 FROM aliases WHERE alias = ? LIMIT 1", (w,)).fetchone()
            if hit:
                push(w)
    return found[:MAX_IDENTIFIERS]


def _has_aliases(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='aliases'").fetchone() is not None


def alias_targets(conn: sqlite3.Connection, ident: str) -> list[str]:
    if not _has_aliases(conn):
        return []
    return [r[0] for r in conn.execute("SELECT target FROM aliases WHERE alias = ?", (ident,))]


def prose_terms(query: str) -> list[str]:
    terms: list[str] = []
    for m in re.finditer(r"--[A-Za-z][\w\-]*|[^\s]+", query):
        t = m.group(0).strip("\x60\"'()[]{}.,;:!?")
        if not t or t.lower() in STOPWORDS:
            continue
        if t not in terms:
            terms.append(t)
    return terms


def fts_escape(terms: list[str], op: str = "OR") -> str:
    """Quote each term as an FTS5 string so user text can never be parsed as FTS5 syntax."""
    quoted = ['"' + t.replace('"', '""') + '"' for t in terms if t]
    return (" " + op + " ").join(quoted)


# --------------------------------------------------------------------------- spans

@dataclass
class Span:
    chunk_id: int
    path: str
    start_line: int
    end_line: int
    score: float = 0.0
    via: str = ""
    symbol: str | None = None
    symbol_line: int | None = None
    hops: int = 0
    snippet: str = ""

    def to_dict(self) -> dict:
        d = {
            "chunk_id": self.chunk_id, "path": self.path, "start_line": self.start_line,
            "end_line": self.end_line, "cite": f"{self.path}:{self.start_line}-{self.end_line}",
            "score": round(self.score, 4), "via": self.via,
        }
        if self.symbol:
            d["symbol"] = self.symbol
            d["symbol_line"] = self.symbol_line
            d["hops"] = self.hops
        if self.snippet:
            d["snippet"] = self.snippet
        return d


def chunk_for_line(conn: sqlite3.Connection, source_id: int, line: int) -> sqlite3.Row | None:
    """Smallest chunk of the source containing line (ties -> lowest chunk_index)."""
    return conn.execute(
        "SELECT id, start_line, end_line, text FROM chunks WHERE source_id = ? AND start_line <= ? AND end_line >= ?"
        " ORDER BY (end_line - start_line) ASC, chunk_index ASC LIMIT 1",
        (source_id, line, line),
    ).fetchone()


def _snippet(text: str, n: int = 240) -> str:
    t = text.strip()
    return t if len(t) <= n else t[: n - 1] + "…"


# --------------------------------------------------------------------------- structural lookup

def lookup_symbols(conn: sqlite3.Connection, ident: str) -> list[sqlite3.Row]:
    base = (
        "SELECT sym.id, sym.source_id, sym.name, sym.kind, sym.file, sym.line, sym.end_line, sym.scope_id,"
        " sc.name AS scope_name FROM symbols sym JOIN sources s ON s.id = sym.source_id"
        " LEFT JOIN symbols sc ON sc.id = sym.scope_id WHERE s.superseded_by IS NULL AND "
    )
    if _FILE_EXT.search(ident) or "/" in ident:
        p = ident.replace("\\", "/")
        while p.startswith("./"):
            p = p[2:]
        rows = conn.execute(base + "sym.kind = 'module' AND (sym.file = ? OR sym.file LIKE ?)", (p, "%/" + p)).fetchall()
        if rows:
            return rows
    rows = conn.execute(base + "sym.name = ? AND sym.kind != 'module' ORDER BY sym.file, sym.line", (ident,)).fetchall()
    if rows:
        return rows
    if "." in ident and not ident.startswith("."):
        last = ident.rsplit(".", 1)[1]
        rows = conn.execute(base + "sym.name = ? AND sym.kind != 'module' ORDER BY sym.file, sym.line", (last,)).fetchall()
        if rows:
            return rows
    return conn.execute(
        base + "sym.name = ? COLLATE NOCASE AND sym.kind != 'module' ORDER BY sym.file, sym.line", (ident,)
    ).fetchall()


def graph_walk(conn: sqlite3.Connection, seeds: list[int], hops: int = MAX_HOPS, limit: int = DEFAULT_LIMIT) -> dict[int, int]:
    """BFS over edges in both directions up to hops; returns {symbol_id: hop_distance}."""
    dist = {s: 0 for s in seeds}
    frontier = list(seeds)
    cap = limit + len(seeds)
    for h in range(1, hops + 1):
        nxt: list[int] = []
        for sid in frontier:
            rows = conn.execute(
                "SELECT e.dst AS other FROM edges e JOIN symbols o ON o.id = e.dst"
                " JOIN sources s ON s.id = o.source_id WHERE e.src = ? AND s.superseded_by IS NULL"
                " UNION SELECT e.src AS other FROM edges e JOIN symbols o ON o.id = e.src"
                " JOIN sources s ON s.id = o.source_id WHERE e.dst = ? AND s.superseded_by IS NULL",
                (sid, sid),
            ).fetchall()
            for r in rows:
                o = r["other"]
                if o not in dist:
                    dist[o] = h
                    nxt.append(o)
                    if len(dist) >= cap:
                        return dist
        frontier = nxt
        if not frontier:
            break
    return dist


def query_tokens(query: str, idents: list[str]) -> set[str]:
    """Lower-cased tokens of the query (plus dotted/slashed parts) used to rank seeds by scope."""
    toks: set[str] = set()
    for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_\-]*", query):
        toks.add(m.group(0).lower())
    for ident in idents:
        for part in re.split(r"[./]", ident):
            if part:
                toks.add(part.lower())
        toks.add(ident.lower())
    return toks


def rank_seeds(rows: list[sqlite3.Row], tokens: set[str], per_name: int = DEFAULT_PER_NAME) -> list[sqlite3.Row]:
    """Scope-ranked seed selection: candidates whose enclosing scope name appears in the query tokens
    come first; at most per_name seeds per symbol name. Ranking only -- never filters graph hops."""
    def scope_hit(r) -> bool:
        sn = r["scope_name"] if "scope_name" in r.keys() else None
        return bool(sn) and sn.lower() in tokens

    ordered = sorted(rows, key=lambda r: (0 if scope_hit(r) else 1, r["file"], r["line"]))
    out: list[sqlite3.Row] = []
    per: dict[str, int] = {}
    for r in ordered:
        n = per.get(r["name"], 0)
        if n >= per_name:
            continue
        per[r["name"]] = n + 1
        out.append(r)
    return out


def structural_search(
    conn: sqlite3.Connection,
    idents: list[str],
    limit: int = DEFAULT_LIMIT,
    hops: int = MAX_HOPS,
    *,
    query: str = "",
    per_name: int = DEFAULT_PER_NAME,
):
    resolved: dict[str, list[sqlite3.Row]] = {}
    unresolved: list[str] = []
    via_alias: dict[str, str] = {}
    for ident in idents:
        rows = lookup_symbols(conn, ident)
        if not rows:
            for tgt in alias_targets(conn, ident):
                rows = lookup_symbols(conn, tgt)
                if rows:
                    via_alias[ident] = tgt
                    break
        if rows:
            resolved[ident] = rows  # alias-resolved identifiers count as resolved
        else:
            unresolved.append(ident)
    tokens = query_tokens(query or " ".join(idents), idents + list(via_alias.values()))
    seeds: list[int] = []
    seed_rows: list[sqlite3.Row] = []
    for rows in resolved.values():
        seed_rows.extend(rank_seeds(list(rows), tokens, per_name=per_name))
    # a scope-matching seed should lead the result ordering
    seed_rows.sort(key=lambda r: 0 if (r["scope_name"] and r["scope_name"].lower() in tokens) else 1)
    for r in seed_rows:
        if r["id"] not in seeds:
            seeds.append(r["id"])
    # 2-hop expansion over edges in both directions with NO scope filter (cross-class hops preserved)
    dist = graph_walk(conn, seeds, hops=hops, limit=limit) if seeds else {}
    order = {sid: i for i, sid in enumerate(seeds)}
    spans: list[Span] = []
    seen_chunks: set[int] = set()
    for sid, h in sorted(dist.items(), key=lambda kv: (kv[1], order.get(kv[0], len(order)), kv[0])):
        sym = conn.execute(
            "SELECT sym.*, s.path FROM symbols sym JOIN sources s ON s.id = sym.source_id WHERE sym.id = ?", (sid,)
        ).fetchone()
        ch = chunk_for_line(conn, sym["source_id"], sym["line"])
        if ch is None or ch["id"] in seen_chunks:
            continue
        seen_chunks.add(ch["id"])
        spans.append(Span(
            chunk_id=ch["id"], path=sym["path"], start_line=ch["start_line"], end_line=ch["end_line"],
            score=1.0 / (1 + h), via="symbol" if h == 0 else f"graph_hop_{h}",
            symbol=sym["name"] if sym["kind"] != "module" else sym["file"], symbol_line=sym["line"], hops=h,
            snippet=_snippet(ch["text"]),
        ))
        if len(spans) >= limit:
            break
    structural_search.last_via_alias = via_alias
    return resolved, unresolved, spans


# --------------------------------------------------------------------------- FTS

def fts_search(conn: sqlite3.Connection, query: str, limit: int = 10) -> list[Span]:
    terms = prose_terms(query)
    if not terms:
        return []
    sql = (
        "SELECT c.id AS chunk_id, s.path, c.start_line, c.end_line, c.text, bm25(chunks_fts) AS bm"
        " FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid JOIN sources s ON s.id = c.source_id"
        " WHERE chunks_fts MATCH ? AND s.superseded_by IS NULL ORDER BY bm ASC, c.id ASC LIMIT ?"
    )
    try:
        rows = conn.execute(sql, (fts_escape(terms, "OR"), limit)).fetchall()
    except sqlite3.OperationalError:
        return []
    return [
        Span(chunk_id=r["chunk_id"], path=r["path"], start_line=r["start_line"], end_line=r["end_line"],
             score=-float(r["bm"]), via="fts", snippet=_snippet(r["text"]))
        for r in rows
    ]


# --------------------------------------------------------------------------- missing table

def record_missing(conn: sqlite3.Connection, requested: list[str], resolved) -> list[str]:
    """Log only requested identifiers that are NOT in the true resolved set (alias hits included)."""
    res = set(resolved or [])
    unresolved = [i for i in dict.fromkeys(requested) if i not in res]
    log_missing(conn, unresolved)
    return unresolved


def log_missing(conn: sqlite3.Connection, idents: list[str]) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for ident in idents:
        conn.execute(
            "INSERT INTO missing(ident, count, last_seen) VALUES (?, 1, ?)"
            " ON CONFLICT(ident) DO UPDATE SET count = count + 1, last_seen = excluded.last_seen",
            (ident, now),
        )


# --------------------------------------------------------------------------- gate + answer

@dataclass
class QueryResult:
    query: str
    mode: str
    decision: str
    reason: str | None = None
    coverage: float | None = None
    identifiers: list[str] = field(default_factory=list)
    resolved: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    ledger_id: int | None = None
    latency_ms: int = 0

    @property
    def closed_chunk_ids(self) -> set[int]:
        return {s.chunk_id for s in self.spans}

    def to_dict(self) -> dict:
        return {
            "query": self.query, "mode": self.mode, "decision": self.decision, "reason": self.reason,
            "coverage": None if self.coverage is None else round(self.coverage, 4),
            "identifiers": self.identifiers, "resolved": self.resolved, "unresolved": self.unresolved,
            "spans": [s.to_dict() for s in self.spans], "ledger_id": self.ledger_id, "latency_ms": self.latency_ms,
        }


def coverage_decision(
    coverage: float, abstain_below: float | None = None, escalate_below: float | None = None
) -> tuple[str, str | None]:
    a, e = get_thresholds(abstain_below, escalate_below)
    if coverage < a:
        return "abstain", "low_symbol_coverage"
    if coverage < e:
        return "escalate_remote", None
    return "local_answer", None


def answer_query(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = DEFAULT_LIMIT,
    min_fts_score: float = DEFAULT_MIN_FTS_SCORE,
    record: bool = True,
    abstain_below: float | None = None,
    escalate_below: float | None = None,
) -> QueryResult:
    t0 = time.perf_counter()
    idents = extract_identifiers(query, conn)
    requested_count = len(idents)
    if idents:
        resolved, unresolved, spans = structural_search(conn, idents, limit=limit, query=query)
        coverage = len(resolved) / max(len(idents), 1)
        decision, reason = coverage_decision(coverage, abstain_below, escalate_below)
        if decision != "abstain" and not spans:
            decision, reason = "abstain", "no_resolvable_span"
        record_missing(conn, idents, resolved)  # true resolved set, including alias-resolved hits
        unresolved = [i for i in idents if i not in resolved]
        res = QueryResult(query, "code", decision, reason, coverage, idents, list(resolved), unresolved,
                          [] if decision == "abstain" else spans)
        rung = 3 if decision == "escalate_remote" else 0
    else:
        coverage = None
        hits = fts_search(conn, query, limit=limit)
        if not hits:
            res = QueryResult(query, "prose", "abstain", "no_hits")
        else:
            good = [h for h in hits if h.score >= min_fts_score]
            if not good:
                res = QueryResult(query, "prose", "abstain", "below_score_threshold")
            else:
                res = QueryResult(query, "prose", "local_answer", None, None, [], [], [], good)
        rung = 0
    res.latency_ms = int((time.perf_counter() - t0) * 1000)
    if record:
        cites = [(s.chunk_id, i + 1, s.score) for i, s in enumerate(res.spans)]
        res.ledger_id = ledger.record_query(
            conn, query=query, rung=rung, latency_ms=res.latency_ms,
            top_score=res.spans[0].score if res.spans else None,
            abstained=(res.decision == "abstain"),
            abstention_reason=res.reason if res.decision == "abstain" else None,
            citations=cites,
            coverage=coverage,
            requested_count=requested_count,
            span_count=len(res.spans),
        )
    return res


# --------------------------------------------------------------------------- citation verification

_CITE_RE = re.compile(r"^\s*(?P<path>.+?):(?P<start>\d+)(?:-(?P<end>\d+))?\s*$")


def _chunk_prov(conn, cid):
    return conn.execute(
        "SELECT c.id, c.start_line, c.end_line, s.path FROM chunks c JOIN sources s ON s.id = c.source_id WHERE c.id = ?",
        (cid,),
    ).fetchone()


def verify_citations(conn: sqlite3.Connection, citations: list, closed_spans) -> tuple[bool, list[str]]:
    """Closed-set check: every citation must be inside the retrieved span set AND resolve to a stored chunk.

    Accepts chunk ids (int), 'path:line', 'path:start-end', or dicts with chunk_id / path+line.
    Requires >= 1 valid citation. Returns (ok, errors).
    """
    closed: dict[int, tuple[str, int, int]] = {}
    items = closed_spans if isinstance(closed_spans, (set, frozenset, list, tuple)) else list(closed_spans)
    for s in items:
        if isinstance(s, Span):
            closed[s.chunk_id] = (s.path, s.start_line, s.end_line)
        else:
            r = _chunk_prov(conn, int(s))
            if r:
                closed[int(s)] = (r["path"], r["start_line"], r["end_line"])
    errors: list[str] = []
    if not citations:
        return False, ["no_citations"]
    valid = 0
    for cit in citations:
        chunk_id = None
        path = None
        start = end = None
        if isinstance(cit, bool):
            errors.append(f"unparseable_citation: {cit!r}")
            continue
        if isinstance(cit, int):
            chunk_id = cit
        elif isinstance(cit, dict):
            chunk_id = cit.get("chunk_id")
            path = cit.get("path")
            start = cit.get("line", cit.get("start_line"))
            end = cit.get("end_line", start)
            if chunk_id is None and path is None:
                errors.append(f"unparseable_citation: {cit!r}")
                continue
        elif isinstance(cit, str):
            if cit.strip().isdigit():
                chunk_id = int(cit.strip())
            else:
                m = _CITE_RE.match(cit)
                if not m:
                    errors.append(f"unparseable_citation: {cit!r}")
                    continue
                path = m.group("path").replace("\\", "/")
                start = int(m.group("start"))
                end = int(m.group("end") or start)
        else:
            errors.append(f"unparseable_citation: {cit!r}")
            continue

        if chunk_id is not None:
            row = conn.execute("SELECT id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            if row is None:
                errors.append(f"unknown_chunk_id: {chunk_id}")
                continue
            if chunk_id not in closed:
                errors.append(f"chunk_outside_closed_set: {chunk_id}")
                continue
            if path is not None and path != closed[chunk_id][0]:
                errors.append(f"citation_path_mismatch: {cit!r}")
                continue
            valid += 1
            continue

        if path is None or start is None:
            errors.append(f"unparseable_citation: {cit!r}")
            continue
        end = start if end is None else end
        if end < start:
            errors.append(f"bad_range: {cit!r}")
            continue
        exists = conn.execute(
            "SELECT c.id FROM chunks c JOIN sources s ON s.id = c.source_id"
            " WHERE s.path = ? AND c.start_line <= ? AND c.end_line >= ? LIMIT 1",
            (path, start, end),
        ).fetchone()
        if exists is None:
            errors.append(f"unresolvable_citation: {path}:{start}-{end}")
            continue
        inside = any(p == path and s <= start and end <= e for (p, s, e) in closed.values())
        if not inside:
            errors.append(f"citation_outside_closed_set: {path}:{start}-{end}")
            continue
        valid += 1
    if valid == 0 and not errors:
        errors.append("no_valid_citations")
    return (valid >= 1 and not errors), errors


# --------------------------------------------------------------------------- blast radius (reverse 'calls')

import json
from typing import Iterable, NamedTuple

from .covers import test_weight_map

DEFAULT_RESOLVE_LIMIT = 100
DEFAULT_RING_CAP = 40
DEFAULT_BLAST_CAP = 20
NODE_BUDGET = 400
BLAST_HOPS = 3

_BLAST_CTE = """
WITH RECURSIVE up(id, depth) AS (
  SELECT e.src, 1
  FROM json_each(:seed_ids) j
  CROSS JOIN edges e ON e.dst = j.value AND e.kind = 'calls'
  UNION
  SELECT e.src, up.depth + 1
  FROM up
  CROSS JOIN edges e ON e.dst = up.id AND e.kind = 'calls'
  WHERE up.depth < 3
)"""

_BLAST_ACTIVE = """
FROM up
JOIN symbols s ON s.id = up.id
JOIN sources src_t ON src_t.id = s.source_id
WHERE src_t.superseded_by IS NULL
  AND s.id NOT IN (SELECT value FROM json_each(:seed_ids))
GROUP BY s.id"""

# Plain: nearest callers first, then name.
BLAST_SQL = _BLAST_CTE + """
SELECT s.id, s.name, s.file, s.line, MIN(up.depth) AS depth""" + _BLAST_ACTIVE + """
ORDER BY depth, s.name
LIMIT :limit
"""

# Ringed: at most :ring_cap callers per depth ring, so one hub cannot crowd out the other rings.
BLAST_SQL_RINGED = _BLAST_CTE + """, agg AS (
  SELECT s.id, s.name, s.file, s.line, MIN(up.depth) AS depth""" + _BLAST_ACTIVE + """
), ranked AS (
  SELECT *, row_number() OVER (PARTITION BY depth ORDER BY name) AS rn FROM agg
)
SELECT id, name, file, line, depth FROM ranked
WHERE rn <= :ring_cap
ORDER BY depth, name
LIMIT :limit
"""


def blast_radius(
    conn: sqlite3.Connection,
    seed_ids: Iterable[int],
    limit: int = DEFAULT_RESOLVE_LIMIT,
    ring_cap: int = DEFAULT_RING_CAP,
    ringed: bool = True,
) -> list[sqlite3.Row]:
    """Symbols that (transitively, up to 3 'calls' hops) call any seed: who breaks if a seed changes.

    Seeds themselves are excluded, each caller is reported once at its shortest depth, and symbols of
    superseded sources never appear. One named-parameter dict serves both statements.
    """
    seed_ids = [int(s) for s in (seed_ids or [])]
    if not seed_ids:
        return []
    limit, ring_cap = int(limit), int(ring_cap)
    params = {"seed_ids": json.dumps(seed_ids), "limit": limit, "ring_cap": ring_cap}
    return conn.execute(BLAST_SQL_RINGED if ringed else BLAST_SQL, params).fetchall()


def seed_ids_for_symbol(conn: sqlite3.Connection, name: str) -> list[int]:
    """Active, non-module symbol ids named `name` (alias fallback), for the `blast` CLI."""
    rows = [r for r in lookup_symbols(conn, name) if r["kind"] != "module"]
    if not rows:
        for tgt in alias_targets(conn, name):
            rows = [r for r in lookup_symbols(conn, tgt) if r["kind"] != "module"]
            if rows:
                break
    return [r["id"] for r in rows]


# --------------------------------------------------------------------------- shared-budget expansion

_NODE_COLS = (
    "SELECT DISTINCT s.id, s.name, s.file, s.line, sc.name AS scope_name"
    " FROM edges e JOIN symbols s ON s.id = {col}"
    " JOIN sources src_t ON src_t.id = s.source_id"
    " LEFT JOIN symbols sc ON sc.id = s.scope_id"
    " WHERE e.{other} IN ({fq}) AND e.kind = 'calls' AND src_t.superseded_by IS NULL"
    " ORDER BY s.name, s.file, s.line, s.id"
)


def _seed_nodes(conn: sqlite3.Connection, ids: list[int]) -> list[tuple]:
    if not ids:
        return []
    q = ",".join("?" * len(ids))
    rows = conn.execute(
        "SELECT s.id, s.name, s.file, s.line, sc.name AS scope_name FROM symbols s"
        " JOIN sources src_t ON src_t.id = s.source_id LEFT JOIN symbols sc ON sc.id = s.scope_id"
        f" WHERE s.id IN ({q}) AND src_t.superseded_by IS NULL",
        ids,
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    return [tuple(by_id[i]) for i in ids if i in by_id]


def expand_shared(
    conn: sqlite3.Connection,
    seed_ids: list[int],
    *,
    hops: int = MAX_HOPS,
    ring_cap: int = DEFAULT_RING_CAP,
    blast_cap: int = DEFAULT_BLAST_CAP,
    node_budget: int = NODE_BUDGET,
) -> list[tuple]:
    """Forward ('what this uses') then reverse ('who uses this') 'calls' walks sharing ONE seen set and
    ONE node budget. Rows are 7-tuples (id, name, file, line, scope_name, depth, direction).

    Each ring expands only its own frontier (reset every hop); the per-ring cap and the node budget
    are checked INSIDE the append loop, so a single wide ring can never overshoot node_budget.
    Forward expansion stops at fwd_budget = min(node_budget, max(len(seeds), node_budget - blast_cap)),
    reserving up to blast_cap rows for the reverse ('up') walk.
    """
    ring_cap, blast_cap, node_budget = int(ring_cap), int(blast_cap), int(node_budget)
    hops = int(hops)
    seed_ids = list(dict.fromkeys(int(s) for s in seed_ids))
    seeds = _seed_nodes(conn, seed_ids)[: max(node_budget, 0)]
    rows: list[tuple] = [(*r, 0, "seed") for r in seeds]
    seen: set[int] = {r[0] for r in seeds}
    ids = [r[0] for r in seeds]

    # Reserve blast_cap slots for the reverse walk so a wide forward fan-out can never starve the
    # callers: forward growth stops at fwd_budget, the reverse walk may use the full node_budget.
    fwd_budget = min(node_budget, max(len(rows), node_budget - blast_cap))

    for direction, col, other, cap in (("fwd", "e.dst", "src", ring_cap), ("up", "e.src", "dst", blast_cap)):
        limit_total = fwd_budget if direction == "fwd" else node_budget
        frontier = list(ids)
        for depth in range(1, hops + 1):
            if not frontier or len(rows) >= limit_total:
                break
            fq = ",".join("?" * len(frontier))
            nxt = conn.execute(_NODE_COLS.format(col=col, other=other, fq=fq), frontier).fetchall()
            frontier = []  # each ring expands only its own nodes
            for r in nxt:
                if r[0] in seen:
                    continue
                seen.add(r[0])
                rows.append((r[0], r[1], r[2], r[3], r[4], depth, direction))
                frontier.append(r[0])
                if len(frontier) >= cap or len(rows) >= limit_total:
                    break
    return rows


def _weight_of(weights, file: str) -> int:
    """weights may be a dict ({file: 0/1}, missing -> 1) or a callable (file -> 0/1)."""
    if weights is None:
        return 1
    if callable(weights):
        return int(weights(file))
    return int(weights.get(file, 1))


def sort_nodes(conn: sqlite3.Connection, rows: list[tuple], scope_tokens: set[str] | None = None,
               weights=None) -> list[tuple]:
    """Order by (depth, direction, in_scope, test_weight, name): callers ('up') rank ahead of callees
    ('fwd') at equal depth. `weights` is an optional dict or callable; when None, test_weight_map is
    computed ONCE from the covers table (no N+1)."""
    toks = {t.lower() for t in (scope_tokens or set())}
    if weights is None:
        weights = test_weight_map(conn, {r[2] for r in rows})

    def key(r):
        direction = 0 if r[6] == "up" else 1
        in_scope = 0 if (r[4] and str(r[4]).lower() in toks) else 1
        return (r[5], direction, in_scope, _weight_of(weights, r[2]), r[1], r[2], r[3])

    return sorted(rows, key=key)


# --------------------------------------------------------------------------- Retrieval + pruning

class Retrieval(NamedTuple):
    requested: list
    resolved: list
    protected: set      # span-NAME space (alias-mapped), so alias hits survive pruning
    spans: list
    coverage: float
    nodes: list = []


def span_names(spans) -> set[str]:
    names: set[str] = set()
    for s in spans:
        if isinstance(s, Span):
            if s.symbol:
                names.add(s.symbol)
        elif isinstance(s, dict):
            if s.get("symbol") or s.get("name"):
                names.add(s.get("symbol") or s.get("name"))
        elif isinstance(s, str):
            names.add(s.rsplit(": ", 1)[-1] if ": " in s else s)
    return names


def coverage_of(protected, spans) -> float:
    if not protected:
        return 0.0
    return len(set(protected) & span_names(spans)) / len(protected)


def minimal(protected, spans, floor: float = 0.02, cap: int = 100) -> list:
    """Drop spans that don't move protected-name coverage. `protected` is a set of span NAMES.

    Reverse index iteration against the INITIAL base coverage: popping never shifts indices still to
    be tested, and floor is measured from base once (never compounds across removals).
    """
    cap = int(cap)
    if not protected:
        # nothing to protect: pruning would drop everything on a vacuous 0.0 coverage, so keep as-is
        return list(spans[:cap])
    kept = list(range(min(len(spans), cap)))
    base = coverage_of(protected, [spans[i] for i in kept])
    for i in range(len(kept) - 1, -1, -1):
        trial = [spans[j] for j in kept if j != kept[i]]
        if coverage_of(protected, trial) >= base - floor:
            kept.pop(i)
    return [spans[i] for i in kept]


def _span_for_symbol(conn: sqlite3.Connection, sid: int, depth: int, direction: str, seen_chunks: set[int]):
    sym = conn.execute(
        "SELECT sym.*, s.path FROM symbols sym JOIN sources s ON s.id = sym.source_id WHERE sym.id = ?", (sid,)
    ).fetchone()
    if sym is None:
        return None
    ch = chunk_for_line(conn, sym["source_id"], sym["line"])
    if ch is None or ch["id"] in seen_chunks:
        return None
    seen_chunks.add(ch["id"])
    if depth == 0:
        via = "symbol"
    else:
        via = f"graph_hop_{depth}" if direction == "fwd" else f"blast_hop_{depth}"
    return Span(
        chunk_id=ch["id"], path=sym["path"], start_line=ch["start_line"], end_line=ch["end_line"],
        score=1.0 / (1 + depth), via=via,
        symbol=sym["name"] if sym["kind"] != "module" else sym["file"], symbol_line=sym["line"], hops=depth,
        snippet=_snippet(ch["text"]),
    )


def resolve(
    conn: sqlite3.Connection,
    request: str,
    *,
    hops: int = MAX_HOPS,
    per_name: int = DEFAULT_PER_NAME,
    limit: int = DEFAULT_RESOLVE_LIMIT,
    ring_cap: int = DEFAULT_RING_CAP,
    blast_cap: int = DEFAULT_BLAST_CAP,
    node_budget: int = NODE_BUDGET,
    weights=None,
) -> Retrieval:
    """Eval/impact retrieval: identifier lookup -> shared-budget forward+blast expansion ->
    (depth, direction, in_scope, test_weight, name) sort -> spans (deduped by chunk, capped at limit).
    `weights` is an optional dict or callable giving the test-coverage weight of a file."""
    limit, ring_cap = int(limit), int(ring_cap)
    blast_cap, node_budget = int(blast_cap), int(node_budget)
    req_ids = extract_identifiers(request, conn)
    if not req_ids:
        return Retrieval([], [], set(), [], 0.0, [])

    alias: dict[str, str] = {}
    resolved_rows: dict[str, list] = {}
    for ident in req_ids:
        rows = lookup_symbols(conn, ident)
        if not rows:
            for tgt in alias_targets(conn, ident):
                rows = lookup_symbols(conn, tgt)
                if rows:
                    alias[ident] = tgt
                    break
        if rows:
            resolved_rows[ident] = list(rows)
    resolved = [t for t in req_ids if t in resolved_rows]
    coverage = len(resolved) / len(req_ids)
    if not resolved_rows:
        return Retrieval(req_ids, [], set(), [], 0.0, [])

    tokens = query_tokens(request, req_ids + list(alias.values()))
    seed_rows: list = []
    for rows in resolved_rows.values():
        seed_rows.extend(rank_seeds(rows, tokens, per_name=per_name))
    seeds = list(dict.fromkeys(r["id"] for r in seed_rows))

    nodes = expand_shared(conn, seeds, hops=hops, ring_cap=ring_cap, blast_cap=blast_cap, node_budget=node_budget)
    nodes = sort_nodes(conn, nodes, tokens, weights=weights)

    spans: list[Span] = []
    seen_chunks: set[int] = set()
    for n in nodes:
        sp = _span_for_symbol(conn, n[0], n[5], n[6], seen_chunks)
        if sp is not None:
            spans.append(sp)
            if len(spans) >= limit:
                break

    hit = {n[1] for n in nodes}
    protected = {alias.get(t, t) if alias.get(t, t) in hit else t for t in resolved}
    return Retrieval(req_ids, resolved, protected, spans, coverage, nodes)
