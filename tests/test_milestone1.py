"""Milestone 1 invariant tests."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from local_agent import db, ingest, ledger, retrieve


# --------------------------------------------------------------------------- fixtures

PY_UTIL = '''"""Utility helpers."""
import os
from .core import Engine


def normalize_path(p):
    return os.path.normpath(p)


class Engine2(Engine):
    def run(self):
        return normalize_path("a")


async def fetch_data(url):
    return normalize_path(url)
'''

PY_CORE = '''class Engine:
    def start(self):
        return 1
'''

TS_APP = '''import { helper } from './lib/helper';

export function mainLoop(x: number): number {
  return helper(x) + compute(x);
}

const compute = (x: number) => x * 2;

export class Server {
  start() {
    return mainLoop(1);
  }
}
'''

LISP = '''(require 'utils)

(define-syntax my-when
  (syntax-rules ()
    ((my-when c b) (if c b))))

(defun compute-total (xs)
  (my-when xs (apply #'+ xs)))
'''

C_MAIN = '''#include "util.h"
#define MAX_N 10

int add(int a, int b) {
    return a + b;
}

int main(void) {
    return add(1, 2);
}
'''

README = '''# Guide

Use busy_timeout and --allow-write flags.

## Schema

See src/db/schema.ts for define-syntax notes.
'''


@pytest.fixture
def conn():
    c = db.open_db(":memory:")
    yield c
    c.close()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "pkg").mkdir(parents=True)
    (r / "lib").mkdir()
    (r / "pkg" / "util.py").write_text(PY_UTIL)
    (r / "pkg" / "core.py").write_text(PY_CORE)
    (r / "app.ts").write_text(TS_APP)
    (r / "lib" / "helper.ts").write_text("export function helper(x: number): number {\n  return x + 1;\n}\n")
    (r / "macros.lisp").write_text(LISP)
    (r / "main.c").write_text(C_MAIN)
    (r / "README.md").write_text(README)
    return r


@pytest.fixture
def indexed(conn, repo):
    ingest.ingest_repo(conn, repo)
    return conn


def add_source(c, path="a.py", h="h", sup=None):
    cur = c.execute(
        "INSERT INTO sources(path, content_hash, byte_size, extractor_version, superseded_by) VALUES (?, ?, 1, 't', ?)",
        (path, h, sup),
    )
    return cur.lastrowid


def add_chunk(c, sid, idx=0, text="hello", s=1, e=1):
    cur = c.execute(
        "INSERT INTO chunks(source_id, chunk_index, start_line, end_line, byte_start, byte_end, text, content_hash, token_estimate)"
        " VALUES (?, ?, ?, ?, 0, ?, ?, 'x', 1)",
        (sid, idx, s, e, len(text), text),
    )
    return cur.lastrowid


def fts_rows(c, term):
    return [r[0] for r in c.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?", ('"' + term + '"',))]


# --------------------------------------------------------------------------- pragmas

def test_pragmas_and_user_version(tmp_path):
    c = db.open_db(tmp_path / "x.db")
    g = lambda p: c.execute(f"PRAGMA {p}").fetchone()[0]
    assert g("journal_mode") == "wal"
    assert g("foreign_keys") == 1
    assert g("busy_timeout") == 5000
    assert g("synchronous") == 1
    assert g("temp_store") == 2
    assert g("cache_size") == -8000
    assert g("wal_autocheckpoint") == 1000
    assert g("user_version") == 1
    # idempotent re-init
    assert db.init_db(c) == 1
    c.close()
    c2 = db.connect(tmp_path / "x.db")
    assert c2.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert db.init_db(c2) == 1
    c2.close()


def test_newer_schema_rejected(tmp_path):
    c = db.connect(tmp_path / "y.db")
    c.execute("PRAGMA user_version = 99")
    with pytest.raises(db.SchemaVersionError):
        db.init_db(c)


# --------------------------------------------------------------------------- CHECK constraints

@pytest.mark.parametrize("bad", ["../foo", "a/../b", "a/..", "..", "a\\b", "/c/foo", "/abs", "C:foo", "C:/foo", "a//b", "", "x" * 1025])
def test_bad_paths_rejected(conn, bad):
    with pytest.raises(sqlite3.IntegrityError):
        add_source(conn, bad)


@pytest.mark.parametrize("good", ["v1..v2.md", "src/db/schema.ts", "..hidden/file.md", "a..b/c.py", "x" * 1024, "dir/file.."])
def test_good_paths_allowed(conn, good):
    add_source(conn, good)


def test_self_supersession_rejected(conn):
    sid = add_source(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE sources SET superseded_by = id WHERE id = ?", (sid,))


def test_active_path_unique(conn):
    add_source(conn, "same.py")
    with pytest.raises(sqlite3.IntegrityError):
        add_source(conn, "same.py")


def test_source_checks(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO sources(path, content_hash, byte_size, extractor_version) VALUES ('b.py', 'h', -1, 't')")
    sid = add_source(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE sources SET reindex_needed = 2 WHERE id = ?", (sid,))


def test_chunk_checks(conn):
    sid = add_source(conn)
    add_chunk(conn, sid, 0)
    with pytest.raises(sqlite3.IntegrityError):
        add_chunk(conn, sid, 0)  # UNIQUE(source_id, chunk_index)
    with pytest.raises(sqlite3.IntegrityError):
        add_chunk(conn, sid, 1, s=0)
    with pytest.raises(sqlite3.IntegrityError):
        add_chunk(conn, sid, 2, s=5, e=4)
    with pytest.raises(sqlite3.IntegrityError):
        add_chunk(conn, 9999, 3)  # FK


def test_edge_kind_check(conn):
    sid = add_source(conn)
    a = conn.execute("INSERT INTO symbols(source_id, name, kind, file, line, end_line) VALUES (?, 'a', 'function', 'a.py', 1, 1)", (sid,)).lastrowid
    b = conn.execute("INSERT INTO symbols(source_id, name, kind, file, line, end_line) VALUES (?, 'b', 'function', 'a.py', 2, 2)", (sid,)).lastrowid
    conn.execute("INSERT INTO edges VALUES (?, ?, 'calls')", (a, b))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO edges VALUES (?, ?, 'inherits')", (a, b))


def _ledger_insert(c, **kw):
    cols = dict(query="q", rung=0, latency_ms=1, citation_count=1, abstained=0, abstention_reason=None, user_judgment=None)
    cols.update(kw)
    keys = ", ".join(cols)
    return c.execute(f"INSERT INTO query_ledger({keys}) VALUES ({', '.join('?' * len(cols))})", tuple(cols.values()))


def test_ledger_checks(conn):
    _ledger_insert(conn)
    with pytest.raises(sqlite3.IntegrityError):
        _ledger_insert(conn, citation_count=0)  # non-abstained with 0 citations
    with pytest.raises(sqlite3.IntegrityError):
        _ledger_insert(conn, abstained=1, citation_count=0, abstention_reason=None)
    with pytest.raises(sqlite3.IntegrityError):
        _ledger_insert(conn, abstained=1, citation_count=0, abstention_reason="")
    _ledger_insert(conn, abstained=1, citation_count=0, abstention_reason="no_hits")
    with pytest.raises(sqlite3.IntegrityError):
        _ledger_insert(conn, rung=4)
    with pytest.raises(sqlite3.IntegrityError):
        _ledger_insert(conn, user_judgment="maybe")
    with pytest.raises(sqlite3.IntegrityError):
        _ledger_insert(conn, latency_ms=-1)


# --------------------------------------------------------------------------- FTS tokenizer

def test_fts_tokenizer(conn):
    sid = add_source(conn, "src/db/schema.ts")
    cid = add_chunk(conn, sid, text="define-syntax busy_timeout --allow-write src/db/schema.ts snake_case_name")
    assert fts_rows(conn, "define-syntax") == [cid]
    assert fts_rows(conn, "--allow-write") == [cid]
    assert fts_rows(conn, "busy_timeout") == [cid]
    assert fts_rows(conn, "snake_case_name") == [cid]
    assert fts_rows(conn, "schema") == [cid]
    assert fts_rows(conn, "busy") == []  # underscore kept: busy_timeout is one token


def test_fts_query_escaping_is_injection_safe(indexed):
    for q in ['busy_timeout" OR "', "NEAR(a b)", "a* AND (b", "col: x", "'; DROP TABLE chunks; --"]:
        retrieve.fts_search(indexed, q)
    assert indexed.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0


# --------------------------------------------------------------------------- supersession

def test_supersession_prunes_fts_keeps_audit(indexed, repo):
    c = indexed
    old = c.execute("SELECT id FROM sources WHERE path='README.md' AND superseded_by IS NULL").fetchone()[0]
    old_chunks = [r[0] for r in c.execute("SELECT id FROM chunks WHERE source_id=?", (old,))]
    assert fts_rows(c, "busy_timeout")
    lid = ledger.record_query(c, query="busy_timeout", rung=0, latency_ms=1, citations=[(old_chunks[0], 1, 1.0)])
    (repo / "README.md").write_text("# Guide\n\nNow mentions wal_autocheckpoint instead.\n")
    st = ingest.ingest_repo(c, repo)
    assert st.updated == 1
    new = c.execute("SELECT id FROM sources WHERE path='README.md' AND superseded_by IS NULL").fetchone()[0]
    assert c.execute("SELECT superseded_by FROM sources WHERE id=?", (old,)).fetchone()[0] == new
    # old chunks remain
    assert [r[0] for r in c.execute("SELECT id FROM chunks WHERE source_id=?", (old,))] == old_chunks
    # citation FK still resolves with provenance
    row = c.execute(
        "SELECT s.path, ch.start_line FROM ledger_citations lc JOIN chunks ch ON ch.id=lc.chunk_id JOIN sources s ON s.id=ch.source_id WHERE lc.ledger_id=?",
        (lid,),
    ).fetchone()
    assert row["path"] == "README.md"
    assert fts_rows(c, "busy_timeout") == []
    assert fts_rows(c, "wal_autocheckpoint")
    assert db.fts_integrity_ok(c)
    # deleting a superseded chunk must not touch (double-delete) the FTS index
    c.execute("DELETE FROM ledger_citations WHERE ledger_id=?", (lid,))
    c.execute("DELETE FROM chunks WHERE id=?", (old_chunks[0],))
    assert db.fts_integrity_ok(c)
    assert fts_rows(c, "wal_autocheckpoint")
    # updating a superseded chunk must not re-add it to FTS
    rest = c.execute("SELECT id FROM chunks WHERE source_id=?", (old,)).fetchall()
    for r in rest:
        c.execute("UPDATE chunks SET text = 'busy_timeout resurrected' WHERE id=?", (r[0],))
    assert fts_rows(c, "busy_timeout") == []
    assert db.fts_integrity_ok(c)


def test_superseded_symbols_not_returned(indexed, repo):
    c = indexed
    (repo / "pkg" / "core.py").write_text("class RenamedEngine:\n    pass\n")
    ingest.ingest_repo(c, repo)
    assert retrieve.lookup_symbols(c, "Engine") == []
    assert retrieve.lookup_symbols(c, "RenamedEngine")


def test_reingest_unchanged_is_noop_and_removed_files(indexed, repo):
    c = indexed
    before = c.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
    st = ingest.ingest_repo(c, repo)
    assert st.unchanged == st.scanned and st.added == 0 and st.updated == 0
    assert c.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == before
    (repo / "main.c").unlink()
    st = ingest.ingest_repo(c, repo)
    assert st.removed == 1
    assert retrieve.lookup_symbols(c, "add") == []
    assert db.fts_integrity_ok(c)


def test_extractor_version_change_triggers_reindex(indexed, repo, monkeypatch):
    monkeypatch.setattr(ingest, "EXTRACTOR_VERSION", "m1-extract-2")
    st = ingest.ingest_repo(indexed, repo)
    assert st.updated == 7


# --------------------------------------------------------------------------- path hygiene

def test_symlink_and_size_and_binary_rejected(conn, repo, tmp_path):
    outside = tmp_path / "secret.py"
    outside.write_text("def leaked_symbol(): pass\n")
    odir = tmp_path / "outside_dir"
    odir.mkdir()
    (odir / "inner.py").write_text("def inner_symbol(): pass\n")
    symlinks_ok = True
    try:
        os.symlink(outside, repo / "link.py")
        os.symlink(odir, repo / "linkdir")
    except OSError:
        symlinks_ok = False
    (repo / "big.txt").write_text("x" * 5000)
    (repo / "bin.md").write_bytes(b"abc\x00def")
    (repo / "latin.md").write_bytes(b"caf\xe9")
    st = ingest.ingest_repo(conn, repo, max_file_bytes=4000)
    reasons = {p: r for p, r in st.skipped}
    if symlinks_ok:
        assert reasons["link.py"] == "symlink"
        assert reasons["linkdir/"] == "symlink"
    assert reasons["big.txt"].startswith("too_large")
    assert reasons["bin.md"] == "binary"
    assert reasons["latin.md"] == "binary"
    paths = {r[0] for r in conn.execute("SELECT path FROM sources")}
    assert not paths & {"link.py", "linkdir/inner.py", "big.txt", "bin.md", "latin.md"}
    if symlinks_ok:
        assert retrieve.lookup_symbols(conn, "leaked_symbol") == []
        # file under a symlinked dir is rejected by component check too
        assert ingest.has_symlink_component(repo, "linkdir/inner.py")


def test_paths_stored_posix(indexed):
    paths = {r[0] for r in indexed.execute("SELECT path FROM sources")}
    assert "pkg/util.py" in paths and all("\\" not in p for p in paths)
    assert ingest.normalize_rel_path("pkg\\util.py") == "pkg/util.py"
    assert ingest.normalize_rel_path("./pkg/./util.py") == "pkg/util.py"
    with pytest.raises(ValueError):
        ingest.normalize_rel_path("../etc/passwd")


def test_chunk_byte_spans_exact(indexed, repo):
    for r in indexed.execute("SELECT c.*, s.path FROM chunks c JOIN sources s ON s.id=c.source_id"):
        data = (repo / r["path"]).read_bytes()
        assert data[r["byte_start"]:r["byte_end"]].decode("utf-8") == r["text"]
        assert r["text"].count("\n") >= 0
        assert data[: r["byte_start"]].count(b"\n") == r["start_line"] - 1


def test_prose_chunk_overlap_and_coverage():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 5 for i in range(40))
    doc = ingest.TextDoc(text)
    chunks = ingest.prose_chunks(doc, max_lines=10, overlap=3)
    assert len(chunks) > 1
    covered = set()
    for ch in chunks:
        covered.update(range(ch.start_line, ch.end_line + 1))
    assert covered == set(range(1, doc.n_lines + 1))
    assert any(b.start_line <= a.end_line for a, b in zip(chunks, chunks[1:]))


# --------------------------------------------------------------------------- AST symbols + graph

def _sym(c, name, file=None):
    q = "SELECT sym.* FROM symbols sym JOIN sources s ON s.id=sym.source_id WHERE s.superseded_by IS NULL AND sym.name=?"
    args = [name]
    if file:
        q += " AND sym.file=?"
        args.append(file)
    return c.execute(q, args).fetchall()


def _edge(c, src_name, kind, dst_name):
    return c.execute(
        "SELECT 1 FROM edges e JOIN symbols a ON a.id=e.src JOIN symbols b ON b.id=e.dst"
        " JOIN sources sa ON sa.id=a.source_id JOIN sources sb ON sb.id=b.source_id"
        " WHERE sa.superseded_by IS NULL AND sb.superseded_by IS NULL AND a.name=? AND e.kind=? AND b.name=?",
        (src_name, kind, dst_name),
    ).fetchone() is not None


def test_python_ast_symbols(indexed):
    c = indexed
    kinds = {r["name"]: r["kind"] for r in c.execute("SELECT name, kind FROM symbols")}
    assert kinds["normalize_path"] == "function"
    assert kinds["fetch_data"] == "async_function"
    assert kinds["Engine2"] == "class"
    assert kinds["run"] == "method"
    run = _sym(c, "run", "pkg/util.py")[0]
    eng2 = _sym(c, "Engine2")[0]
    assert run["scope_id"] == eng2["id"]
    lines = PY_UTIL.splitlines()
    assert lines[run["line"] - 1].strip() == "def run(self):"
    assert lines[run["end_line"] - 1].strip().startswith('return normalize_path')


def test_edges_and_two_hop_walk(indexed):
    c = indexed
    assert _edge(c, "pkg/util.py", "defines", "normalize_path")
    assert _edge(c, "Engine2", "defines", "run")
    assert _edge(c, "Engine", "defines", "start")
    assert _edge(c, "run", "calls", "normalize_path")
    assert _edge(c, "fetch_data", "calls", "normalize_path")
    assert _edge(c, "pkg/util.py", "imports", "pkg/core.py")
    assert _edge(c, "pkg/util.py", "imports", "Engine")
    assert _edge(c, "Engine2", "calls", "Engine")
    # TS + Lisp + C
    assert _edge(c, "mainLoop", "calls", "helper")
    assert _edge(c, "app.ts", "imports", "lib/helper.ts")
    assert _edge(c, "Server", "defines", "start")
    assert _edge(c, "compute-total", "calls", "my-when")
    assert _edge(c, "main", "calls", "add")
    assert _sym(c, "my-when")[0]["kind"] == "macro"

    # 2-hop from normalize_path: callers run/fetch_data (1 hop), Engine2 defines run -> 2 hops
    seed = _sym(c, "normalize_path")[0]["id"]
    dist = retrieve.graph_walk(c, [seed], hops=2)
    names = {c.execute("SELECT name FROM symbols WHERE id=?", (k,)).fetchone()[0]: v for k, v in dist.items()}
    assert names["run"] == 1 and names["fetch_data"] == 1
    assert names["Engine2"] == 2
    dist1 = retrieve.graph_walk(c, [seed], hops=1)
    assert eng2_id(c) not in dist1
    # result cap
    assert len(retrieve.graph_walk(c, [seed], hops=2, limit=1)) <= 2


def eng2_id(c):
    return _sym(c, "Engine2")[0]["id"]


def test_structural_spans_resolve_to_chunks(indexed):
    resolved, unresolved, spans = retrieve.structural_search(indexed, ["normalize_path"])
    assert list(resolved) == ["normalize_path"] and unresolved == []
    top = spans[0]
    assert top.path == "pkg/util.py" and top.start_line <= 5 <= top.end_line
    assert PY_UTIL.splitlines()[top.symbol_line - 1].startswith("def normalize_path") and top.hops == 0
    assert any(s.hops == 1 for s in spans)


# --------------------------------------------------------------------------- identifiers + coverage gate

def test_extract_identifiers(indexed):
    ids = retrieve.extract_identifiers("How does define-syntax and --allow-write relate to busyTimeout in src/db/schema.ts?", indexed)
    assert "define-syntax" in ids and "--allow-write" in ids and "busyTimeout" in ids and "src/db/schema.ts" in ids
    assert retrieve.extract_identifiers("what is the best way to cook pasta", indexed) == []
    assert "Engine" in retrieve.extract_identifiers("what does Engine do", indexed)
    assert retrieve.extract_identifiers("explain \x60my-when\x60", indexed) == ["my-when"]


def test_coverage_decision_thresholds():
    assert retrieve.coverage_decision(0.0) == ("abstain", "low_symbol_coverage")
    assert retrieve.coverage_decision(0.59)[0] == "abstain"
    assert retrieve.coverage_decision(0.6)[0] == "escalate_remote"
    assert retrieve.coverage_decision(0.75)[0] == "escalate_remote"
    assert retrieve.coverage_decision(0.8499)[0] == "escalate_remote"
    assert retrieve.coverage_decision(0.85)[0] == "local_answer"
    assert retrieve.coverage_decision(1.0)[0] == "local_answer"


def test_coverage_gate_end_to_end(indexed):
    c = indexed
    r = retrieve.answer_query(c, "normalize_path fetch_data Engine2 run")
    assert r.decision == "local_answer" and r.coverage == 1.0 and r.spans
    r = retrieve.answer_query(c, "normalize_path fetch_data Engine2 missing_a")  # 3/4 = 0.75
    assert r.decision == "escalate_remote" and r.spans
    r = retrieve.answer_query(c, "normalize_path missing_a missing_b")  # 1/3
    assert r.decision == "abstain" and r.reason == "low_symbol_coverage" and r.spans == []
    row = c.execute("SELECT abstained, abstention_reason, citation_count FROM query_ledger WHERE id=?", (r.ledger_id,)).fetchone()
    assert tuple(row) == (1, "low_symbol_coverage", 0)


def test_prose_gate(indexed):
    c = indexed
    r = retrieve.answer_query(c, "which flags are mentioned in the guide")
    assert r.mode == "prose" and r.decision == "local_answer" and r.spans[0].path == "README.md"
    r = retrieve.answer_query(c, "quantum chromodynamics lagrangian")
    assert r.decision == "abstain" and r.reason == "no_hits"
    r = retrieve.answer_query(c, "guide flags", min_fts_score=1e9)
    assert r.decision == "abstain" and r.reason == "below_score_threshold"


def test_missing_upsert_counts(indexed):
    c = indexed
    retrieve.answer_query(c, "ghost_symbol_q")
    retrieve.answer_query(c, "ghost_symbol_q and other")
    row = c.execute("SELECT count, last_seen FROM missing WHERE ident='ghost_symbol_q'").fetchone()
    assert row["count"] == 2
    assert row["last_seen"].endswith("+00:00")


# --------------------------------------------------------------------------- citations

def test_verify_citations(indexed):
    c = indexed
    res = retrieve.answer_query(c, "normalize_path")
    closed = res.spans
    ok, err = retrieve.verify_citations(c, ["pkg/util.py:5"], closed)
    assert ok, err
    ok, err = retrieve.verify_citations(c, [closed[0].chunk_id], closed)
    assert ok, err
    ok, err = retrieve.verify_citations(c, ["pkg\\util.py:5-6"], closed)
    assert ok, err
    ok, err = retrieve.verify_citations(c, [], closed)
    assert not ok and err == ["no_citations"]
    ok, err = retrieve.verify_citations(c, ["pkg/util.py:999"], closed)
    assert not ok and "unresolvable" in err[0]
    ok, err = retrieve.verify_citations(c, ["README.md:1"], closed)
    assert not ok and "outside_closed_set" in err[0]
    ok, err = retrieve.verify_citations(c, ["no/such/file.py:1"], closed)
    assert not ok
    outside = c.execute("SELECT id FROM chunks WHERE id NOT IN (%s)" % ",".join(str(s.chunk_id) for s in closed)).fetchone()[0]
    ok, err = retrieve.verify_citations(c, [outside], closed)
    assert not ok and "chunk_outside_closed_set" in err[0]
    ok, err = retrieve.verify_citations(c, [10**6], closed)
    assert not ok and "unknown_chunk_id" in err[0]
    # one good + one hallucinated => reject whole answer
    ok, err = retrieve.verify_citations(c, ["pkg/util.py:5", "pkg/util.py:999"], closed)
    assert not ok


# --------------------------------------------------------------------------- ledger

def test_record_query_atomic(indexed):
    c = indexed
    cid = c.execute("SELECT id FROM chunks LIMIT 1").fetchone()[0]
    before = c.execute("SELECT COUNT(*) FROM query_ledger").fetchone()[0]
    lid = ledger.record_query(c, query="ok", rung=0, latency_ms=2, citations=[(cid, 1, 0.5)])
    assert c.execute("SELECT citation_count FROM query_ledger WHERE id=?", (lid,)).fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        ledger.record_query(c, query="bad fk", rung=0, latency_ms=2, citations=[(cid, 1, None), (999999, 2, None)])
    assert c.execute("SELECT COUNT(*) FROM query_ledger").fetchone()[0] == before + 1
    assert not c.in_transaction
    with pytest.raises(ledger.LedgerError):
        ledger.record_query(c, query="mismatch", rung=0, latency_ms=2, citations=[cid], citation_count=3)
    with pytest.raises(sqlite3.IntegrityError):
        ledger.record_query(c, query="no cites", rung=0, latency_ms=2, citations=[])
    assert not c.in_transaction


def test_ledger_citation_restrict_delete(indexed):
    c = indexed
    cid = c.execute("SELECT id FROM chunks LIMIT 1").fetchone()[0]
    ledger.record_query(c, query="ok", rung=0, latency_ms=2, citations=[cid])
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("DELETE FROM chunks WHERE id=?", (cid,))


def test_judgments(indexed):
    c = indexed
    r = retrieve.answer_query(c, "normalize_path")
    for j in ("good", "wrong", "escalate"):
        ledger.record_judgment(c, r.ledger_id, j)
        assert c.execute("SELECT user_judgment FROM query_ledger WHERE id=?", (r.ledger_id,)).fetchone()[0] == j
    with pytest.raises(ledger.LedgerError):
        ledger.record_judgment(c, r.ledger_id, "meh")
    with pytest.raises(ledger.LedgerError):
        ledger.record_judgment(c, 424242, "good")
    rows = ledger.list_ledger(c)
    assert rows[0]["citations"][0]["path"]


def test_cli_smoke(tmp_path, repo, capsys):
    from local_agent import cli
    dbp = str(tmp_path / "cli.db")
    assert cli.main(["--db", dbp, "init"]) == 0
    assert cli.main(["--db", dbp, "ingest", str(repo)]) == 0
    assert cli.main(["--db", dbp, "query", "normalize_path", "--cite", "pkg/util.py:5"]) == 0
    assert cli.main(["--db", dbp, "fts", "busy_timeout"]) == 0
    assert cli.main(["--db", dbp, "query", "ghost_zz"]) == 0
    assert cli.main(["--db", dbp, "missing"]) == 0
    assert cli.main(["--db", dbp, "ledger"]) == 0
    assert cli.main(["--db", dbp, "judge", "1", "good"]) == 0
    assert cli.main(["--db", dbp, "stats"]) == 0
    out = capsys.readouterr().out
    assert '"citation_check"' in out and "ghost_zz" in out


# ============================================================================
# Upgrade pass: aliases, scope-ranked seeds, nested-scope calls, fast skip, thresholds, ledger coverage
# ============================================================================
import json
import subprocess
import sys

from local_agent import aliases, cli


def _mkrepo(tmp_path, files: dict):
    root = tmp_path / "r2"
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    root.mkdir(exist_ok=True)
    return root


def _cli(dbp, *args):
    return cli.main(["--db", str(dbp)] + list(args))


# --------------------------------------------------------------------------- schema additions

def test_schema_aliases_and_ledger_columns(conn):
    cols = {r[1]: r for r in conn.execute("PRAGMA table_info(query_ledger)")}
    assert {"coverage", "requested_count", "span_count"} <= set(cols)
    assert cols["requested_count"][4] == "0" and cols["span_count"][4] == "0"
    conn.execute("INSERT INTO aliases(alias, target) VALUES ('norm_path', 'normalize_path')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO aliases(alias, target) VALUES ('norm_path', 'other')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO aliases(alias, target) VALUES ('x', NULL)")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    for bad in ({"requested_count": -1}, {"span_count": -1}):
        with pytest.raises(sqlite3.IntegrityError):
            _ledger_insert(conn, **bad)


def test_old_v1_db_gets_additive_upgrade(tmp_path):
    p = tmp_path / "old.db"
    c = db.connect(p)
    c.executescript(
        "CREATE TABLE query_ledger (id INTEGER PRIMARY KEY, query TEXT NOT NULL);"
        "INSERT INTO query_ledger(query) VALUES ('kept');"
        "CREATE TABLE missing (ident TEXT PRIMARY KEY, count INTEGER NOT NULL DEFAULT 1, last_seen TEXT NOT NULL);"
        "INSERT INTO missing VALUES ('ghost_a', 3, 'x');"
        "PRAGMA user_version = 1;"
    )
    db.init_db(c)
    cols = {r[1] for r in c.execute("PRAGMA table_info(query_ledger)")}
    assert {"coverage", "requested_count", "span_count"} <= cols
    assert c.execute("SELECT query FROM query_ledger").fetchone()[0] == "kept"
    assert c.execute("SELECT count FROM missing WHERE ident='ghost_a'").fetchone()[0] == 3
    assert c.execute("SELECT COUNT(*) FROM aliases").fetchone()[0] == 0
    assert db.get_user_version(c) == 1
    c.close()


# --------------------------------------------------------------------------- aliases

def _seed_missing(c, ident, count):
    c.execute("INSERT INTO missing(ident, count, last_seen) VALUES (?, ?, 'now')", (ident, count))


def test_alias_dry_run_top2_and_apply_top1_only(indexed):
    c = indexed
    # two close targets for 'normalise_path': normalize_path (best) and ... ensure a 2nd candidate exists
    sid = c.execute("SELECT id FROM sources WHERE path='pkg/core.py' AND superseded_by IS NULL").fetchone()[0]
    c.execute("INSERT INTO symbols(source_id, name, kind, file, line, end_line) VALUES (?, 'normalise_paths', 'function', 'pkg/core.py', 1, 1)", (sid,))
    _seed_missing(c, "normalise_path", 3)
    _seed_missing(c, "normalize_pth", 1)  # below --min=2
    sug = aliases.suggest(c, 2)
    idents = [s["ident"] for s in sug]
    assert "normalise_path" in idents and "normalize_pth" not in idents
    s = next(s for s in sug if s["ident"] == "normalise_path")
    assert len(s["candidates"]) == 2  # dry-run shows top 2
    assert c.execute("SELECT COUNT(*) FROM aliases").fetchone()[0] == 0  # dry-run writes nothing
    best = s["candidates"][0]
    applied = aliases.apply(c, 2)
    stored = dict(c.execute("SELECT alias, target FROM aliases").fetchall())
    assert stored["normalise_path"] == best
    assert stored["normalise_path"] != s["candidates"][1]  # match #2 never overwrote match #1
    assert {"alias": "normalise_path", "target": best} in applied
    # re-apply does not overwrite
    c.execute("UPDATE aliases SET target='custom_target' WHERE alias='normalise_path'")
    aliases.apply(c, 2)
    assert c.execute("SELECT target FROM aliases WHERE alias='normalise_path'").fetchone()[0] == "custom_target"


def test_alias_apply_skips_identity(indexed):
    c = indexed
    # a missing ident that equals a symbol only after normalization difference? ident == target skip
    _seed_missing(c, "normalize_path", 5)
    aliases.apply(c, 2)
    assert c.execute("SELECT COUNT(*) FROM aliases WHERE alias = target").fetchone()[0] == 0


def test_alias_expansion_during_retrieval(indexed):
    c = indexed
    c.execute("INSERT INTO aliases(alias, target) VALUES ('norm_path', 'normalize_path')")
    r = retrieve.answer_query(c, "what does norm_path do")
    assert "norm_path" in r.identifiers
    assert r.resolved == ["norm_path"] and r.coverage == 1.0 and r.decision == "local_answer"
    assert r.spans and r.spans[0].path == "pkg/util.py"
    # alias-resolved identifier is NOT logged as missing
    assert c.execute("SELECT COUNT(*) FROM missing WHERE ident='norm_path'").fetchone()[0] == 0
    # backtick alias too
    r = retrieve.answer_query(c, "explain \x60norm_path\x60")
    assert r.resolved == ["norm_path"]


def test_record_missing_only_unresolved(indexed):
    c = indexed
    out = retrieve.record_missing(c, ["normalize_path", "ghost_q1", "ghost_q1"], {"normalize_path"})
    assert out == ["ghost_q1"]
    assert c.execute("SELECT COUNT(*) FROM missing WHERE ident='normalize_path'").fetchone()[0] == 0
    retrieve.answer_query(c, "normalize_path ghost_q2")
    assert c.execute("SELECT COUNT(*) FROM missing WHERE ident='normalize_path'").fetchone()[0] == 0
    assert c.execute("SELECT count FROM missing WHERE ident='ghost_q2'").fetchone()[0] == 1


def test_stale_alias_audit(indexed, repo):
    c = indexed
    c.execute("INSERT INTO aliases(alias, target) VALUES ('np', 'normalize_path')")
    c.execute("INSERT INTO aliases(alias, target) VALUES ('gone', 'vanished_symbol')")
    assert aliases.audit(c) == [{"alias": "gone", "target": "vanished_symbol"}]
    (repo / "pkg" / "util.py").write_text("def something_else():\n    return 1\n")
    ingest.ingest_repo(c, repo)
    stale = {a["alias"] for a in aliases.audit(c)}
    assert stale == {"np", "gone"}  # superseded symbols don't count as active


def test_extract_identifiers_cap_and_backticks(indexed):
    q = " ".join(f"\x60tok_{i}\x60" for i in range(20))
    ids = retrieve.extract_identifiers(q, indexed)
    assert len(ids) == 12 and ids[0] == "tok_0"
    assert retrieve.extract_identifiers("see \x60plainword\x60 and `a-b`", indexed) == ["plainword", "a-b"]


# --------------------------------------------------------------------------- scope-ranked seeds

SCOPE_FILES = {
    "models.py": '''class AuthService:
    def verify(self, token):
        return bool(token)


class User:
    def get(self):
        return 1

    def login(self, token):
        svc = AuthService()
        return svc.verify(token)


class Post:
    def get(self):
        return 2
''',
    "more.py": "class Comment:\n    def get(self):\n        return 3\n\n\nclass Tag:\n    def get(self):\n        return 4\n\n\nclass Like:\n    def get(self):\n        return 5\n",
}






def test_scope_ranked_seeds_and_cross_class_hops(conn, tmp_path):
    root = _mkrepo(tmp_path, SCOPE_FILES)
    ingest.ingest_repo(conn, root)
    gets = retrieve.lookup_symbols(conn, "get")
    assert len(gets) == 5
    toks = retrieve.query_tokens("how does User.get work", ["User.get"])
    ranked = retrieve.rank_seeds(gets, toks, per_name=3)
    assert len(ranked) == 3  # per_name cap
    assert ranked[0]["scope_name"] == "User"
    resolved, unresolved, spans = retrieve.structural_search(conn, ["get"], query="Post.get")
    seeds0 = [s for s in spans if s.hops == 0]
    assert seeds0[0].symbol == "get"
    top_scope = conn.execute(
        "SELECT sc.name FROM symbols sym LEFT JOIN symbols sc ON sc.id=sym.scope_id WHERE sym.name='get' AND sym.line=?",
        (seeds0[0].symbol_line,),
    ).fetchone()[0]
    assert top_scope == "Post"
    # dotted ident resolves to all 'get' but ranks User first
    r = retrieve.answer_query(conn, "explain User.get")
    first = next(s for s in r.spans if s.hops == 0)
    sc = conn.execute(
        "SELECT sc.name FROM symbols sym LEFT JOIN symbols sc ON sc.id=sym.scope_id WHERE sym.name='get' AND sym.line=?",
        (first.symbol_line,),
    ).fetchone()[0]
    assert sc == "User"
    # cross-class hop preserved: User.login -> AuthService.verify
    assert _edge(conn, "login", "calls", "verify")
    resolved, unresolved, spans = retrieve.structural_search(conn, ["login"], query="User.login")
    # spans are de-duplicated per chunk (verify shares AuthService's chunk), so check the walk itself
    login = _sym(conn, "login")[0]
    verify = _sym(conn, "verify")[0]
    dist = retrieve.graph_walk(conn, [login["id"]], hops=2)
    assert verify["id"] in dist and 1 <= dist[verify["id"]] <= 2
    assert any(s.symbol == "AuthService" and s.hops == 1 for s in spans)
    r = retrieve.answer_query(conn, "User.login")
    assert r.decision == "local_answer" and any(s.symbol == "AuthService" for s in r.spans)


# --------------------------------------------------------------------------- nested-scope AST calls

def test_nested_scope_call_boundaries(conn, tmp_path):
    src = '''class Outer:
    def method(self):
        def inner():
            inner_call()
        if True:
            def deeper():
                deeper_call()
        method_call()


def inner_call():
    pass


def deeper_call():
    pass


def method_call():
    pass
'''
    root = _mkrepo(tmp_path, {"n.py": src})
    ingest.ingest_repo(conn, root)
    assert _edge(conn, "inner", "calls", "inner_call")
    assert _edge(conn, "deeper", "calls", "deeper_call")
    assert _edge(conn, "method", "calls", "method_call")
    assert not _edge(conn, "method", "calls", "inner_call")
    assert not _edge(conn, "method", "calls", "deeper_call")
    assert not _edge(conn, "Outer", "calls", "inner_call")


# --------------------------------------------------------------------------- fast skip + force

def test_mtime_size_fast_skip_and_force_preserves_missing_aliases(indexed, repo, monkeypatch):
    c = indexed
    retrieve.answer_query(c, "ghost_keep_me")
    c.execute("INSERT INTO aliases(alias, target) VALUES ('np', 'normalize_path')")
    calls = []
    real = ingest.sha256_hex
    monkeypatch.setattr(ingest, "sha256_hex", lambda d: calls.append(1) or real(d))
    st = ingest.ingest_repo(c, repo)
    assert st.unchanged == st.scanned == 7 and st.fast_skipped == 7
    assert calls == []  # no hashing on steady state
    # content change (size differs) -> hashed and updated
    (repo / "pkg" / "core.py").write_text("class Engine:\n    def start(self):\n        return 12345\n")
    st = ingest.ingest_repo(c, repo)
    assert st.updated == 1 and st.fast_skipped == 6 and len(calls) >= 1
    # force: bypass fast skip, re-index in place, keep missing + aliases, same DB file
    calls.clear()
    before = c.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
    st = ingest.ingest_repo(c, repo, force=True)
    assert st.fast_skipped == 0 and len(calls) >= 7
    assert st.updated == 7 and c.execute("SELECT COUNT(*) FROM sources").fetchone()[0] > before
    assert c.execute("SELECT count FROM missing WHERE ident='ghost_keep_me'").fetchone()[0] == 1
    assert c.execute("SELECT target FROM aliases WHERE alias='np'").fetchone()[0] == "normalize_path"
    assert retrieve.lookup_symbols(c, "normalize_path")
    assert db.fts_integrity_ok(c)
    assert c.execute("SELECT COUNT(*) FROM sources WHERE superseded_by IS NULL AND topic IS NOT 'deleted'").fetchone()[0] == 7


def test_walk_prunes_skip_dirs(conn, tmp_path):
    root = _mkrepo(tmp_path, {
        "ok.py": "def ok_fn():\n    pass\n",
        "node_modules/dep/index.js": "function dep_fn() {}\n",
        ".git/hooks/h.py": "def git_fn():\n    pass\n",
        "dist/d.py": "def dist_fn():\n    pass\n",
        "build/b.py": "def build_fn():\n    pass\n",
        ".venv/lib/v.py": "def venv_fn():\n    pass\n",
        "pkg/__pycache__/c.py": "def pyc_fn():\n    pass\n",
    })
    st = ingest.ingest_repo(conn, root)
    assert st.scanned == 1
    paths = {r[0] for r in conn.execute("SELECT path FROM sources")}
    assert paths == {"ok.py"}


def test_cli_force_aliases_audit(tmp_path, repo, capsys):
    dbp = tmp_path / "cli2.db"
    assert _cli(dbp, "ingest", str(repo)) == 0
    capsys.readouterr()
    assert _cli(dbp, "ingest", str(repo)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fast_skipped"] == 7
    assert _cli(dbp, "ingest", str(repo), "--force") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fast_skipped"] == 0 and out["updated"] == 7
    c = db.open_db(dbp)
    _seed_missing(c, "normalise_path", 2)
    c.execute("INSERT INTO aliases(alias, target) VALUES ('gone', 'no_such_symbol')")
    c.close()
    assert _cli(dbp, "aliases", "--min=2") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["suggestions"][0]["candidates"][0] == "normalize_path"
    assert _cli(dbp, "aliases", "--apply") == 0
    out = json.loads(capsys.readouterr().out)
    assert {"alias": "normalise_path", "target": "normalize_path"} in out["applied"]
    assert _cli(dbp, "audit-aliases") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stale_aliases"] == [{"alias": "gone", "target": "no_such_symbol"}]


# --------------------------------------------------------------------------- ctags optional path

def test_ctags_absent_falls_back(indexed, monkeypatch):
    monkeypatch.setattr(ingest.shutil, "which", lambda name: None)
    assert ingest.ctags_path() is None
    assert ingest.ctags_symbols(Path("app.ts")) is None


def test_ctags_merge_when_available(conn, tmp_path, monkeypatch):
    root = _mkrepo(tmp_path, {"a.ts": "export class Widget {\n  render() {\n    return draw();\n  }\n}\n\nfunction draw() {\n  return 1;\n}\n"})
    fake = [("Widget", "class", 1, None), ("render", "method", 2, "Widget"), ("draw", "function", 6, None),
            ("extraConst", "variable", 9, None)]
    monkeypatch.setattr(ingest, "ctags_path", lambda: "/usr/bin/ctags")
    monkeypatch.setattr(ingest, "ctags_symbols", lambda full: fake)
    st = ingest.ingest_repo(conn, root)
    assert st.ctags_files == 1
    names = {r["name"] for r in conn.execute("SELECT name FROM symbols")}
    assert {"Widget", "render", "draw", "extraConst"} <= names
    render = _sym(conn, "render")[0]
    assert render["scope_id"] == _sym(conn, "Widget")[0]["id"]
    assert _edge(conn, "render", "calls", "draw")  # lightweight refs kept


# --------------------------------------------------------------------------- thresholds via env

def test_env_thresholds(indexed, monkeypatch):
    monkeypatch.delenv("ABSTAIN_BELOW", raising=False)
    monkeypatch.delenv("ESCALATE_BELOW", raising=False)
    assert retrieve.get_thresholds() == (0.60, 0.85)
    monkeypatch.setenv("ABSTAIN_BELOW", "0.80")
    monkeypatch.setenv("ESCALATE_BELOW", "0.95")
    assert retrieve.coverage_decision(0.75)[0] == "abstain"
    assert retrieve.coverage_decision(0.9)[0] == "escalate_remote"
    assert retrieve.coverage_decision(0.75, abstain_below=0.5)[0] == "escalate_remote"  # arg overrides env
    r = retrieve.answer_query(indexed, "normalize_path fetch_data Engine2 missing_a")  # 0.75
    assert r.decision == "abstain"
    r = retrieve.answer_query(indexed, "normalize_path fetch_data Engine2 missing_a", abstain_below=0.6, escalate_below=0.85)
    assert r.decision == "escalate_remote"
    monkeypatch.setenv("ABSTAIN_BELOW", "not-a-number")
    assert retrieve.get_thresholds()[0] == 0.60


# --------------------------------------------------------------------------- ledger coverage fields

def test_ledger_records_coverage_counts(indexed):
    c = indexed
    r = retrieve.answer_query(c, "normalize_path fetch_data Engine2 missing_a")  # 3/4
    row = c.execute("SELECT coverage, requested_count, span_count, citation_count FROM query_ledger WHERE id=?",
                    (r.ledger_id,)).fetchone()
    assert row["coverage"] == 0.75 and row["requested_count"] == 4
    assert row["span_count"] == len(r.spans) == row["citation_count"] > 0
    r = retrieve.answer_query(c, "normalize_path missing_a missing_b")  # abstain
    row = c.execute("SELECT coverage, requested_count, span_count FROM query_ledger WHERE id=?", (r.ledger_id,)).fetchone()
    assert abs(row["coverage"] - 1 / 3) < 1e-9 and row["requested_count"] == 3 and row["span_count"] == 0
    r = retrieve.answer_query(c, "which flags are mentioned in the guide")  # prose
    row = c.execute("SELECT coverage, requested_count, span_count FROM query_ledger WHERE id=?", (r.ledger_id,)).fetchone()
    assert row["coverage"] is None and row["requested_count"] == 0 and row["span_count"] == len(r.spans)
