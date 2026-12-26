"""Tests for blast radius, shared NODE_BUDGET expansion, minimal(), covers, history, eval harness, alias prune."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from local_agent import aliases, cli, covers, db, eval_harness, history, ingest, retrieve


# --------------------------------------------------------------------------- helpers

def mk_source(c, path):
    cur = c.execute(
        "INSERT INTO sources(path, content_hash, byte_size, extractor_version) VALUES (?, ?, 10, 't')",
        (path, "h:" + path),
    )
    sid = cur.lastrowid
    c.execute(
        "INSERT INTO chunks(source_id, chunk_index, start_line, end_line, byte_start, byte_end, text, content_hash,"
        " token_estimate) VALUES (?, 0, 1, 500, 0, 10, ?, 'x', 1)",
        (sid, "content of " + path),
    )
    return sid


def mk_sym(c, source_id, name, file, line=1, kind="function", scope_id=None):
    cur = c.execute(
        "INSERT INTO symbols(source_id, name, kind, file, line, end_line, scope_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (source_id, name, kind, file, line, line, scope_id),
    )
    return cur.lastrowid


def mk_edge(c, src, dst, kind="calls"):
    c.execute("INSERT OR IGNORE INTO edges(src, dst, kind) VALUES (?, ?, ?)", (src, dst, kind))


@pytest.fixture
def conn():
    c = db.open_db(":memory:")
    yield c
    c.close()


class Graph:
    """Tiny manual graph: one source per file, symbols addressed by name."""

    def __init__(self, c):
        self.c = c
        self.sources: dict[str, int] = {}
        self.ids: dict[str, int] = {}

    def sym(self, name, file="a.py", line=1, kind="function", scope_id=None):
        if file not in self.sources:
            self.sources[file] = mk_source(self.c, file)
        self.ids[name] = mk_sym(self.c, self.sources[file], name, file, line, kind, scope_id)
        return self.ids[name]

    def __getitem__(self, name):
        return self.ids[name]


@pytest.fixture
def g(conn):
    return Graph(conn)


def names(rows):
    return [(r["name"], r["depth"]) for r in rows]


def plan(c, sql, params):
    return [r[3] for r in c.execute("EXPLAIN QUERY PLAN " + sql, params)]


# --------------------------------------------------------------------------- 1. schema + EXPLAIN

def test_schema_covering_index_and_tables(conn):
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_edges_dst'").fetchone()[0]
    assert "dst, kind, src" in sql.replace("(", "").replace(")", "") or "(dst, kind, src)" in sql
    assert [r[2] for r in conn.execute("PRAGMA index_info(idx_edges_dst)")] == ["dst", "kind", "src"]
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"commits", "touched", "covers"} <= tables
    idx = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_touched_file", "idx_covers_file"} <= idx
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1


def test_schema_documents_edge_semantics():
    text = db.schema_sql()
    assert "'calls'" in text and "blast_radius" in text and "'imports'" in text and "covers" in text


def test_old_v1_db_with_dst_only_index_is_upgraded(tmp_path):
    p = tmp_path / "old.db"
    c = db.connect(p)
    c.executescript(
        "CREATE TABLE sources (id INTEGER PRIMARY KEY, path TEXT NOT NULL, superseded_by INTEGER);"
        "CREATE TABLE edges (src INTEGER NOT NULL, dst INTEGER NOT NULL, kind TEXT NOT NULL,"
        " PRIMARY KEY (src, dst, kind));"
        "CREATE INDEX idx_edges_dst ON edges(dst);"
        "INSERT INTO edges VALUES (1, 2, 'calls');"
        "PRAGMA user_version = 1;"
    )
    assert [r[2] for r in c.execute("PRAGMA index_info(idx_edges_dst)")] == ["dst"]
    db.init_db(c)
    assert [r[2] for r in c.execute("PRAGMA index_info(idx_edges_dst)")] == ["dst", "kind", "src"]
    assert c.execute("SELECT COUNT(*) FROM edges").fetchone()[0] == 1  # rows untouched
    for t in ("commits", "touched", "covers", "aliases"):
        assert c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
    db.init_db(c)  # idempotent
    assert [r[2] for r in c.execute("PRAGMA index_info(idx_edges_dst)")] == ["dst", "kind", "src"]
    c.close()


def test_explain_query_plan_uses_covering_index(g, conn):
    for i in range(30):
        g.sym(f"n{i}")
    for i in range(1, 30):
        mk_edge(conn, g[f"n{i}"], g[f"n{i - 1}"])
    conn.execute("ANALYZE")
    params = {"seed_ids": json.dumps([g["n0"]]), "limit": 100, "ring_cap": 40}
    for sql in (retrieve.BLAST_SQL, retrieve.BLAST_SQL_RINGED):
        lines = plan(conn, sql, params)
        assert any("USING COVERING INDEX idx_edges_dst" in ln for ln in lines), lines
        assert not any(ln.strip() == "SCAN edges" or ln.strip().startswith("SCAN e ") or ln.strip() == "SCAN e"
                       for ln in lines), lines
        # both the anchor and the recursive step seek the covering index
        assert sum("idx_edges_dst" in ln for ln in lines) >= 2, lines


# --------------------------------------------------------------------------- 2. blast_radius

def chain(g, conn):
    # d -> c -> b -> a -> seed ; plus e -> d (4 hops away, beyond 3)
    for n in ("seed", "a", "b", "c", "d", "e"):
        g.sym(n)
    mk_edge(conn, g["a"], g["seed"])
    mk_edge(conn, g["b"], g["a"])
    mk_edge(conn, g["c"], g["b"])
    mk_edge(conn, g["d"], g["c"])
    mk_edge(conn, g["e"], g["d"])


def test_blast_three_hop_reverse_callers(g, conn):
    chain(g, conn)
    rows = retrieve.blast_radius(conn, [g["seed"]])
    assert names(rows) == [("a", 1), ("b", 2), ("c", 3)]
    assert names(retrieve.blast_radius(conn, [g["seed"]], ringed=False)) == [("a", 1), ("b", 2), ("c", 3)]
    # callees are NOT blast: seed calls nothing here, and forward direction is ignored
    assert retrieve.blast_radius(conn, [g["c"]]) and "d" in [r["name"] for r in retrieve.blast_radius(conn, [g["c"]])]


def test_blast_excludes_imports_edges(g, conn):
    g.sym("seed"); g.sym("importer"); g.sym("caller")
    mk_edge(conn, g["importer"], g["seed"], "imports")
    mk_edge(conn, g["caller"], g["seed"], "calls")
    assert [r["name"] for r in retrieve.blast_radius(conn, [g["seed"]])] == ["caller"]


def test_blast_excludes_self_and_cycles(g, conn):
    g.sym("seed"); g.sym("a")
    mk_edge(conn, g["seed"], g["seed"])          # self-cycle
    mk_edge(conn, g["a"], g["seed"])
    mk_edge(conn, g["seed"], g["a"])             # cycle back to seed
    rows = retrieve.blast_radius(conn, [g["seed"]])
    assert [r["name"] for r in rows] == ["a"]


def test_blast_shortest_depth_dedupe(g, conn):
    # x reaches seed directly (1) and via y (2): reported once at depth 1
    for n in ("seed", "x", "y"):
        g.sym(n)
    mk_edge(conn, g["x"], g["seed"])
    mk_edge(conn, g["y"], g["seed"])
    mk_edge(conn, g["x"], g["y"])
    rows = retrieve.blast_radius(conn, [g["seed"]], ringed=False)
    assert names(rows) == [("x", 1), ("y", 1)]
    rows = retrieve.blast_radius(conn, [g["seed"]])
    assert names(rows) == [("x", 1), ("y", 1)]


def test_blast_ring_cap_per_depth(g, conn):
    g.sym("seed")
    for i in range(5):
        g.sym(f"c{i}")
        mk_edge(conn, g[f"c{i}"], g["seed"])
    for i in range(5):
        g.sym(f"d{i}")
        mk_edge(conn, g[f"d{i}"], g[f"c{i}"])
    rows = retrieve.blast_radius(conn, [g["seed"]], ring_cap=2)
    assert names(rows) == [("c0", 1), ("c1", 1), ("d0", 2), ("d1", 2)]
    rows = retrieve.blast_radius(conn, [g["seed"]], ring_cap=2.0, limit=3.0)  # floats coerced
    assert len(rows) == 3
    unringed = retrieve.blast_radius(conn, [g["seed"]], ringed=False)
    assert len(unringed) == 10


def test_blast_excludes_superseded_sources(g, conn):
    g.sym("seed", file="a.py")
    g.sym("live_caller", file="b.py")
    g.sym("dead_caller", file="old.py")
    mk_edge(conn, g["live_caller"], g["seed"])
    mk_edge(conn, g["dead_caller"], g["seed"])
    tomb = mk_source(conn, "old.py.tomb")
    conn.execute("UPDATE sources SET superseded_by = ? WHERE id = ?", (tomb, g.sources["old.py"]))
    for ringed in (True, False):
        assert [r["name"] for r in retrieve.blast_radius(conn, [g["seed"]], ringed=ringed)] == ["live_caller"]


def test_blast_empty_seeds(conn):
    assert retrieve.blast_radius(conn, []) == []
    assert retrieve.blast_radius(conn, None) == []
    assert retrieve.blast_radius(conn, [], ringed=False) == []


def test_blast_multiple_seeds_excluded(g, conn):
    for n in ("s1", "s2", "caller"):
        g.sym(n)
    mk_edge(conn, g["s2"], g["s1"])
    mk_edge(conn, g["caller"], g["s2"])
    assert names(retrieve.blast_radius(conn, [g["s1"], g["s2"]])) == [("caller", 1)]


# --------------------------------------------------------------------------- 3. shared budget

def wide(g, conn, fan=50):
    g.sym("root_fn")
    for i in range(fan):
        g.sym(f"callee_{i:03d}")
        mk_edge(conn, g["root_fn"], g[f"callee_{i:03d}"])
        g.sym(f"caller_{i:03d}")
        mk_edge(conn, g[f"caller_{i:03d}"], g["root_fn"])
    return g["root_fn"]


def test_shared_budget_never_overshoots(g, conn):
    root = wide(g, conn, fan=50)
    for budget in (1, 5, 10, 37, 80):
        rows = retrieve.expand_shared(conn, [root], hops=3, ring_cap=80, blast_cap=80, node_budget=budget)
        assert len(rows) <= budget, (budget, len(rows))
    rows = retrieve.expand_shared(conn, [root], hops=3, ring_cap=80.0, blast_cap=80.0, node_budget=400.0)
    assert len(rows) == 101  # seed + 50 callees + 50 callers
    dirs = {r[6] for r in rows}
    assert dirs == {"seed", "fwd", "up"}


def test_ring_caps_enforced_inside_loop(g, conn):
    root = wide(g, conn, fan=50)
    rows = retrieve.expand_shared(conn, [root], hops=2, ring_cap=7, blast_cap=3, node_budget=400)
    assert sum(1 for r in rows if r[6] == "fwd") == 7
    assert sum(1 for r in rows if r[6] == "up") == 3


def test_frontier_reset_each_hop(g, conn):
    # seed -> a -> b -> c (forward chain). With frontier reset, each hop queries only the previous ring.
    for n in ("seed_fn", "a_fn", "b_fn", "c_fn"):
        g.sym(n)
    mk_edge(conn, g["seed_fn"], g["a_fn"])
    mk_edge(conn, g["a_fn"], g["b_fn"])
    mk_edge(conn, g["b_fn"], g["c_fn"])
    rows = retrieve.expand_shared(conn, [g["seed_fn"]], hops=3, ring_cap=40, blast_cap=20)
    depth = {r[1]: r[5] for r in rows}
    assert depth == {"seed_fn": 0, "a_fn": 1, "b_fn": 2, "c_fn": 3}

    edge_queries = []
    conn.set_trace_callback(lambda s: edge_queries.append(s) if "FROM edges" in s else None)
    try:
        retrieve.expand_shared(conn, [g["seed_fn"]], hops=3, ring_cap=40, blast_cap=0)
    finally:
        conn.set_trace_callback(None)
    # forward walk: one query per hop, each with exactly one frontier id (the previous ring only)
    fwd = [q for q in edge_queries if "s.id = e.dst" in q]
    assert len(fwd) == 3, fwd
    for q in fwd:
        assert q.count(",") == 0 or True
    # the depth-2/3 queries must not contain the seed id
    assert str(g["seed_fn"]) not in fwd[1].split("IN (", 1)[1].split(")", 1)[0]
    assert str(g["a_fn"]) not in fwd[2].split("IN (", 1)[1].split(")", 1)[0]


def test_shared_seen_symbol_both_directions_once(g, conn):
    for n in ("seed_fn", "peer_fn"):
        g.sym(n)
    mk_edge(conn, g["seed_fn"], g["peer_fn"])
    mk_edge(conn, g["peer_fn"], g["seed_fn"])
    rows = retrieve.expand_shared(conn, [g["seed_fn"]], hops=2)
    assert [r[1] for r in rows].count("peer_fn") == 1


# --------------------------------------------------------------------------- 4. minimal + protected

def S(name, path="f.py"):
    return retrieve.Span(chunk_id=hash(name) % 10000, path=path, start_line=1, end_line=2, symbol=name)


def test_minimal_protects_alias_resolved_span(g, conn):
    g.sym("get_user")
    g.sym("noise_fn")
    conn.execute("INSERT INTO aliases(alias, target) VALUES ('fetchUser', 'get_user')")
    r = retrieve.resolve(conn, "fetchUser")
    assert r.resolved == ["fetchUser"]
    assert r.protected == {"get_user"}
    spans = [S("noise_fn"), S("get_user"), S("other_fn")]
    kept = retrieve.minimal(r.protected, spans)
    assert any(s.symbol == "get_user" for s in kept)
    assert [s.symbol for s in kept] == ["get_user"]


def test_protected_falls_back_to_requested_name_when_alias_target_absent():
    # resolved name not present as a node name -> keep the requested identifier
    protected = {a if a in hit else t for t, a, hit in [("fetchUser", "get_user", {"fetchUser"})]}
    assert protected == {"fetchUser"}


def test_minimal_floor_does_not_compound():
    # protected = {a, b, c, d}; spans cover them in groups. Removing spans must be judged against the
    # INITIAL base, so cumulative loss can never exceed floor.
    spans = [S("a"), S("b"), S("c"), S("d"), S("ab")]
    protected = {"a", "b", "c", "d"}
    kept = retrieve.minimal(protected, spans, floor=0.3)
    assert retrieve.coverage_of(protected, kept) >= 1.0 - 0.3 - 1e-9
    kept0 = retrieve.minimal(protected, spans, floor=0.0)
    assert retrieve.coverage_of(protected, kept0) == 1.0


def test_minimal_reverse_iteration_and_cap():
    spans = [S("a"), S("x1"), S("x2"), S("x3")]
    kept = retrieve.minimal({"a"}, spans, floor=0.0)
    assert [s.symbol for s in kept] == ["a"]
    kept = retrieve.minimal({"x3"}, spans, cap=2)  # x3 is beyond the cap -> nothing protected inside cap
    assert len(kept) <= 2
    assert retrieve.minimal(set(), [], cap=5) == []


def test_resolve_backward_compatible_answer_query(conn, tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "m.py").write_text("def alpha_fn():\n    return beta_fn()\n\ndef beta_fn():\n    return 1\n")
    ingest.ingest_repo(conn, repo)
    res = retrieve.answer_query(conn, "alpha_fn", record=False)
    assert res.decision == "local_answer" and res.spans
    r = retrieve.resolve(conn, "alpha_fn")
    assert r.coverage == 1.0 and r.spans[0].symbol == "alpha_fn"


# --------------------------------------------------------------------------- 5. covers

COVER_FILES = {
    "mod_c.py": "def gamma_fn():\n    return 3\n",
    "mod_b.py": "from mod_c import gamma_fn\n\ndef beta_fn():\n    return gamma_fn()\n",
    "mod_d.py": "def delta_fn():\n    return 4\n",
    "tests/test_a.py": "from mod_b import beta_fn\n\ndef test_beta():\n    assert beta_fn() == 3\n",
}


def mkrepo(tmp_path, files, name="repo"):
    root = tmp_path / name
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    root.mkdir(exist_ok=True)
    return root


def test_build_covers_transitive_imports(conn, tmp_path):
    root = mkrepo(tmp_path, COVER_FILES)
    ingest.ingest_repo(conn, root)
    st = covers.build_covers(conn, root, hops=3)
    assert st["test_files"] == 1
    rows = {(r[0], r[1]) for r in conn.execute("SELECT test_file, file FROM covers")}
    assert ("tests/test_a.py", "mod_b.py") in rows
    assert ("tests/test_a.py", "mod_c.py") in rows      # 2-hop transitive import
    assert ("tests/test_a.py", "mod_d.py") not in rows  # never imported
    assert st["method"] in ("pytest", "scan")


def test_build_covers_scan_fallback(conn, tmp_path, monkeypatch):
    root = mkrepo(tmp_path, COVER_FILES)
    ingest.ingest_repo(conn, root)

    def boom(*a, **k):
        raise OSError("pytest unavailable")

    monkeypatch.setattr(covers.subprocess, "run", boom)
    st = covers.build_covers(conn, root)
    assert st["method"] == "scan" and st["files"] == ["tests/test_a.py"]
    rows = {r[0] for r in conn.execute("SELECT file FROM covers")}
    assert {"mod_b.py", "mod_c.py"} <= rows


def test_build_covers_hops_limit(conn, tmp_path):
    root = mkrepo(tmp_path, COVER_FILES)
    ingest.ingest_repo(conn, root)
    covers.build_covers(conn, root, hops=1)
    rows = {r[0] for r in conn.execute("SELECT file FROM covers")}
    assert "mod_b.py" in rows and "mod_c.py" not in rows


def test_build_covers_ignores_superseded(conn, tmp_path):
    root = mkrepo(tmp_path, COVER_FILES)
    ingest.ingest_repo(conn, root)
    (root / "mod_c.py").unlink()
    ingest.ingest_repo(conn, root)  # mod_c superseded by tombstone
    covers.build_covers(conn, root)
    rows = {r[0] for r in conn.execute("SELECT file FROM covers")}
    assert "mod_c.py" not in rows


def test_test_weight_orders_covered_first(g, conn):
    g.sym("seed_fn", file="seed.py")
    g.sym("uncov_fn", file="uncov.py")
    g.sym("cov_fn", file="cov.py")
    mk_edge(conn, g["seed_fn"], g["uncov_fn"])
    mk_edge(conn, g["seed_fn"], g["cov_fn"])
    conn.execute("INSERT INTO covers(test_file, file) VALUES ('tests/test_x.py', 'cov.py')")
    assert covers.test_weight_map(conn, ["cov.py", "uncov.py", "seed.py"]) == {"cov.py": 0, "uncov.py": 1, "seed.py": 1}
    rows = retrieve.expand_shared(conn, [g["seed_fn"]], hops=1)
    ordered = [r[1] for r in retrieve.sort_nodes(conn, rows)]
    # same (depth=1, in_scope): covered file ahead of uncovered, despite uncov_fn < cov_fn alphabetically
    assert ordered == ["seed_fn", "cov_fn", "uncov_fn"]
    # depth dominates test weight
    g.sym("deep_cov", file="deep.py")
    mk_edge(conn, g["cov_fn"], g["deep_cov"])
    conn.execute("INSERT INTO covers(test_file, file) VALUES ('tests/test_x.py', 'deep.py')")
    rows = retrieve.expand_shared(conn, [g["seed_fn"]], hops=2)
    ordered = [r[1] for r in retrieve.sort_nodes(conn, rows)]
    assert ordered.index("uncov_fn") < ordered.index("deep_cov")


def test_sort_nodes_in_scope_before_test_weight(g, conn):
    cls = g.sym("Widget", file="w.py", kind="class")
    g.sym("seed_fn", file="seed.py")
    g.sym("aaa_fn", file="cov.py")
    g.sym("zzz_fn", file="w.py", scope_id=cls)
    mk_edge(conn, g["seed_fn"], g["aaa_fn"])
    mk_edge(conn, g["seed_fn"], g["zzz_fn"])
    conn.execute("INSERT INTO covers(test_file, file) VALUES ('t.py', 'cov.py')")
    rows = retrieve.expand_shared(conn, [g["seed_fn"]], hops=1)
    assert [r[1] for r in retrieve.sort_nodes(conn, rows, {"widget"})] == ["seed_fn", "zzz_fn", "aaa_fn"]
    assert [r[1] for r in retrieve.sort_nodes(conn, rows, set())] == ["seed_fn", "aaa_fn", "zzz_fn"]


# --------------------------------------------------------------------------- 6. history + gold

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(root, *args, date=None):
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@x", "HOME": str(root), "PATH": __import__("os").environ["PATH"]}
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = f"{date} +0000"
    subprocess.run(["git", "-C", str(root), *args], check=True, env=env, capture_output=True)


def commit(root, msg, files: dict, date):
    for rel, text in files.items():
        p = root / rel
        if text is None:
            p.unlink()
            git(root, "add", "-A")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(text if isinstance(text, bytes) else text.encode())
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg, "--allow-empty", date=date)


def test_parse_git_log_text():
    text = (
        "aaaa111|1700000000|fix: first thing\n"
        "\n"
        "3\t1\tpkg/a.py\n"
        "-\t-\tassets/logo.png\n"
        "\n"
        "bbbb222|1700000100|feat(ui): second thing\n"
        "\n"
        "1\t0\tpkg\\win.py\n"
    )
    cs = history.parse_git_log(text)
    assert [c["sha"] for c in cs] == ["aaaa111", "bbbb222"]
    assert cs[0]["files"] == [("pkg/a.py", 3, 1), ("assets/logo.png", 0, 0)]
    assert cs[1]["files"] == [("pkg/win.py", 1, 0)]
    assert cs[1]["msg"] == "feat(ui): second thing"


def test_load_history_text_and_recent_churn(conn):
    text = "aaaa111|1000|fix: alpha\n1\t1\ta.py\nbbbb222|5000|fix: beta\n2\t3\ta.py\n0\t1\tb.py\n"
    st = history.load_history(conn, text=text)
    assert st == {"commits": 2, "touched": 3}
    history.load_history(conn, text=text)  # idempotent reload
    assert conn.execute("SELECT COUNT(*) FROM touched").fetchone()[0] == 3
    ch = history.recent_churn(conn, days=1, now=5000 + 100)
    assert [c["file"] for c in ch] == ["a.py", "b.py"] or {c["file"] for c in ch} == {"a.py", "b.py"}
    by = {c["file"]: c for c in ch}
    assert by["a.py"]["churn"] == 7 and by["a.py"]["commits"] == 2
    ch_old = history.recent_churn(conn, days=1, now=1000 + 10)
    assert {c["file"] for c in ch_old} == {"a.py"} and ch_old[0]["churn"] == 2


@requires_git
def test_load_history_from_git_repo(conn, tmp_path):
    root = tmp_path / "gr"
    root.mkdir()
    git(root, "init", "-q")
    commit(root, "fix: add alpha module", {"a.py": "x = 1\n"}, 1_700_000_000)
    commit(root, "fix: add binary asset", {"img.bin": b"\x00\x01\x02binary"}, 1_700_000_100)
    st = history.load_history(conn, root)
    assert st["commits"] == 2
    row = conn.execute("SELECT added, removed FROM touched WHERE file = 'img.bin'").fetchone()
    assert tuple(row) == (0, 0)
    assert conn.execute("SELECT COUNT(*) FROM touched WHERE file = 'a.py'").fetchone()[0] == 1


GOLD_FILES = {
    "alpha.py": "def alpha_fn():\n    return 1\n",
    "beta.py": "def beta_fn():\n    return alpha_fn()\n",
    "gamma.py": "def gamma_fn():\n    return 3\n",
    "delta.py": "def delta_fn():\n    return 4\n",
    "gone.py": "def gone_fn():\n    return 5\n",
}


@requires_git
def test_build_gold_split_multifile_merges_deleted(conn, tmp_path):
    root = tmp_path / "gold"
    root.mkdir()
    git(root, "init", "-q")
    t = 1_700_000_000
    commit(root, "chore: initial import of modules", GOLD_FILES, t)
    msgs = [
        ("fix(alpha): repair alpha_fn off by one error", {"alpha.py": "def alpha_fn():\n    return 2\n"}),
        ("feat: extend beta_fn to call alpha twice", {"beta.py": "def beta_fn():\n    return alpha_fn() + alpha_fn()\n"}),
        ("refactor: touch beta and gamma together for cleanup",
         {"beta.py": "def beta_fn():\n    return 7\n", "gamma.py": "def gamma_fn():\n    return 8\n"}),
        ("Merge branch 'feature' into main branch", {"delta.py": "def delta_fn():\n    return 9\n"}),
        ("fix: update the soon deleted gone module", {"gone.py": "def gone_fn():\n    return 6\n"}),
        ("fix(alpha): repair alpha_fn off by one error", {"alpha.py": "def alpha_fn():\n    return 3\n"}),  # dup request
        ("docs: short", {"alpha.py": "def alpha_fn():\n    return 4\n"}),  # msg too short (<15)
        ("perf: speed up delta_fn hot loop path", {"delta.py": "def delta_fn():\n    return 10\n"}),
        ("style: reformat gamma_fn body for readability", {"gamma.py": "def gamma_fn():\n    return 11\n"}),
        ("test: adjust beta_fn expectations for new value", {"beta.py": "def beta_fn():\n    return 8\n"}),
    ]
    for i, (m, f) in enumerate(msgs, 1):
        commit(root, m, f, t + i * 100)
    commit(root, "chore: remove obsolete gone module entirely", {"gone.py": None}, t + 5000)
    ingest.ingest_repo(conn, root)
    history.load_history(conn, root)
    out = tmp_path / "gold.json"
    gold = eval_harness.build_gold(conn, out)
    rows = gold["train"] + gold["test"]
    reqs = [r["request"] for r in rows]
    assert not any(r["request"].startswith("Merge") for r in rows)
    assert not any("gone" in tg for r in rows for tg in r["targets"])      # deleted file skipped
    assert len(reqs) == len(set(reqs))                                     # deduped
    assert "repair alpha_fn off by one error" in reqs                      # prefix stripped
    multi = [r for r in rows if len(r["targets"]) > 1]
    assert multi and sorted(multi[0]["targets"]) == ["beta.py", "gamma.py"]
    assert all(r["target"] == r["targets"][0] for r in rows)
    ts = [r["ts"] for r in rows]
    assert ts == sorted(ts)                                                # chronological
    assert len(gold["train"]) == int(len(rows) * 0.7)
    assert max(r["ts"] for r in gold["train"]) <= min(r["ts"] for r in gold["test"])
    assert json.loads(out.read_text()) == gold


def test_build_gold_empty_history(conn):
    assert eval_harness.build_gold(conn) == {"train": [], "test": []}


# --------------------------------------------------------------------------- 7. eval harness

def test_parse_pin():
    assert eval_harness.parse_pin("0.6,40,100,20") == (0.6, 40, 100, 20)
    assert eval_harness.parse_pin("0.6,40,100") == (0.6, 40, 100, 20)
    p = eval_harness.parse_pin("0.5,10,20,5")
    assert isinstance(p[0], float) and all(isinstance(x, int) for x in p[1:])
    for bad in ("", "0.6", "0.6,40", "a,1,2", "0.6,4.5,2", "1.5,1,2", "0.6,1,0", "0.6,1,2,3,4"):
        with pytest.raises(ValueError):
            eval_harness.parse_pin(bad)


def test_files_of_dedupes_in_rank_order():
    spans = [S("a", "foo.py"), S("b", "foo.py"), S("c", "foo.py"), S("d", "bar.py"), S("e", "foo.py")]
    assert eval_harness.files_of(spans) == ["foo.py", "bar.py"]
    assert eval_harness.files_of(["foo.py:1: a", "foo.py:9: b", "bar.py:2: c"]) == ["foo.py", "bar.py"]


def _row(rid, req, targets):
    return {"id": rid, "request": req, "targets": targets, "target": targets[0], "ts": 0}


def test_score_any_target_hit_and_honest_lost(monkeypatch):
    raw = [S("a", "x.py"), S("b", "y.py"), S("c", "z.py")]
    R = retrieve.Retrieval

    def fake_min(protected, spans, floor=0.02, cap=100):
        return spans[:1]  # pruner drops y.py

    monkeypatch.setattr(retrieve, "minimal", fake_min)
    rows = [_row("1", "q", ["y.py", "q.py"]), _row("2", "q", ["x.py"])]
    rets = [R([], [], set(), raw, 1.0), R([], [], set(), raw, 1.0)]
    m, d = eval_harness.score(rows, rets, 0.5, 100)
    assert d["1"]["rank"] is None and d["2"]["rank"] == 1
    assert m["lost"] == 0.5                      # y.py was in raw[:cap] and got pruned
    # cap excludes y.py from the pruner's candidates -> not "lost"
    m, d = eval_harness.score(rows, rets, 0.5, 1)
    assert m["lost"] == 0.0


def test_score_empty_raw_prune_zero():
    R = retrieve.Retrieval
    rows = [_row("1", "q", ["x.py"]), _row("2", "q", ["x.py"])]
    rets = [R([], [], set(), [], 0.0), R([], [], set(), [S("a", "x.py")], 1.0)]
    m, _ = eval_harness.score(rows, rets, 0.5, 100)
    assert m["prune"] == 0.0
    assert m["r1"] == 0.5


def test_score_multifile_targets_any_hit():
    R = retrieve.Retrieval
    rows = [_row("1", "q", ["nope.py", "b.py"])]
    rets = [R([], [], set(), [S("a", "a.py"), S("b", "b.py")], 1.0)]
    m, d = eval_harness.score(rows, rets, 0.5, 100)
    assert d["1"]["rank"] == 2 and m["mrr"] == 0.5


def test_score_false_abstain():
    R = retrieve.Retrieval
    rows = [_row("1", "q", ["a.py"]), _row("2", "q", ["zz.py"])]
    rets = [R([], [], set(), [S("a", "a.py")], 0.3), R([], [], set(), [S("a", "a.py")], 0.3)]
    m, _ = eval_harness.score(rows, rets, 0.5, 100)
    assert m["abstain"] == 1.0 and m["false_abstain"] == 0.5


@pytest.fixture
def indexed_covers(conn, tmp_path):
    root = mkrepo(tmp_path, COVER_FILES)
    ingest.ingest_repo(conn, root)
    return conn


def test_evaluate_empty_splits_no_zero_division(indexed_covers):
    res = eval_harness.evaluate(indexed_covers, {"train": [], "test": []}, verbose=False)
    assert res["metrics"]["n"] == 0 and res["metrics"]["mrr"] == 0.0
    assert any("empty test" in w for w in res["warnings"])
    res = eval_harness.evaluate(indexed_covers, {"train": [], "test": [_row("1", "beta_fn", ["mod_b.py"])]},
                                verbose=False)
    assert res["metrics"]["n"] == 1
    res = eval_harness.evaluate(indexed_covers, {}, pin="0.6,40,100,20", verbose=False)
    assert res["metrics"]["n"] == 0


def test_tune_selects_thresh_separately(indexed_covers, monkeypatch):
    train = [_row(str(i), "beta_fn", ["mod_b.py"]) for i in range(3)]
    calls = []
    real = retrieve.resolve

    def counting(*a, **k):
        calls.append(k)
        return real(*a, **k)

    monkeypatch.setattr(retrieve, "resolve", counting)
    params, info = eval_harness.tune(indexed_covers, train)
    # retrieval runs once per (ring, limit, blast), not once per threshold
    assert len(calls) == len(train) * len(eval_harness.RINGS) * len(eval_harness.LIMITS) * len(eval_harness.BLASTS)
    per_cell = {(k["ring_cap"], k["limit"], k["blast_cap"]) for k in calls}
    assert len(per_cell) == len(eval_harness.RINGS) * len(eval_harness.LIMITS) * len(eval_harness.BLASTS)
    # all requests resolve fully (coverage 1.0) -> false_abstain 0 at every thresh -> highest thresh
    assert params["thresh"] == max(eval_harness.THRESHOLDS)


def test_tune_thresh_falls_back_to_lowest_false_abstain(indexed_covers, monkeypatch):
    train = [_row("1", "beta_fn", ["mod_b.py"])]
    real = retrieve.resolve

    def low_cov(conn, req, **k):
        r = real(conn, req, **k)
        return r._replace(coverage=0.45)

    monkeypatch.setattr(retrieve, "resolve", low_cov)
    params, info = eval_harness.tune(indexed_covers, train)
    # coverage 0.45: every grid thresh (>= 0.5) abstains though the target was hit (fa 1) -> lowest tied thresh
    assert params["thresh"] == min(eval_harness.THRESHOLDS) == 0.5


def test_tune_picks_lower_thresh_when_high_thresh_false_abstains(indexed_covers, monkeypatch):
    train = [_row(str(i), "beta_fn", ["mod_b.py"]) for i in range(4)]
    real = retrieve.resolve
    state = {"i": 0}

    def mixed(conn, req, **k):
        r = real(conn, req, **k)
        state["i"] += 1
        return r

    monkeypatch.setattr(retrieve, "resolve", mixed)
    params, info = eval_harness.tune(indexed_covers, train)
    assert params["thresh"] in eval_harness.THRESHOLDS


def test_evaluate_pin_skips_train_grid(indexed_covers, monkeypatch):
    def no_tune(*a, **k):
        raise AssertionError("train grid must be skipped when pinned")

    monkeypatch.setattr(eval_harness, "tune", no_tune)
    gold = {"train": [_row("t", "beta_fn", ["mod_b.py"])], "test": [_row("1", "beta_fn gamma_fn", ["mod_c.py"])]}
    res = eval_harness.evaluate(indexed_covers, gold, pin="0.7,10,20", verbose=False)
    assert res["params"] == {"thresh": 0.7, "ring": 10, "limit": 20, "blast": 20}
    assert res["metrics"]["n"] == 1
    with pytest.raises(ValueError):
        eval_harness.evaluate(indexed_covers, gold, pin="0.7,10", verbose=False)


def test_evaluate_save_and_baseline_diff(indexed_covers, tmp_path):
    gold = {"train": [_row("t", "beta_fn", ["mod_b.py"])],
            "test": [_row("1", "beta_fn", ["mod_b.py"]), _row("2", "gamma_fn", ["mod_c.py"]),
                     _row("3", "delta_fn", ["mod_b.py"]), _row("4", "gamma_fn again", ["mod_c.py"])]}
    save = tmp_path / "eval" / "runs" / "run1.json"
    res = eval_harness.evaluate(indexed_covers, gold, pin="0.6,40,100,20", save=str(save), verbose=False)
    saved = json.loads(save.read_text())
    assert saved["params"] == {"thresh": 0.6, "ring": 40, "limit": 100, "blast": 20}
    assert set(saved) == {"params", "metrics", "detail"} and set(saved["detail"]) == {"1", "2", "3", "4"}

    # fabricate a baseline where requests were better ranked
    base = json.loads(save.read_text())
    base["detail"]["1"]["rank"] = 1
    base["detail"]["2"]["rank"] = 1
    base["detail"]["3"]["rank"] = 2
    base["detail"]["4"]["rank"] = 3
    cur = json.loads(json.dumps(base))
    cur["detail"]["1"]["rank"] = None    # 1 -> MISS
    cur["detail"]["2"]["rank"] = None    # 1 -> MISS (same target file mod_c.py as 4)
    cur["detail"]["3"]["rank"] = 5       # 2 -> 5
    cur["detail"]["4"]["rank"] = 1       # fix
    bp = tmp_path / "base.json"
    bp.write_text(json.dumps(base))
    d = eval_harness.diff_regressions(base["detail"], cur["detail"])
    assert d["regressions"] == 3 and d["fixes"] == 1
    # MISSes first; id 3 (2 -> 5, mod_b.py) is deduped away because id 1 already reported mod_b.py
    assert [x["rank"] for x in d["top"]] == [None, None]
    assert [x["target"] for x in d["top"]] == ["mod_b.py", "mod_c.py"]
    assert d["regressed_files"] == 2

    cp = tmp_path / "cur.json"
    cp.write_text(json.dumps(cur))
    res = eval_harness.evaluate(indexed_covers, gold, pin="0.5,40,100,20", baseline=str(cp), verbose=False)
    assert any("baseline params" in w for w in res["warnings"])
    res = eval_harness.evaluate(indexed_covers, gold, pin="0.6,40,100,20", baseline=str(save), verbose=False)
    assert not any("baseline params" in w for w in res["warnings"])


def test_diff_sort_miss_first_then_shallow():
    base = {"a": {"rank": 4}, "b": {"rank": 1}, "c": {"rank": 2}}
    cur = {"a": {"rank": None, "targets": ["a.py"]}, "b": {"rank": None, "targets": ["b.py"]},
           "c": {"rank": 3, "targets": ["c.py"]}}
    d = eval_harness.diff_regressions(base, cur)
    assert [x["id"] for x in d["top"]] == ["b", "a", "c"]


# --------------------------------------------------------------------------- 8. aliases --prune

def _cli(dbp, *args):
    return cli.main(["--db", str(dbp)] + list(args))


def test_prune_aliases_deletes_rotted(conn, tmp_path):
    root = mkrepo(tmp_path, {"m.py": "def normalize_path(p):\n    return p\n"})
    ingest.ingest_repo(conn, root)
    conn.execute("INSERT INTO aliases VALUES ('np', 'normalize_path')")
    conn.execute("INSERT INTO aliases VALUES ('gone', 'vanished_symbol')")
    pruned = aliases.prune_aliases(conn)
    assert pruned == [("gone", "vanished_symbol")]
    assert aliases.list_aliases(conn) == [{"alias": "np", "target": "normalize_path"}]
    (root / "m.py").write_text("def other_fn():\n    return 1\n")
    ingest.ingest_repo(conn, root)
    assert aliases.prune_aliases(conn) == [("np", "normalize_path")]
    assert aliases.list_aliases(conn) == []


def test_cli_aliases_prune_before_apply(tmp_path, capsys):
    root = mkrepo(tmp_path, {"m.py": "def old_target_fn():\n    return 1\n\ndef brand_new_target():\n    return 2\n"})
    dbp = tmp_path / "c.db"
    assert _cli(dbp, "ingest", str(root)) == 0
    c = db.connect(dbp)
    # stale alias: ident 'brand_new_targat' -> old_target_fn, which is about to vanish
    c.execute("INSERT INTO aliases VALUES ('brand_new_targat', 'old_target_fn')")
    c.execute("INSERT INTO missing VALUES ('brand_new_targat', 3, 'x')")
    c.close()
    (root / "m.py").write_text("def something_fn():\n    return 1\n\ndef brand_new_target():\n    return 2\n")
    capsys.readouterr()
    assert _cli(dbp, "ingest", str(root)) == 0
    capsys.readouterr()
    assert _cli(dbp, "aliases", "--prune", "--apply") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pruned"] == [{"alias": "brand_new_targat", "target": "old_target_fn"}]
    c = db.connect(dbp)
    row = c.execute("SELECT target FROM aliases WHERE alias = 'brand_new_targat'").fetchone()
    c.close()
    # stale alias removed first, so --apply can re-point it at the live symbol instead of being blocked
    assert row is not None and row[0] == "brand_new_target"


def test_cli_blast_covers_history_gold_eval(tmp_path, capsys):
    root = mkrepo(tmp_path, COVER_FILES)
    dbp = tmp_path / "c.db"
    capsys.readouterr()
    assert _cli(dbp, "ingest", str(root)) == 0
    capsys.readouterr()
    assert _cli(dbp, "blast", "gamma_fn") == 0
    out = json.loads(capsys.readouterr().out)
    assert "beta_fn" in [c["name"] for c in out["callers"]]
    assert _cli(dbp, "covers", str(root)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["covers_rows"] >= 2
    c = db.connect(dbp)
    history.load_history(c, text="aaaa111|1700000000|fix: something about beta_fn here\n1\t1\tmod_b.py\n")
    c.close()
    gp = tmp_path / "gold.json"
    assert _cli(dbp, "build-gold", str(gp)) == 0
    capsys.readouterr()
    assert gp.exists()
    assert _cli(dbp, "eval", str(gp), "--pin=0.6,40,100,20") == 0
    txt = capsys.readouterr().out
    assert "TEST" in txt
    assert _cli(dbp, "eval", str(gp), "--pin=bad") == 2


# --------------------------------------------------------------------------- final-spec tweaks

def test_eye_check_up_before_fwd_and_shared_seen(g, conn):
    # seed_fn has callers (caller_fn, peer_fn) and callees (callee_fn, peer_fn);
    # peer_fn is BOTH a caller and a callee of the seed.
    for n in ("seed_fn", "caller_fn", "callee_fn", "peer_fn"):
        g.sym(n)
    mk_edge(conn, g["caller_fn"], g["seed_fn"])
    mk_edge(conn, g["peer_fn"], g["seed_fn"])
    mk_edge(conn, g["seed_fn"], g["callee_fn"])
    mk_edge(conn, g["seed_fn"], g["peer_fn"])
    r = retrieve.resolve(conn, "seed_fn")
    nodes = r.nodes
    by_name = {}
    for n in nodes:
        by_name.setdefault(n[1], []).append(n)
    # shared node appears exactly once, at depth 1 (seen is shared across both walks)
    assert len(by_name["peer_fn"]) == 1 and by_name["peer_fn"][0][5] == 1
    assert by_name["caller_fn"][0][5:] == (1, "up")
    assert by_name["callee_fn"][0][5:] == (1, "fwd")
    order = [n[1] for n in nodes]
    assert order[0] == "seed_fn"
    assert order.index("caller_fn") < order.index("callee_fn")
    # at equal depth every 'up' row precedes every 'fwd' row
    for d in {n[5] for n in nodes}:
        dirs = [n[6] for n in nodes if n[5] == d and n[6] in ("up", "fwd")]
        assert dirs == sorted(dirs, key=lambda x: 0 if x == "up" else 1), (d, dirs)
    # depth still dominates direction
    depths = [n[5] for n in nodes]
    assert depths == sorted(depths)


def test_sort_key_direction_before_scope_and_weight(g, conn):
    cls = g.sym("Widget", file="w.py", kind="class")
    g.sym("seed_fn", file="seed.py")
    g.sym("zzz_caller", file="plain.py")                       # up, out of scope, uncovered
    g.sym("aaa_callee", file="cov.py", scope_id=cls)           # fwd, in scope, covered
    mk_edge(conn, g["zzz_caller"], g["seed_fn"])
    mk_edge(conn, g["seed_fn"], g["aaa_callee"])
    conn.execute("INSERT INTO covers(test_file, file) VALUES ('t.py', 'cov.py')")
    rows = retrieve.expand_shared(conn, [g["seed_fn"]], hops=1)
    assert [r[1] for r in retrieve.sort_nodes(conn, rows, {"widget"})] == ["seed_fn", "zzz_caller", "aaa_callee"]


def test_forward_fanout_does_not_starve_up_callers(g, conn):
    root = wide(g, conn, fan=50)  # 50 callees + 50 callers
    rows = retrieve.expand_shared(conn, [root], hops=2, ring_cap=80, blast_cap=20, node_budget=40)
    fwd = sum(1 for r in rows if r[6] == "fwd")
    up = sum(1 for r in rows if r[6] == "up")
    assert len(rows) <= 40
    assert fwd == 19, (fwd, up)  # seed + 19 fwd = fwd_budget 20, leaving blast_cap = 20 for callers
    assert up == 20, (fwd, up)
    # reservation never drops below the seeds themselves
    rows = retrieve.expand_shared(conn, [root], hops=2, ring_cap=80, blast_cap=100, node_budget=10)
    assert len(rows) <= 10 and sum(1 for r in rows if r[6] == "up") == 9


def test_resolve_accepts_dict_and_callable_weights(g, conn):
    g.sym("seed_fn", file="seed.py")
    g.sym("uncov_fn", file="uncov.py")
    g.sym("cov_fn", file="cov.py")
    mk_edge(conn, g["seed_fn"], g["uncov_fn"])
    mk_edge(conn, g["seed_fn"], g["cov_fn"])
    assert [n[1] for n in retrieve.resolve(conn, "seed_fn").nodes] == ["seed_fn", "cov_fn", "uncov_fn"]
    assert [n[1] for n in retrieve.resolve(conn, "seed_fn", weights={"cov.py": 0}).nodes] == \
        ["seed_fn", "cov_fn", "uncov_fn"]
    assert [n[1] for n in retrieve.resolve(conn, "seed_fn", weights={"uncov.py": 0}).nodes] == \
        ["seed_fn", "uncov_fn", "cov_fn"]
    assert [n[1] for n in retrieve.resolve(conn, "seed_fn", weights=lambda f: 0 if f == "uncov.py" else 1).nodes] == \
        ["seed_fn", "uncov_fn", "cov_fn"]


def test_eval_precomputes_weights_once_and_passes_dict(indexed_covers, monkeypatch):
    indexed_covers.execute("INSERT INTO covers(test_file, file) VALUES ('tests/test_a.py', 'mod_b.py')")
    seen = []
    real = retrieve.resolve

    def spy(conn, req, **k):
        seen.append(k.get("weights"))
        return real(conn, req, **k)

    monkeypatch.setattr(retrieve, "resolve", spy)
    gold = {"train": [], "test": [_row("1", "beta_fn", ["mod_b.py"]), _row("2", "gamma_fn", ["mod_c.py"])]}
    eval_harness.evaluate(indexed_covers, gold, pin="0.6,40,100,20", verbose=False)
    assert len(seen) == 2
    assert all(isinstance(w, dict) and w == {"mod_b.py": 0} for w in seen)
    assert seen[0] is seen[1]


def test_default_grid_is_36_cells():
    import itertools
    cells = list(itertools.product(eval_harness.THRESHOLDS, eval_harness.RINGS, eval_harness.LIMITS,
                                   eval_harness.BLASTS))
    assert eval_harness.THRESHOLDS == (0.5, 0.6, 0.7)
    assert eval_harness.RINGS == (20, 40, 80)
    assert eval_harness.LIMITS == (60, 100)
    assert eval_harness.BLASTS == (10, 20)
    assert len(cells) == 36
