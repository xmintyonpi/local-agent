"""Git history -> commits / touched tables (input for the frozen eval set and churn stats)."""
from __future__ import annotations

import re
import sqlite3
import subprocess
import time
from pathlib import Path, PurePosixPath

GIT_LOG_ARGS = ["log", "--numstat", "--no-renames", "--pretty=format:%H|%ct|%s"]
_HEADER = re.compile(r"^([0-9a-fA-F]{7,64})\|(\d+)\|(.*)$")
_NUMSTAT = re.compile(r"^(\d+|-)\t(\d+|-)\t(.+)$")


def normalize_git_path(p: str) -> str:
    """Git paths -> repo-relative POSIX (handles backslashes, ./ prefixes, quoted paths)."""
    p = p.strip()
    if len(p) >= 2 and p[0] == '"' and p[-1] == '"':
        p = p[1:-1]
        try:
            p = p.encode("latin-1", "backslashreplace").decode("unicode_escape")
        except UnicodeDecodeError:
            pass
    p = p.replace("\\", "/")
    # rename syntax "a/{old => new}/b" or "old => new" (only if --no-renames is not honoured)
    m = re.match(r"^(.*)\{(.*) => (.*)\}(.*)$", p)
    if m:
        p = (m.group(1) + m.group(3) + m.group(4)).replace("//", "/")
    elif " => " in p:
        p = p.split(" => ", 1)[1]
    while p.startswith("./"):
        p = p[2:]
    return str(PurePosixPath(p)) if p else p


def parse_git_log(text: str) -> list[dict]:
    """Parse `git log --numstat --pretty=format:%H|%ct|%s` output.

    Returns [{"sha", "ts", "msg", "files": [(file, added, removed), ...]}, ...] in log order.
    Binary files report '-' / '-' in numstat and are stored as 0 / 0.
    """
    commits: list[dict] = []
    cur: dict | None = None
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        m = _HEADER.match(line)
        if m:
            cur = {"sha": m.group(1), "ts": int(m.group(2)), "msg": m.group(3).strip(), "files": []}
            commits.append(cur)
            continue
        if cur is None:
            continue
        n = _NUMSTAT.match(line)
        if not n:
            continue
        added = 0 if n.group(1) == "-" else int(n.group(1))
        removed = 0 if n.group(2) == "-" else int(n.group(2))
        f = normalize_git_path(n.group(3))
        if f:
            cur["files"].append((f, added, removed))
    return commits


def git_log_text(root: str | Path, max_count: int | None = None) -> str:
    args = ["git", "-C", str(root)] + GIT_LOG_ARGS
    if max_count:
        args.append(f"--max-count={int(max_count)}")
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"git log failed in {root}: {proc.stderr.strip() or proc.returncode}")
    return proc.stdout


def load_history(conn: sqlite3.Connection, root: str | Path | None = None, *, text: str | None = None,
                 max_count: int | None = None) -> dict:
    """Load git history into commits/touched in ONE BEGIN IMMEDIATE transaction.

    Pass `text` (raw git log output) for tests; otherwise runs git in `root`.
    """
    if text is None:
        if root is None:
            raise ValueError("load_history needs root or text")
        text = git_log_text(root, max_count)
    commits = parse_git_log(text)
    n_touched = 0
    conn.execute("BEGIN IMMEDIATE")
    try:
        for c in commits:
            conn.execute(
                "INSERT INTO commits(sha, ts, msg) VALUES (?, ?, ?)"
                " ON CONFLICT(sha) DO UPDATE SET ts = excluded.ts, msg = excluded.msg",
                (c["sha"], c["ts"], c["msg"]),
            )
            conn.execute("DELETE FROM touched WHERE sha = ?", (c["sha"],))
            merged: dict[str, tuple[int, int]] = {}
            for f, a, r in c["files"]:
                pa, pr = merged.get(f, (0, 0))
                merged[f] = (pa + a, pr + r)
            for f, (a, r) in merged.items():
                conn.execute("INSERT INTO touched(sha, file, added, removed) VALUES (?, ?, ?, ?)",
                             (c["sha"], f, a, r))
                n_touched += 1
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return {"commits": len(commits), "touched": n_touched}


def recent_churn(conn: sqlite3.Connection, days: int = 30, *, now: int | None = None) -> list[dict]:
    """Per-file churn (added + removed) and commit count over the last `days` days."""
    now = int(time.time()) if now is None else int(now)
    since = now - int(days) * 86400
    return [dict(r) for r in conn.execute(
        "SELECT t.file, SUM(t.added + t.removed) AS churn, COUNT(*) AS commits,"
        " SUM(t.added) AS added, SUM(t.removed) AS removed"
        " FROM touched t JOIN commits c ON c.sha = t.sha WHERE c.ts >= ? AND c.ts <= ?"
        " GROUP BY t.file ORDER BY churn DESC, commits DESC, t.file",
        (since, now),
    )]
