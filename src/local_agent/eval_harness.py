"""Frozen git-history eval set (build_gold) + retrieval evaluation (evaluate).

Gold rows are commit messages ("requests") labelled with the files the commit touched ("targets").
Split is chronological 70% train / 30% test. Hyperparameters are tuned on train only; the numbers
reported (and saved / diffed) come from test only.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

from . import retrieve

PREFIX = re.compile(
    r"^(fix|feat|feature|chore|refactor|perf|docs|doc|test|tests|build|ci|style|revert)(\([^)]*\))?!?:\s*", re.I
)
GOLD_EXTS = (".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".lisp", ".lsp", ".cl", ".c", ".h")
# Default grid: 3 x 3 x 2 x 2 = 36 cells.
THRESHOLDS = (0.5, 0.6, 0.7)
RINGS = (20, 40, 80)
LIMITS = (60, 100)
BLASTS = (10, 20)
DEFAULT_PARAMS = {"thresh": 0.6, "ring": 40, "limit": 100, "blast": 20}
FALSE_ABSTAIN_MAX = 0.15


# --------------------------------------------------------------------------- gold

def normalize_request(msg: str) -> str:
    return re.sub(r"\s+", " ", PREFIX.sub("", msg).strip().rstrip(".")).strip()


def build_gold(conn: sqlite3.Connection, out_path: str | Path | None = None, max_rows: int = 300) -> dict:
    active = {r[0] for r in conn.execute("SELECT path FROM sources WHERE superseded_by IS NULL")}
    commits = conn.execute(
        "SELECT c.sha, c.ts, c.msg FROM commits c"
        " WHERE length(c.msg) BETWEEN 15 AND 120 AND c.msg NOT LIKE 'Merge %'"
        " ORDER BY c.ts ASC, c.sha ASC"
    ).fetchall()
    out: list[dict] = []
    seen: set[str] = set()
    for c in commits:
        files = [r[0] for r in conn.execute("SELECT file FROM touched WHERE sha = ? ORDER BY file", (c["sha"],))]
        if not (1 <= len(files) <= 3):
            continue
        targets = [f for f in files if f in active and f.endswith(GOLD_EXTS)]
        if not targets:
            continue
        req = normalize_request(c["msg"])
        if len(req) < 12:
            continue
        h = hashlib.sha1(req.lower().encode("utf-8")).hexdigest()[:12]
        if h in seen:
            continue
        seen.add(h)
        out.append({"id": h, "sha": c["sha"], "request": req, "targets": targets, "target": targets[0],
                    "ts": c["ts"]})
    out.sort(key=lambda r: (r["ts"], r["sha"]))
    if max_rows and len(out) > int(max_rows):
        out = out[-int(max_rows):]  # keep the most recent, still chronological
    cut = int(len(out) * 0.7)
    gold = {"train": out[:cut], "test": out[cut:]}
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(gold, indent=1), encoding="utf-8")
    return gold


# --------------------------------------------------------------------------- params

def parse_pin(s: str) -> tuple[float, int, int, int]:
    """'thresh,ring,limit[,blast]' -> (float, int, int, int). 3-field form defaults blast=20."""
    parts = [p.strip() for p in str(s).split(",")]
    if len(parts) not in (3, 4) or any(p == "" for p in parts):
        raise ValueError(f"--pin needs thresh,ring,limit[,blast]; got {s!r}")
    try:
        thresh = float(parts[0])
        ring, limit = int(parts[1]), int(parts[2])
        blast = int(parts[3]) if len(parts) == 4 else DEFAULT_PARAMS["blast"]
    except ValueError:
        raise ValueError(f"--pin values must be thresh(float),ring(int),limit(int)[,blast(int)]; got {s!r}") from None
    if not 0.0 <= thresh <= 1.0:
        raise ValueError(f"--pin thresh must be within [0, 1]; got {thresh}")
    if ring < 0 or limit < 1 or blast < 0:
        raise ValueError(f"--pin needs ring >= 0, limit >= 1, blast >= 0; got {s!r}")
    return thresh, ring, limit, blast


def _params(t) -> dict:
    return {"thresh": float(t[0]), "ring": int(t[1]), "limit": int(t[2]), "blast": int(t[3])}


# --------------------------------------------------------------------------- scoring

def files_of(spans) -> list[str]:
    """File paths of spans in rank order, de-duplicated (several spans of one file count once)."""
    out = []
    for s in spans:
        if isinstance(s, retrieve.Span):
            out.append(s.path)
        elif isinstance(s, dict):
            out.append(s.get("path") or s.get("file"))
        elif isinstance(s, str):
            out.append(s.split(":", 1)[0])
    return list(dict.fromkeys(p for p in out if p))


def targets_of(row: dict) -> list[str]:
    t = row.get("targets")
    if t:
        return list(t)
    return [row["target"]] if row.get("target") else []


def _rank(fs: list[str], targets: list[str]) -> int | None:
    ranks = [fs.index(t) + 1 for t in targets if t in fs]
    return min(ranks) if ranks else None


def covered_weights(conn: sqlite3.Connection) -> dict:
    """{file: 0} for every file some test covers; resolve() treats missing files as weight 1."""
    return {f: 0 for (f,) in conn.execute("SELECT DISTINCT file FROM covers")}


def retrieve_cached(conn, rows, ring: int, limit: int, blast: int, cache: dict, weights=None) -> list:
    key = (int(ring), int(limit), int(blast))
    out = []
    for row in rows:
        ck = (key, row["id"])
        if ck not in cache:
            cache[ck] = retrieve.resolve(conn, row["request"], limit=int(limit), ring_cap=int(ring),
                                         blast_cap=int(blast), weights=weights)
        out.append(cache[ck])
    return out


def score(rows, retrievals, thresh: float, cap: int) -> tuple[dict, dict]:
    cap = int(cap)
    m = dict(n=len(rows), r1=0, r5=0, r10=0, mrr=0.0, abstain=0, false_abstain=0, prune=0.0, lost=0)
    detail: dict = {}
    for row, r in zip(rows, retrievals):
        raw = list(r.spans)
        if raw:
            shipped = retrieve.minimal(r.protected, raw, cap=cap)
            m["prune"] += 1 - len(shipped) / len(raw)
        else:
            shipped = raw  # nothing retrieved -> nothing pruned; never score prune = 1.0
        targets = targets_of(row)
        fs = files_of(shipped)
        rank = _rank(fs, targets)
        raw_files = files_of(raw[:cap])  # honest lost: only what the pruner could have kept
        if any(t in raw_files for t in targets) and rank is None:
            m["lost"] += 1
        if rank:
            m["r1"] += rank == 1
            m["r5"] += rank <= 5
            m["r10"] += rank <= 10
            m["mrr"] += 1 / rank
        abstained = r.coverage < thresh
        if abstained:
            m["abstain"] += 1
            if rank:
                m["false_abstain"] += 1
        detail[row["id"]] = {"rank": rank, "cov": round(r.coverage, 3), "raw": len(raw),
                             "shipped": len(shipped), "abstained": abstained,
                             "targets": targets, "request": row["request"]}
    n = m["n"]
    if n:
        for k in ("r1", "r5", "r10", "mrr", "abstain", "false_abstain", "prune", "lost"):
            m[k] = m[k] / n
    return m, detail


EMPTY_METRICS = dict(n=0, r1=0.0, r5=0.0, r10=0.0, mrr=0.0, abstain=0.0, false_abstain=0.0, prune=0.0, lost=0.0)


# --------------------------------------------------------------------------- tuning

def tune(conn, train, cache: dict | None = None, grid=None, weights=None) -> tuple[dict, dict]:
    """Pick (ring, limit, blast) by train MRR, then thresh separately: highest thresh keeping
    false_abstain <= FALSE_ABSTAIN_MAX, else the thresh with the lowest false_abstain."""
    cache = {} if cache is None else cache
    rings, limits, blasts, threshs = grid or (RINGS, LIMITS, BLASTS, THRESHOLDS)
    if not train:
        return dict(DEFAULT_PARAMS), {"note": "empty train split: defaults used"}
    best = None
    for ring in rings:
        for lim in limits:
            for blast in blasts:
                rets = retrieve_cached(conn, train, ring, lim, blast, cache, weights)
                m, _ = score(train, rets, 0.0, lim)  # MRR is threshold-independent
                cand = (m["mrr"], m["r5"], -ring, -lim, -blast)
                if best is None or cand > best[0]:
                    best = (cand, ring, lim, blast)
    _, ring, lim, blast = best
    rets = retrieve_cached(conn, train, ring, lim, blast, cache, weights)
    per_thresh = []
    for th in threshs:
        m, _ = score(train, rets, th, lim)
        per_thresh.append((th, m["false_abstain"]))
    ok = [th for th, fa in per_thresh if fa <= FALSE_ABSTAIN_MAX]
    if ok:
        thresh = max(ok)
    else:
        lo = min(fa for _, fa in per_thresh)
        thresh = min(th for th, fa in per_thresh if fa == lo)
    info = {"train_mrr": best[0][0], "false_abstain_by_thresh": {str(t): fa for t, fa in per_thresh}}
    return {"thresh": float(thresh), "ring": int(ring), "limit": int(lim), "blast": int(blast)}, info


# --------------------------------------------------------------------------- diff

def diff_regressions(base_detail: dict, cur_detail: dict, top: int = 20) -> dict:
    reg, fix = [], []
    for i, c in cur_detail.items():
        b = base_detail.get(i)
        if not b:
            continue
        br, cr = b.get("rank"), c.get("rank")
        tgt = (c.get("targets") or [""])[0]
        item = (br, cr, tgt, c.get("request", i), i)
        if br and (not cr or cr > br):
            reg.append(item)
        elif cr and (not br or cr < br):
            fix.append(item)
    # MISSes (cr is None) first, then by baseline rank (shallowest first)
    reg.sort(key=lambda r: (r[1] is not None, r[0] if r[0] is not None else 0))
    seen, dedup = set(), []
    for r in reg:
        if r[2] in seen:
            continue
        seen.add(r[2])
        dedup.append(r)
    return {
        "regressions": len(reg), "regressed_files": len(dedup), "fixes": len(fix),
        "top": [{"id": i, "baseline_rank": br, "rank": cr, "target": tgt, "request": req}
                for br, cr, tgt, req, i in dedup[: int(top)]],
    }


# --------------------------------------------------------------------------- evaluate

def evaluate(conn: sqlite3.Connection, gold: dict, *, pin: str | None = None, save: str | None = None,
             baseline: str | None = None, top: int = 20, verbose: bool = True) -> dict:
    train = list(gold.get("train") or [])
    test = list(gold.get("test") or [])
    cache: dict = {}
    weights = covered_weights(conn)  # computed once per evaluation, shared by every resolve()
    warnings: list[str] = []
    tuning: dict = {}
    if pin is not None:
        params = _params(parse_pin(pin))
        tuning = {"pinned": True}
    elif not train:
        params = dict(DEFAULT_PARAMS)
        tuning = {"note": "empty train split: defaults used"}
        warnings.append("empty train split: defaults used")
    else:
        params, tuning = tune(conn, train, cache, weights=weights)
    if not test:
        warnings.append("empty test split: nothing to report")

    rets = retrieve_cached(conn, test, params["ring"], params["limit"], params["blast"], cache, weights)
    metrics, detail = score(test, rets, params["thresh"], params["limit"]) if test else (dict(EMPTY_METRICS), {})

    result = {"params": params, "tuning": tuning, "train_n": len(train), "test_n": len(test),
              "metrics": metrics, "detail": detail, "warnings": warnings}

    if baseline:
        base = json.loads(Path(baseline).read_text(encoding="utf-8"))
        bp = base.get("params")
        if bp != params:
            w = f"baseline params {bp} != {params}"
            warnings.append(w)
        result["diff"] = diff_regressions(base.get("detail") or {}, detail, top)
        result["baseline"] = baseline
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_text(json.dumps({"params": params, "metrics": metrics, "detail": detail}, indent=1),
                              encoding="utf-8")
        result["saved"] = save
    if verbose:
        print_report(result)
    return result


def print_report(res: dict, stream=None) -> None:
    stream = stream or sys.stdout
    p, m = res["params"], res["metrics"]
    for w in res.get("warnings", []):
        print(f"warning: {w}", file=stream)
    print(f"params thresh={p['thresh']} ring={p['ring']} limit={p['limit']} blast={p['blast']}"
          f"  (train n={res['train_n']}, test n={res['test_n']})", file=stream)
    print(f"TEST R@1 {m['r1']:.2f} R@5 {m['r5']:.2f} R@10 {m['r10']:.2f} MRR {m['mrr']:.3f}"
          f" abst {m['abstain']:.2f} f.abst {m['false_abstain']:.2f} prune {m['prune']:.2f}"
          f" lost {m['lost']:.2f} n {m['n']}", file=stream)
    d = res.get("diff")
    if d is not None:
        print(f"\nregressions: {d['regressions']} across {d['regressed_files']} files   fixes: {d['fixes']}",
              file=stream)
        for r in d["top"]:
            print(f"  {r['baseline_rank']} -> {r['rank'] or 'MISS'}  {r['request'][:88]}", file=stream)
