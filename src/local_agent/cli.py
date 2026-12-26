"""Command line interface: python -m local_agent <command> ..."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import aliases, covers, db, eval_harness, history, ingest, ledger, retrieve

DEFAULT_DB = os.environ.get("LOCAL_AGENT_DB", "local_agent.db")


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="local_agent", description="Milestone 1 local agent: provenance, FTS5, symbols, ledger")
    p.add_argument("--db", default=DEFAULT_DB, help=f"SQLite file (default: {DEFAULT_DB}, env LOCAL_AGENT_DB)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create/upgrade the database schema")
    pi = sub.add_parser("ingest", help="incrementally index a repository directory")
    pi.add_argument("repo_dir")
    pi.add_argument("--max-file-bytes", type=int, default=ingest.DEFAULT_MAX_FILE_BYTES)
    pi.add_argument("--force", action="store_true",
                    help="re-read and re-index every file (bypasses the (mtime, size) fast skip); missing/aliases are kept")
    pi.add_argument("--no-ctags", action="store_true", help="use the lightweight extractors even if ctags is installed")
    pa = sub.add_parser("aliases", help="suggest aliases for missing identifiers (dry-run by default)")
    pa.add_argument("--min", type=int, default=aliases.DEFAULT_MIN_COUNT, help="minimum missing count (default 2)")
    pa.add_argument("--apply", action="store_true", help="store ONLY the top-1 candidate per identifier")
    pa.add_argument("--list", action="store_true", help="list stored aliases")
    pa.add_argument("--prune", action="store_true",
                    help="delete aliases whose target is no longer an active symbol (runs BEFORE --apply)")
    pb = sub.add_parser("blast", help="blast radius: symbols that call <symbol> (reverse 'calls', up to 3 hops)")
    pb.add_argument("symbol")
    pb.add_argument("--limit", type=int, default=retrieve.DEFAULT_RESOLVE_LIMIT)
    pb.add_argument("--ring-cap", type=int, default=retrieve.DEFAULT_RING_CAP)
    pb.add_argument("--no-ringed", action="store_true", help="disable the per-depth ring cap")
    pc = sub.add_parser("covers", help="rebuild covers(test_file, file) from pytest collection + 'imports' edges")
    pc.add_argument("root")
    pc.add_argument("--hops", type=int, default=covers.DEFAULT_HOPS)
    ph = sub.add_parser("history", help="load git history into commits/touched and show recent churn")
    ph.add_argument("root")
    ph.add_argument("--days", type=int, default=30)
    ph.add_argument("--max-count", type=int, default=None)
    pg = sub.add_parser("build-gold", help="build the frozen chronological 70/30 eval set from commits/touched")
    pg.add_argument("out")
    pg.add_argument("--max-rows", type=int, default=300)
    pe = sub.add_parser("eval", help="evaluate retrieval on the gold TEST split (tuned on train unless --pin)")
    pe.add_argument("gold")
    pe.add_argument("--pin", default=None, help="thresh,ring,limit[,blast]")
    pe.add_argument("--save", default=None, help="write params + metrics + per-request detail to this JSON file")
    pe.add_argument("--baseline", default=None, help="compare against a saved run (per-request regression diff)")
    pe.add_argument("--top", type=int, default=20)
    pe.add_argument("--json", action="store_true", help="print the full result as JSON instead of the text report")
    sub.add_parser("audit-aliases", help="list aliases whose target is no longer an active symbol")
    pq = sub.add_parser("query", help="structural + coverage-gated query")
    pq.add_argument("text")
    pq.add_argument("--limit", type=int, default=retrieve.DEFAULT_LIMIT)
    pq.add_argument("--min-fts-score", type=float, default=retrieve.DEFAULT_MIN_FTS_SCORE)
    pq.add_argument("--cite", action="append", default=[], help="citation to verify against the closed span set (chunk id or path:line[-end]); repeatable")
    pf = sub.add_parser("fts", help="raw FTS5 prose search")
    pf.add_argument("text")
    pf.add_argument("--limit", type=int, default=10)
    sub.add_parser("missing", help="list unresolved identifiers")
    pl = sub.add_parser("ledger", help="show recent ledger rows")
    pl.add_argument("--limit", type=int, default=20)
    pj = sub.add_parser("judge", help="record user judgment for a ledger row")
    pj.add_argument("id", type=int)
    pj.add_argument("judgment", choices=ledger.JUDGMENTS)
    sub.add_parser("stats", help="row counts + pragma/FTS integrity summary")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    conn = db.open_db(args.db)
    try:
        if args.cmd == "init":
            _print({"db": args.db, "user_version": db.get_user_version(conn),
                    "journal_mode": conn.execute("PRAGMA journal_mode").fetchone()[0]})
        elif args.cmd == "ingest":
            st = ingest.ingest_repo(conn, args.repo_dir, max_file_bytes=args.max_file_bytes, force=args.force,
                                    use_ctags=False if args.no_ctags else None)
            _print(st.as_dict())
        elif args.cmd == "query":
            res = retrieve.answer_query(conn, args.text, limit=args.limit, min_fts_score=args.min_fts_score)
            out = res.to_dict()
            if args.cite:
                ok, errors = retrieve.verify_citations(conn, args.cite, res.spans)
                out["citation_check"] = {"ok": ok, "errors": errors}
            _print(out)
        elif args.cmd == "fts":
            _print([s.to_dict() for s in retrieve.fts_search(conn, args.text, limit=args.limit)])
        elif args.cmd == "missing":
            _print([dict(r) for r in conn.execute("SELECT ident, count, last_seen FROM missing ORDER BY count DESC, ident")])
        elif args.cmd == "ledger":
            _print(ledger.list_ledger(conn, args.limit))
        elif args.cmd == "judge":
            ledger.record_judgment(conn, args.id, args.judgment)
            _print({"id": args.id, "user_judgment": args.judgment})
        elif args.cmd == "aliases":
            out: dict = {}
            if args.prune:
                out["pruned"] = [{"alias": a, "target": t} for a, t in aliases.prune_aliases(conn)]
            if args.list:
                if args.prune:
                    out["aliases"] = aliases.list_aliases(conn)
                    _print(out)
                else:
                    _print(aliases.list_aliases(conn))
            elif args.apply:
                out.update({"applied": aliases.apply(conn, args.min), "aliases": aliases.list_aliases(conn)})
                _print(out)
            elif args.prune:
                out["aliases"] = aliases.list_aliases(conn)
                _print(out)
            else:
                _print({"dry_run": True, "min": args.min, "suggestions": aliases.suggest(conn, args.min)})
        elif args.cmd == "blast":
            seeds = retrieve.seed_ids_for_symbol(conn, args.symbol)
            rows = retrieve.blast_radius(conn, seeds, limit=args.limit, ring_cap=args.ring_cap,
                                         ringed=not args.no_ringed)
            _print({"symbol": args.symbol, "seed_ids": seeds, "limit": args.limit, "ring_cap": args.ring_cap,
                    "ringed": not args.no_ringed,
                    "callers": [{"id": r["id"], "name": r["name"], "file": r["file"], "line": r["line"],
                                 "depth": r["depth"]} for r in rows]})
        elif args.cmd == "covers":
            if not os.path.isdir(args.root):
                raise NotADirectoryError(args.root)
            _print(covers.build_covers(conn, args.root, hops=args.hops))
        elif args.cmd == "history":
            if not os.path.isdir(args.root):
                raise NotADirectoryError(args.root)
            st = history.load_history(conn, args.root, max_count=args.max_count)
            _print({**st, "days": args.days, "recent_churn": history.recent_churn(conn, args.days)})
        elif args.cmd == "build-gold":
            gold = eval_harness.build_gold(conn, args.out, max_rows=args.max_rows)
            _print({"out": args.out, "train": len(gold["train"]), "test": len(gold["test"])})
        elif args.cmd == "eval":
            with open(args.gold, encoding="utf-8") as fh:
                gold = json.load(fh)
            try:
                res = eval_harness.evaluate(conn, gold, pin=args.pin, save=args.save, baseline=args.baseline,
                                            top=args.top, verbose=not args.json)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
            if args.json:
                _print(res)
        elif args.cmd == "audit-aliases":
            _print({"stale_aliases": aliases.audit(conn)})
        elif args.cmd == "stats":
            counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                      for t in ("sources", "chunks", "symbols", "edges", "missing", "aliases", "query_ledger", "ledger_citations")}
            counts["active_sources"] = conn.execute("SELECT COUNT(*) FROM sources WHERE superseded_by IS NULL").fetchone()[0]
            counts["fts_rows"] = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            counts["fts_integrity_ok"] = db.fts_integrity_ok(conn)
            counts["user_version"] = db.get_user_version(conn)
            _print(counts)
    except (ledger.LedgerError, FileNotFoundError, NotADirectoryError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
