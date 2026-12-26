# local-agent

A local-first retrieval agent for codebases: provenance tracking, full-text and
structural retrieval over a code repository, with an **evaluation harness built
on honest train/test discipline**.

Zero external API calls. Zero embeddings. Zero VRAM. Runs entirely offline.

## Why this exists

Most retrieval demos are built backwards: pick a tool, show a demo, never
measure anything. This project starts from the evaluation side — a frozen,
labeled task set (commit messages as requests, touched files as targets), a
chronological train/test split, hyperparameters tuned **on train only**, and
reported numbers that come **from test only**.

## The eval harness

- **Gold set construction** (`eval_harness.build_gold`): parses real git history
  into (request → target files) pairs, filtered by extension and conventional
  commit prefixes
- **Chronological 70/30 split** — no leakage from future commits into training
  signals
- **Hyperparameter grid** (threshold × ring size × result limit — 36 cells),
  tuned on train, scored on test
- **Metrics that matter for trust**, not just accuracy:
  - `r1/r5/r10`, `mrr` — retrieval quality
  - `abstain` / `false_abstain` — the agent refusing to answer when evidence
    is insufficient, and how often that refusal is wrong (a wrong answer costs
    more than no answer)
  - `blast` — blast-radius-aware scoring: a retrieval result is penalized for
    pulling in files far outside the likely change surface
  - `prune` / `lost` — context budget discipline vs coverage loss
- **Run artifacts** (`eval/runs/*.json`): every run is saved with params +
  metrics so experiments are diffable and reproducible

## The agent

- `ingest` — indexes a repo into SQLite: content hashing, FTS5 full-text,
  structural (symbol/import) signals
- `retrieve` — layered scoring: FTS match, path proximity, import-graph rings,
  recency; with configurable abstention when confidence is too low
- `covers` — coverage tracking of what the agent has already read
- `history` — conversation/session history for multi-turn work
- `ledger` — decision ledger for auditability
- `aliases` — path alias resolution (Windows/Unix path normalization included)

## Testing

`tests/` contains 105 test functions covering the pure modules (no network, no
GPU, runs in seconds) and the CLI end-to-end against temporary repositories.
Tests are written to fail loudly on regression of the eval invariants — for
example, that hyperparameter tuning can never see test-split data.

```bash
pip install -e ".[dev]"
pytest -q
```

## Roadmap

- Guardrails module: deterministic policy gates around LLM calls (opt-out,
  emergency, output length/claims) with the same test-first discipline
- SFT/preference data preparation pipeline for post-training on retrieval
  behavior
- Multi-repo indexing

## License

MIT
