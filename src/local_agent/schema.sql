-- Milestone 1 schema (user_version = 1). Zero-embedding: provenance + FTS5 prose + structural symbols/edges.
-- Connection pragmas are applied by db.connect() on every open (not here), see db.py.

CREATE TABLE IF NOT EXISTS sources (
  id INTEGER PRIMARY KEY,
  path TEXT NOT NULL CHECK (
    length(path) > 0 AND length(path) <= 1024
    AND instr(path, char(92)) = 0
    AND substr(path, 1, 1) != '/'
    AND substr(path, 2, 1) != ':'
    AND instr(path, '//') = 0
    AND path != '..' AND path NOT LIKE '../%' AND path NOT LIKE '%/..' AND path NOT LIKE '%/../%'
  ),
  topic TEXT,
  content_hash TEXT NOT NULL,
  byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
  extractor_version TEXT NOT NULL,
  license_note TEXT,
  source_mtime INTEGER,
  ingested_at INTEGER NOT NULL DEFAULT (unixepoch()),
  superseded_by INTEGER REFERENCES sources(id) ON DELETE SET NULL,
  reindex_needed INTEGER NOT NULL DEFAULT 0 CHECK (reindex_needed IN (0, 1)),
  CHECK (superseded_by IS NULL OR superseded_by != id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_sources_active_path ON sources(path) WHERE superseded_by IS NULL;
CREATE INDEX IF NOT EXISTS idx_sources_hash_extractor ON sources(content_hash, extractor_version);
CREATE INDEX IF NOT EXISTS idx_sources_reindex ON sources(reindex_needed) WHERE reindex_needed = 1 AND superseded_by IS NULL;

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
  start_line INTEGER NOT NULL CHECK (start_line >= 1),
  end_line INTEGER NOT NULL CHECK (end_line >= start_line),
  byte_start INTEGER NOT NULL CHECK (byte_start >= 0),
  byte_end INTEGER NOT NULL CHECK (byte_end >= byte_start),
  text TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  token_estimate INTEGER NOT NULL CHECK (token_estimate >= 0),
  embedding_model_version TEXT,
  created_at INTEGER NOT NULL DEFAULT (unixepoch()),
  UNIQUE (source_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_source_id ON chunks(source_id);
CREATE INDEX IF NOT EXISTS idx_chunks_unembedded ON chunks(source_id, id) WHERE embedding_model_version IS NULL;

-- External-content FTS5. Only chunks of ACTIVE sources are indexed; superseded chunks stay in
-- `chunks` (so ledger_citations audit FKs keep resolving) but are pruned from the index.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text,
  content='chunks',
  content_rowid='id',
  tokenize="unicode61 tokenchars '_-'"
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks
WHEN (SELECT superseded_by FROM sources WHERE id = new.source_id) IS NULL
BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks
WHEN (SELECT superseded_by FROM sources WHERE id = old.source_id) IS NULL
BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks
WHEN (SELECT superseded_by FROM sources WHERE id = old.source_id) IS NULL
BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO chunks_fts(rowid, text)
  SELECT new.id, new.text
  WHERE (SELECT superseded_by FROM sources WHERE id = new.source_id) IS NULL;
END;

-- Supersession prunes the old version's chunks from FTS5 (rows kept in `chunks`).
CREATE TRIGGER IF NOT EXISTS sources_supersede_fts
AFTER UPDATE OF superseded_by ON sources
WHEN old.superseded_by IS NULL AND new.superseded_by IS NOT NULL
BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text)
  SELECT 'delete', id, text FROM chunks WHERE source_id = new.id;
END;

CREATE TABLE IF NOT EXISTS symbols (
  id INTEGER PRIMARY KEY,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  kind TEXT NOT NULL,
  file TEXT NOT NULL,
  line INTEGER NOT NULL CHECK (line >= 1),
  end_line INTEGER NOT NULL CHECK (end_line >= line),
  scope_id INTEGER REFERENCES symbols(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_source ON symbols(source_id);
CREATE INDEX IF NOT EXISTS idx_symbols_file_line ON symbols(file, line);

CREATE TABLE IF NOT EXISTS edges (
  src INTEGER NOT NULL REFERENCES symbols(id) ON DELETE CASCADE,
  dst INTEGER NOT NULL REFERENCES symbols(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('calls', 'imports', 'defines')),
  PRIMARY KEY (src, dst, kind)
);

-- Covering index for reverse walks (blast_radius / callers): seek on (dst, kind) and read src from the
-- index itself. The dst prefix keeps it usable for plain dst-only lookups.
--
-- Edge semantics (edges.kind):
--   'calls'   : caller -> callee. Followed FORWARD for "what this uses" and REVERSED for blast_radius
--               ("who uses this"). feeds blast_radius.
--   'imports' : importing file/module -> imported module/symbol. Followed forward from test files to
--               build covers(test_file, file) -> test_weight. feeds covers.
--   'defines' : container -> member (module/class -> function/method).
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst, kind, src);

CREATE TABLE IF NOT EXISTS missing (
  ident TEXT PRIMARY KEY,
  count INTEGER NOT NULL DEFAULT 1 CHECK (count >= 1),
  last_seen TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS aliases (
  alias TEXT PRIMARY KEY,
  target TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_aliases_target ON aliases(target);

CREATE TABLE IF NOT EXISTS query_ledger (
  id INTEGER PRIMARY KEY,
  created_at INTEGER NOT NULL DEFAULT (unixepoch()),
  query TEXT NOT NULL,
  rung INTEGER NOT NULL CHECK (rung IN (0, 1, 2, 3)),
  model_version TEXT,
  prompt_tokens INTEGER NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
  completion_tokens INTEGER NOT NULL DEFAULT 0 CHECK (completion_tokens >= 0),
  latency_ms INTEGER NOT NULL CHECK (latency_ms >= 0),
  top_score REAL,
  citation_count INTEGER NOT NULL DEFAULT 0 CHECK (citation_count >= 0),
  abstained INTEGER NOT NULL DEFAULT 0 CHECK (abstained IN (0, 1)),
  abstention_reason TEXT,
  user_judgment TEXT CHECK (user_judgment IN ('good', 'wrong', 'escalate') OR user_judgment IS NULL),
  escalated_from_id INTEGER REFERENCES query_ledger(id) ON DELETE SET NULL,
  coverage REAL CHECK (coverage IS NULL OR (coverage >= 0 AND coverage <= 1)),
  requested_count INTEGER NOT NULL DEFAULT 0 CHECK (requested_count >= 0),
  span_count INTEGER NOT NULL DEFAULT 0 CHECK (span_count >= 0),
  CHECK (abstained = 1 OR citation_count >= 1),
  CHECK (abstained = 0 OR (abstention_reason IS NOT NULL AND length(abstention_reason) > 0))
);

CREATE INDEX IF NOT EXISTS idx_ledger_created_rung ON query_ledger(created_at DESC, rung);
CREATE INDEX IF NOT EXISTS idx_ledger_judgment ON query_ledger(user_judgment) WHERE user_judgment IS NOT NULL;

CREATE TABLE IF NOT EXISTS ledger_citations (
  ledger_id INTEGER NOT NULL REFERENCES query_ledger(id) ON DELETE CASCADE,
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE RESTRICT,
  rank INTEGER NOT NULL CHECK (rank >= 1),
  score REAL,
  PRIMARY KEY (ledger_id, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_ledger_citations_chunk ON ledger_citations(chunk_id);

-- --------------------------------------------------------------------------- impact / eval tables

-- Git history (history.load_history): one row per commit.
CREATE TABLE IF NOT EXISTS commits (
  sha TEXT PRIMARY KEY,
  ts INTEGER NOT NULL,
  msg TEXT NOT NULL
);

-- Files touched per commit (numstat). Binary files ('-' in numstat) are stored as 0/0.
CREATE TABLE IF NOT EXISTS touched (
  sha TEXT NOT NULL REFERENCES commits(sha) ON DELETE CASCADE,
  file TEXT NOT NULL,
  added INTEGER NOT NULL DEFAULT 0,
  removed INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (sha, file)
);

CREATE INDEX IF NOT EXISTS idx_touched_file ON touched(file);

-- Advisory test coverage map (covers.build_covers): which test file transitively imports which file
-- via 'imports' edges. A file present here gets test_weight 0 (covered), otherwise 1.
CREATE TABLE IF NOT EXISTS covers (
  test_file TEXT NOT NULL,
  file TEXT NOT NULL,
  PRIMARY KEY (test_file, file)
);

CREATE INDEX IF NOT EXISTS idx_covers_file ON covers(file);
