"""Incremental ingest + AST/prose indexer (Milestone 1, stdlib only).

Path hygiene:
  * every stored path is repo-relative POSIX (forward slashes), even on Windows / Git Bash;
  * symlinks (file or any parent component below the repo root) are rejected;
  * files over max_file_bytes (default 1 MiB) and binary files are rejected.

Change detection: (content_hash, extractor_version) compared with the active sources row.
Changed files get a new sources row and the old row is superseded in the same transaction.
"""
from __future__ import annotations

import ast
import bisect
import hashlib
import json
import os
import shutil
import subprocess
import re
import sqlite3
import stat
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

EXTRACTOR_VERSION = "m1-extract-3"  # bumped: nested-scope call attribution + optional ctags symbols
DEFAULT_MAX_FILE_BYTES = 1_000_000
MAX_PATH_LEN = 1024
MAX_SYMBOLS_PER_NAME = 20  # cap fan-out when a bare name matches many symbols

PY_EXT = {".py", ".pyi"}
JS_EXT = {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts"}
LISP_EXT = {".lisp", ".lsp", ".cl", ".scm", ".ss", ".el"}
C_EXT = {".c", ".h"}
PROSE_EXT = {".md", ".markdown", ".txt", ".rst", ".org"}
SUPPORTED_EXT = PY_EXT | JS_EXT | LISP_EXT | C_EXT | PROSE_EXT

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".tox", ".idea", ".vscode",
}

CONTROL_WORDS = {
    "if", "for", "while", "switch", "catch", "return", "function", "else", "do", "try",
    "typeof", "new", "await", "yield", "case", "throw", "sizeof", "delete", "void", "in", "of",
    "with", "async", "import", "export", "from", "class", "super", "this", "default",
}


# --------------------------------------------------------------------------- paths

def normalize_rel_path(rel: str | os.PathLike) -> str:
    """Return a canonical repo-relative POSIX path. Accepts Windows backslashes."""
    s = os.fspath(rel).replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"invalid relative path: {rel!r}")
    out = "/".join(parts)
    if len(out) > MAX_PATH_LEN:
        raise ValueError(f"path longer than {MAX_PATH_LEN} chars")
    if len(out) > 1 and out[1] == ":":
        raise ValueError(f"drive-letter path not allowed: {rel!r}")
    return out


def has_symlink_component(root: Path, rel_posix: str) -> bool:
    """True if the file or any parent component strictly below root is a symlink."""
    cur = root
    for part in rel_posix.split("/"):
        cur = cur / part
        if os.path.islink(cur):
            return True
    return False


def resolve_root(repo_dir: str | os.PathLike) -> Path:
    """Resolve the repo root. Git Bash style /c/Users/... is mapped to C:/Users/... on Windows."""
    s = os.fspath(repo_dir)
    if os.name == "nt":
        m = re.match(r"^/([A-Za-z])(/.*)?$", s)
        if m:
            s = m.group(1).upper() + ":" + (m.group(2) or "/")
    root = Path(s).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {repo_dir}")
    return root.resolve()


def is_binary(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- text model

class TextDoc:
    """Decoded UTF-8 text with line and byte offset tables."""

    def __init__(self, text: str):
        self.text = text
        self.lines = text.splitlines(keepends=True)
        if not self.lines:
            self.lines = [""]
        self.line_byte_start: list[int] = []
        b = 0
        for ln in self.lines:
            self.line_byte_start.append(b)
            b += len(ln.encode("utf-8"))
        self.total_bytes = b
        self.n_lines = len(self.lines)

    def span(self, start_line: int, end_line: int) -> tuple[int, int, str]:
        """Byte range [start, end) covering whole lines start_line..end_line (1-based, inclusive)."""
        start_line = max(1, min(start_line, self.n_lines))
        end_line = max(start_line, min(end_line, self.n_lines))
        bs = self.line_byte_start[start_line - 1]
        be = self.line_byte_start[end_line] if end_line < self.n_lines else self.total_bytes
        text = "".join(self.lines[start_line - 1 : end_line])
        return bs, be, text


@dataclass
class SymbolRec:
    key: int
    name: str
    kind: str
    line: int
    end_line: int
    scope_key: int | None = None
    qualname: str = ""


@dataclass
class ChunkRec:
    start_line: int
    end_line: int


@dataclass
class FileFacts:
    lang: str
    symbols: list[SymbolRec] = field(default_factory=list)
    defines: list[tuple[int | None, int]] = field(default_factory=list)
    # (from_key or None for module, target_name, kind, hint)
    refs: list[tuple[int | None, str, str, str]] = field(default_factory=list)


# --------------------------------------------------------------------------- chunking

def window_chunks(start: int, end: int, size: int, overlap: int) -> list[ChunkRec]:
    out: list[ChunkRec] = []
    if end < start:
        return out
    step = max(1, size - overlap)
    s = start
    while True:
        e = min(end, s + size - 1)
        out.append(ChunkRec(s, e))
        if e >= end:
            break
        s += step
    return out


def code_chunks(doc: TextDoc, symbols: list[SymbolRec], max_lines: int, overlap: int) -> list[ChunkRec]:
    """Partition a code file by top-level definitions; sub-split long spans with overlap."""
    n = doc.n_lines
    tops = sorted(
        (s for s in symbols if s.scope_key is None and s.kind != "module"),
        key=lambda s: (s.line, -s.end_line),
    )
    segments: list[tuple[int, int]] = []
    cursor = 1
    for s in tops:
        if s.line < cursor:
            continue
        if s.line > cursor:
            segments.append((cursor, s.line - 1))
        end = max(s.line, min(s.end_line, n))
        segments.append((s.line, end))
        cursor = end + 1
    if cursor <= n:
        segments.append((cursor, n))
    # merge sliver segments (< 3 lines) with a neighbour
    merged: list[tuple[int, int]] = []
    for seg in segments:
        if merged and merged[-1][1] == seg[0] - 1 and (
            (seg[1] - seg[0] + 1) < 3 or (merged[-1][1] - merged[-1][0] + 1) < 3
        ) and (seg[1] - merged[-1][0] + 1) <= max_lines:
            merged[-1] = (merged[-1][0], seg[1])
        else:
            merged.append(seg)
    chunks: list[ChunkRec] = []
    for s, e in merged:
        if e - s + 1 > max_lines:
            chunks.extend(window_chunks(s, e, max_lines, overlap))
        else:
            chunks.append(ChunkRec(s, e))
    return chunks or [ChunkRec(1, n)]


def prose_chunks(doc: TextDoc, max_lines: int, overlap: int) -> list[ChunkRec]:
    """Markdown/text: split on headings and blank lines, pack up to max_lines, overlap the tail."""
    n = doc.n_lines
    blocks: list[tuple[int, int]] = []
    start = 1
    for i, ln in enumerate(doc.lines, start=1):
        stripped = ln.strip()
        if stripped.startswith("#") and i > start:
            blocks.append((start, i - 1))
            start = i
        elif stripped == "":
            blocks.append((start, i))
            start = i + 1
    if start <= n:
        blocks.append((start, n))
    chunks: list[ChunkRec] = []
    cur: tuple[int, int] | None = None
    for s, e in blocks:
        if e - s + 1 > max_lines:
            if cur:
                chunks.append(ChunkRec(*cur))
                cur = None
            chunks.extend(window_chunks(s, e, max_lines, overlap))
            continue
        if cur is None:
            cur = (s, e)
        elif e - cur[0] + 1 <= max_lines:
            cur = (cur[0], e)
        else:
            chunks.append(ChunkRec(*cur))
            ov_start = cur[1] - overlap + 1 if overlap > 0 else cur[1] + 1
            ov_start = max(cur[0] + 1, ov_start)
            cur = (ov_start, e) if ov_start < s else (s, e)
    if cur:
        chunks.append(ChunkRec(*cur))
    return chunks or [ChunkRec(1, n)]


# --------------------------------------------------------------------------- Python (stdlib ast)

def _call_name(func) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _contains(outer, inner) -> bool:
    return any(c is inner for c in ast.walk(outer) if c is not outer)


def extract_python(doc: TextDoc, rel: str) -> FileFacts:
    facts = FileFacts(lang="python")
    tree = ast.parse(doc.text)
    counter = [0]

    def add(name, kind, node, scope_key, prefix) -> int:
        counter[0] += 1
        line = getattr(node, "lineno", 1)
        decos = getattr(node, "decorator_list", None)
        if decos:
            line = min([line] + [d.lineno for d in decos])
        end = getattr(node, "end_lineno", None) or line
        q = f"{prefix}.{name}" if prefix else name
        facts.symbols.append(SymbolRec(counter[0], name, kind, line, max(line, end), scope_key, q))
        return counter[0]

    def _record_calls(nodes, owner_key):
        """Collect Call nodes under `nodes`, never descending into nested def/class bodies."""
        stack = list(nodes)
        while stack:
            n = stack.pop()
            if isinstance(n, ast.Call):
                nm = _call_name(n.func)
                if nm:
                    facts.refs.append((owner_key, nm, "calls", ""))
            stack.extend(ast.iter_child_nodes(n))

    def calls_in(stmt, owner_key):
        """Attribute calls in `stmt` to owner_key, stopping at nested FunctionDef/AsyncFunctionDef/ClassDef.

        If `stmt` itself is a nested def/class, only its decorators, bases, keywords and default
        argument expressions (evaluated in the enclosing scope) are attributed to the owner; its body
        belongs to the nested symbol and is visited separately by visit_body.
        """
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            header: list = list(getattr(stmt, "decorator_list", []))
            header += list(getattr(stmt, "bases", []))
            header += [kw.value for kw in getattr(stmt, "keywords", [])]
            args = getattr(stmt, "args", None)
            if args is not None:
                header += [d for d in list(args.defaults) + list(args.kw_defaults) if d is not None]
            _record_calls(header, owner_key)
            return
        stack = [stmt]
        while stack:
            n = stack.pop()
            if n is not stmt and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # nested def/class inside e.g. an `if`: header expressions run in this scope, body does not
                calls_in(n, owner_key)
                continue
            if isinstance(n, ast.Call):
                nm = _call_name(n.func)
                if nm:
                    facts.refs.append((owner_key, nm, "calls", ""))
            stack.extend(ast.iter_child_nodes(n))

    def handle_import(node, scope_key):
        if isinstance(node, ast.Import):
            for a in node.names:
                facts.refs.append((scope_key, a.name, "imports", "module"))
        else:
            mod = node.module or ""
            dots = "." * (node.level or 0)
            base = dots + mod
            facts.refs.append((scope_key, base, "imports", "module"))
            for a in node.names:
                if a.name != "*":
                    facts.refs.append((scope_key, f"{base}.{a.name}" if base else a.name, "imports", "from"))

    def visit_body(body, scope_key, prefix, in_class: bool):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if in_class else (
                    "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function")
                k = add(node.name, kind, node, scope_key, prefix)
                facts.defines.append((scope_key, k))
                for d in node.decorator_list:
                    nm = _call_name(d.func) if isinstance(d, ast.Call) else _call_name(d)
                    if nm:
                        facts.refs.append((k, nm, "calls", "decorator"))
                for stmt in node.body:
                    calls_in(stmt, k)
                    for sub in ast.walk(stmt):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)):
                            handle_import(sub, k)
                visit_body(node.body, k, f"{prefix}.{node.name}" if prefix else node.name, False)
            elif isinstance(node, ast.ClassDef):
                k = add(node.name, "class", node, scope_key, prefix)
                facts.defines.append((scope_key, k))
                for b in node.bases:
                    nm = _call_name(b)
                    if nm:
                        facts.refs.append((k, nm, "calls", "base"))
                visit_body(node.body, k, f"{prefix}.{node.name}" if prefix else node.name, True)
            else:
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        handle_import(sub, scope_key)
                if scope_key is None or in_class:
                    calls_in(node, scope_key)
                inner = [s for s in ast.walk(node) if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                top_inner = [s for s in inner if not any(o is not s and _contains(o, s) for o in inner)]
                if top_inner:
                    visit_body(sorted(top_inner, key=lambda s: s.lineno), scope_key, prefix, in_class)

    visit_body(tree.body, None, "", False)
    return facts


# --------------------------------------------------------------------------- JS / TS (lightweight)

_JS_FUNC = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*[(<]"
)
_JS_ARROW = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>"
)
_JS_FUNCEXPR = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?function\b"
)
_JS_CLASS = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)")
_JS_VAR = re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\b")
_JS_METHOD = re.compile(
    r"^\s*(?:(?:public|private|protected|static|async|readonly|override|get|set)\s+)*\*?\s*([A-Za-z_$#][\w$]*)\s*(?:<[^>]*>)?\s*\([^;]*\)\s*(?::\s*[^{;]+)?\{\s*$"
)
_JS_IMPORT_FROM = re.compile(r"""^\s*(?:import|export)\b[^'"]*?\bfrom\s*['"]([^'"]+)['"]""")
_JS_IMPORT_BARE = re.compile(r"""^\s*import\s*['"]([^'"]+)['"]""")
_JS_REQUIRE = re.compile(r"""\brequire\s*\(\s*['"]([^'"]+)['"]\s*\)""")
_JS_NAMED_IMPORT = re.compile(r"""^\s*import\s*(?:type\s+)?(?:[A-Za-z_$][\w$]*\s*,\s*)?\{([^}]*)\}\s*from""")
_CALL = re.compile(r"(?<![\w$.])([A-Za-z_$][\w$]*)\s*\(")


def _strip_js_line(line: str, in_block: bool) -> tuple[str, bool]:
    out: list[str] = []
    i, n = 0, len(line)
    while i < n:
        if in_block:
            j = line.find("*/", i)
            if j == -1:
                return "".join(out), True
            in_block = False
            i = j + 2
            continue
        if line.startswith("//", i):
            break
        if line.startswith("/*", i):
            in_block = True
            i += 2
            continue
        ch = line[i]
        if ch in "'\"\x60":
            j = i + 1
            while j < n and line[j] != ch:
                j += 2 if line[j] == "\\" else 1
            out.append(" ")
            i = j + 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), in_block


def _brace_end(clean: list[str], start_idx: int) -> int:
    depth = 0
    opened = False
    for i in range(start_idx, len(clean)):
        for ch in clean[i]:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
                if opened and depth <= 0:
                    return i
        if not opened and ";" in clean[i]:
            return i
        if not opened and i > start_idx + 3:
            return start_idx
    return len(clean) - 1 if opened else start_idx


def _clean_lines(doc: TextDoc, stripper) -> tuple[list[str], list[str]]:
    raw = [ln.rstrip("\r\n") for ln in doc.lines]
    clean: list[str] = []
    state = False
    for ln in raw:
        c, state = stripper(ln, state)
        clean.append(c)
    return raw, clean


def extract_js(doc: TextDoc, rel: str) -> FileFacts:
    facts = FileFacts(lang="javascript")
    raw, clean = _clean_lines(doc, _strip_js_line)
    counter = [0]
    spans: list[tuple[int, int, int]] = []

    def add(name, kind, line, end, scope, prefix=""):
        counter[0] += 1
        facts.symbols.append(SymbolRec(counter[0], name, kind, line, max(line, end), scope,
                                       f"{prefix}.{name}" if prefix else name))
        return counter[0]

    depth = 0
    class_stack: list[tuple[int, int, str]] = []  # (key, end_line, name)
    for i, line in enumerate(clean):
        lineno = i + 1
        while class_stack and lineno > class_stack[-1][1]:
            class_stack.pop()
        top_level = depth == 0 and not class_stack
        m_imp = _JS_IMPORT_FROM.match(raw[i]) or _JS_IMPORT_BARE.match(raw[i])
        if m_imp:
            facts.refs.append((None, m_imp.group(1), "imports", "module"))
            nm = _JS_NAMED_IMPORT.match(raw[i])
            if nm:
                for part in nm.group(1).split(","):
                    name = part.strip().split(" as ")[0].replace("type ", "").strip()
                    if name:
                        facts.refs.append((None, name, "imports", "from"))
        for rq in _JS_REQUIRE.findall(raw[i]):
            facts.refs.append((None, rq, "imports", "module"))
        handled = False
        if top_level:
            m = _JS_CLASS.match(line)
            if m:
                end = _brace_end(clean, i) + 1
                k = add(m.group(1), "class", lineno, end, None)
                facts.defines.append((None, k))
                if end > lineno:
                    class_stack.append((k, end, m.group(1)))
                handled = True
            else:
                for rx in (_JS_FUNC, _JS_ARROW, _JS_FUNCEXPR):
                    mf = rx.match(line)
                    if mf:
                        end = lineno if ("=>" in line and "{" not in line) else _brace_end(clean, i) + 1
                        kind = "async_function" if re.search(r"\basync\b", line.split(mf.group(1))[0] + line[: line.find(mf.group(1))]) else "function"
                        k = add(mf.group(1), kind, lineno, end, None)
                        facts.defines.append((None, k))
                        spans.append((k, lineno, end))
                        handled = True
                        break
                if not handled:
                    mv = _JS_VAR.match(line)
                    if mv:
                        k = add(mv.group(1), "variable", lineno, lineno, None)
                        facts.defines.append((None, k))
        elif class_stack and depth == 1:
            mm = _JS_METHOD.match(line)
            if mm and mm.group(1) not in CONTROL_WORDS:
                end = _brace_end(clean, i) + 1
                ck, _, cname = class_stack[-1]
                k = add(mm.group(1), "method", lineno, end, ck, cname)
                facts.defines.append((ck, k))
                spans.append((k, lineno, end))
        depth += line.count("{") - line.count("}")
        depth = max(depth, 0)

    spans_sorted = sorted(spans, key=lambda s: s[2] - s[1])
    def_names = {(s.line, s.name) for s in facts.symbols}
    for idx, line in enumerate(clean):
        lineno = idx + 1
        for cm in _CALL.finditer(line):
            name = cm.group(1)
            if name in CONTROL_WORDS or (lineno, name) in def_names:
                continue
            owner = next((k for k, s, e in spans_sorted if s <= lineno <= e), None)
            facts.refs.append((owner, name, "calls", ""))
    return facts


# --------------------------------------------------------------------------- Lisp (lightweight)

_LISP_DEF = re.compile(
    r"^\s*\(\s*(def[\w*+\-/<>=!?]*|define(?:-[\w*+\-/<>=!?]*)?)\s+(?:\(\s*)?([^\s()'\x60;]+)",
    re.IGNORECASE,
)
_LISP_REQUIRE = re.compile(r"\((?:require|use-package|import|load|use-modules)\s+[#:'\x60]*([^\s()]+)")
_LISP_TOKEN = re.compile(r"\(\s*([^\s()'\x60;]+)")


def _lisp_kind(form: str) -> str:
    f = form.lower()
    if f in ("defun", "define", "defun*", "defsubst", "cl-defun", "define-inline"):
        return "defun"
    if f in ("defmacro", "cl-defmacro", "define-syntax", "define-macro", "defmacro*"):
        return "macro"
    if f.startswith("defclass") or f in ("defstruct", "cl-defstruct", "define-record-type", "define-struct"):
        return "class"
    if f.startswith(("defvar", "defparameter", "defconstant")) or f == "defcustom":
        return "variable"
    return f


def extract_lisp(doc: TextDoc, rel: str) -> FileFacts:
    facts = FileFacts(lang="lisp")
    lines = [ln.rstrip("\r\n") for ln in doc.lines]
    counter = [0]
    starts = [i for i, ln in enumerate(lines) if _LISP_DEF.match(ln)]
    defs: list[tuple[int, int, int]] = []
    for j, i in enumerate(starts):
        m = _LISP_DEF.match(lines[i])
        end_i = (starts[j + 1] - 1) if j + 1 < len(starts) else len(lines) - 1
        while end_i > i and lines[end_i].strip() == "":
            end_i -= 1
        counter[0] += 1
        name = m.group(2)
        facts.symbols.append(SymbolRec(counter[0], name, _lisp_kind(m.group(1)), i + 1, end_i + 1, None, name))
        facts.defines.append((None, counter[0]))
        defs.append((counter[0], i + 1, end_i + 1))
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(";"):
            continue
        lineno = i + 1
        code = ln.split(";", 1)[0]
        for rq in _LISP_REQUIRE.findall(code):
            facts.refs.append((None, rq.strip('"'), "imports", "module"))
        owner = next((k for k, s, e in defs if s <= lineno <= e), None)
        is_def_line = _LISP_DEF.match(ln) is not None
        for tm in _LISP_TOKEN.finditer(code):
            tok = tm.group(1)
            if is_def_line and tm.start() == code.find("("):
                continue
            facts.refs.append((owner, tok, "calls", ""))
    return facts


# --------------------------------------------------------------------------- C (lightweight)

_C_FUNC = re.compile(r"^(?:[A-Za-z_][\w\s\*]*?[\s\*])([A-Za-z_]\w*)\s*\([^;]*\)\s*\{\s*$")
_C_TYPE = re.compile(r"^\s*(?:typedef\s+)?(struct|enum|union)\s+([A-Za-z_]\w*)")
_C_DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)")
_C_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')


def extract_c(doc: TextDoc, rel: str) -> FileFacts:
    facts = FileFacts(lang="c")
    lines = [ln.rstrip("\r\n") for ln in doc.lines]
    counter = [0]
    spans = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        lineno = i + 1
        mi = _C_INCLUDE.match(ln)
        if mi:
            facts.refs.append((None, mi.group(1), "imports", "module"))
        md = _C_DEFINE.match(ln)
        mt = _C_TYPE.match(ln)
        mf = _C_FUNC.match(ln)
        if md:
            counter[0] += 1
            facts.symbols.append(SymbolRec(counter[0], md.group(1), "macro", lineno, lineno, None, md.group(1)))
            facts.defines.append((None, counter[0]))
        elif mt and not ln.rstrip().endswith(";"):
            end = i
            while end < len(lines) - 1 and not lines[end].startswith("}"):
                end += 1
            counter[0] += 1
            facts.symbols.append(SymbolRec(counter[0], mt.group(2), mt.group(1), lineno, end + 1, None, mt.group(2)))
            facts.defines.append((None, counter[0]))
        elif mf and mf.group(1) not in CONTROL_WORDS:
            end = i
            while end < len(lines) - 1 and not lines[end].startswith("}"):
                end += 1
            counter[0] += 1
            facts.symbols.append(SymbolRec(counter[0], mf.group(1), "function", lineno, end + 1, None, mf.group(1)))
            facts.defines.append((None, counter[0]))
            spans.append((counter[0], lineno, end + 1))
            i = end
        i += 1
    spans_sorted = sorted(spans, key=lambda s: s[2] - s[1])
    def_lines = {s.line for s in facts.symbols}
    for idx, ln in enumerate(lines):
        lineno = idx + 1
        if lineno in def_lines or ln.lstrip().startswith("#"):
            continue
        for cm in _CALL.finditer(ln):
            name = cm.group(1)
            if name in CONTROL_WORDS:
                continue
            owner = next((k for k, s, e in spans_sorted if s <= lineno <= e), None)
            facts.refs.append((owner, name, "calls", ""))
    return facts


def detect_lang(rel: str) -> str | None:
    ext = PurePosixPath(rel).suffix.lower()
    if ext in PY_EXT:
        return "python"
    if ext in JS_EXT:
        return "javascript"
    if ext in LISP_EXT:
        return "lisp"
    if ext in C_EXT:
        return "c"
    if ext in PROSE_EXT:
        return "prose"
    return None


# --------------------------------------------------------------------------- ctags (optional, non-Python code)

CTAGS_TIMEOUT_S = 20
_CTAGS_KIND = {
    "function": "function", "method": "method", "func": "function", "defun": "function", "subprogram": "function",
    "procedure": "function", "class": "class", "interface": "class", "struct": "class", "enum": "class",
    "macro": "macro", "define": "macro", "prototype": "prototype", "variable": "variable", "constant": "variable",
    "member": "variable", "property": "variable", "field": "variable", "type": "class", "alias": "variable",
    "namespace": "class", "module": "module",
}


def ctags_path() -> str | None:
    """Universal Ctags binary, if installed (Exuberant ctags lacks JSON output and is ignored)."""
    exe = shutil.which("ctags")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return exe if "Universal Ctags" in (out.stdout + out.stderr) else None


def ctags_symbols(full: Path) -> list[tuple[str, str, int, str | None]] | None:
    """Run `ctags --output-format=json -f - --fields=+nK <file>`; None on any failure (-> fallback)."""
    exe = ctags_path()
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--output-format=json", "-f", "-", "--fields=+nK", str(full)],
            capture_output=True, text=True, timeout=CTAGS_TIMEOUT_S, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    tags: list[tuple[str, str, int, str | None]] = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            t = json.loads(line)
        except ValueError:
            continue
        if t.get("_type") != "tag" or not t.get("name") or not isinstance(t.get("line"), int):
            continue
        kind = str(t.get("kind") or "").lower()
        tags.append((str(t["name"]), _CTAGS_KIND.get(kind, kind or "variable"), int(t["line"]), t.get("scope")))
    return tags


def merge_ctags(facts: FileFacts, tags: list[tuple[str, str, int, str | None]], doc: TextDoc) -> FileFacts:
    """Replace lightweight symbols with ctags symbols, keeping scopes (matched against the lightweight
    extraction by name+line, else by ctags scope name) and keeping lightweight call/import refs."""
    if not tags:
        return facts
    light = {(s.name, s.line): s for s in facts.symbols}
    light_by_key = {s.key: s for s in facts.symbols}
    merged = FileFacts(lang=facts.lang, refs=list(facts.refs))
    counter = 0
    by_name: dict[str, list[SymbolRec]] = {}
    pending_scope: list[tuple[SymbolRec, str | None, int | None]] = []
    for name, kind, line, scope in sorted(tags, key=lambda t: (t[2], t[0])):
        if kind == "module":
            continue
        counter += 1
        ls = light.get((name, line))
        end = ls.end_line if ls else line
        rec = SymbolRec(counter, name, ls.kind if ls else kind, line, max(line, min(end, doc.n_lines)))
        merged.symbols.append(rec)
        by_name.setdefault(name, []).append(rec)
        light_scope = light_by_key.get(ls.scope_key) if ls and ls.scope_key is not None else None
        pending_scope.append((rec, scope, light_scope))
    for rec, scope, light_scope in pending_scope:
        parent = None
        if light_scope is not None:
            cands = [c for c in by_name.get(light_scope.name, []) if c.line == light_scope.line]
            parent = cands[0] if cands else None
        if parent is None and scope:
            sname = str(scope).split(".")[-1]
            cands = [c for c in by_name.get(sname, []) if c is not rec and c.line <= rec.line <= c.end_line]
            parent = cands[-1] if cands else None
        if parent is not None:
            rec.scope_key = parent.key
        merged.defines.append((rec.scope_key, rec.key))
    # keep lightweight symbols ctags did not report (e.g. Lisp macros in some parsers)
    seen = {(s.name, s.line) for s in merged.symbols}
    for ls in facts.symbols:
        if (ls.name, ls.line) not in seen:
            counter += 1
            rec = SymbolRec(counter, ls.name, ls.kind, ls.line, ls.end_line)
            merged.symbols.append(rec)
            merged.defines.append((None, rec.key))
    return merged


def extract(doc: TextDoc, rel: str, lang: str) -> FileFacts:
    if lang == "python":
        try:
            return extract_python(doc, rel)
        except (SyntaxError, ValueError, RecursionError):
            return FileFacts(lang="python")
    if lang == "javascript":
        return extract_js(doc, rel)
    if lang == "lisp":
        return extract_lisp(doc, rel)
    if lang == "c":
        return extract_c(doc, rel)
    return FileFacts(lang="prose")


# --------------------------------------------------------------------------- DB writes

@dataclass
class IngestStats:
    scanned: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    edges: dict = field(default_factory=dict)
    fast_skipped: int = 0
    ctags_files: int = 0

    def as_dict(self) -> dict:
        return {
            "scanned": self.scanned, "added": self.added, "updated": self.updated,
            "unchanged": self.unchanged, "removed": self.removed,
            "skipped": [{"path": p, "reason": r} for p, r in self.skipped],
            "edges": self.edges,
            "fast_skipped": self.fast_skipped,
            "ctags_files": self.ctags_files,
        }


def _active_source(conn, path: str):
    return conn.execute(
        "SELECT id, content_hash, extractor_version, byte_size, source_mtime, reindex_needed, topic"
        " FROM sources WHERE path = ? AND superseded_by IS NULL",
        (path,),
    ).fetchone()


def _insert_source(conn, rel, h, size, mtime, topic, license_note, superseded_marker) -> int:
    cur = conn.execute(
        "INSERT INTO sources(path, topic, content_hash, byte_size, extractor_version, license_note, source_mtime, superseded_by)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (rel, topic, h, size, EXTRACTOR_VERSION, license_note, mtime, superseded_marker),
    )
    return int(cur.lastrowid)


def _write_content(conn, source_id: int, rel: str, doc: TextDoc, facts: FileFacts, max_lines: int, overlap: int) -> None:
    if facts.lang == "prose":
        chunks = prose_chunks(doc, max_lines, overlap)
    else:
        chunks = code_chunks(doc, facts.symbols, max_lines, overlap)
    for idx, ch in enumerate(chunks):
        bs, be, text = doc.span(ch.start_line, ch.end_line)
        conn.execute(
            "INSERT INTO chunks(source_id, chunk_index, start_line, end_line, byte_start, byte_end, text, content_hash, token_estimate)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (source_id, idx, ch.start_line, ch.end_line, bs, be, text, sha256_hex(text.encode("utf-8")),
             (len(text) + 3) // 4),
        )
    if facts.lang == "prose":
        return
    cur = conn.execute(
        "INSERT INTO symbols(source_id, name, kind, file, line, end_line, scope_id) VALUES (?, ?, 'module', ?, 1, ?, NULL)",
        (source_id, rel, rel, doc.n_lines),
    )
    key_to_id = {0: int(cur.lastrowid)}
    pending = list(facts.symbols)
    while pending:  # parents before children
        rest = []
        progressed = False
        for s in pending:
            parent_key = s.scope_key if s.scope_key is not None else 0
            if parent_key in key_to_id:
                c = conn.execute(
                    "INSERT INTO symbols(source_id, name, kind, file, line, end_line, scope_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (source_id, s.name, s.kind, rel, max(1, s.line), max(max(1, s.line), min(s.end_line, doc.n_lines)),
                     key_to_id[s.scope_key] if s.scope_key is not None else None),
                )
                key_to_id[s.key] = int(c.lastrowid)
                progressed = True
            else:
                rest.append(s)
        if not progressed:
            for s in rest:
                c = conn.execute(
                    "INSERT INTO symbols(source_id, name, kind, file, line, end_line, scope_id) VALUES (?, ?, ?, ?, ?, ?, NULL)",
                    (source_id, s.name, s.kind, rel, max(1, s.line), max(max(1, s.line), s.end_line)),
                )
                key_to_id[s.key] = int(c.lastrowid)
            break
        pending = rest
    for container, child in facts.defines:
        src_key = container if container is not None else 0
        if src_key in key_to_id and child in key_to_id:
            conn.execute("INSERT OR IGNORE INTO edges(src, dst, kind) VALUES (?, ?, 'defines')",
                         (key_to_id[src_key], key_to_id[child]))


def _module_candidates(rel: str) -> list[str]:
    p = PurePosixPath(rel)
    stem = str(p.with_suffix(""))
    out = [stem.replace("/", "."), str(p), p.name, p.stem]
    if p.name in ("__init__.py", "index.js", "index.ts", "index.tsx"):
        parent = str(p.parent)
        if parent and parent != ".":
            out += [parent.replace("/", "."), PurePosixPath(parent).name]
    return out


def lang_is_include(ref: str) -> bool:
    """C #include targets carry an extension; never fall back to suffix matching across languages."""
    return PurePosixPath(ref.replace(chr(92), '/')).suffix.lower() in (C_EXT | JS_EXT | LISP_EXT)


def _resolve_module(ref: str, from_rel: str, modules_by_key: dict, paths: dict) -> int | None:
    ref = ref.strip()
    if not ref:
        return None
    if ref.startswith("./") or ref.startswith("../"):
        base = PurePosixPath(from_rel).parent
        target = os.path.normpath(str(base / ref)).replace("\\", "/")
        if target.startswith(".."):
            return None
        for ext in ("", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".py", "/index.ts", "/index.js", "/__init__.py"):
            if target + ext in paths:
                return paths[target + ext]
        return None
    if ref.startswith("."):  # Python relative import: .mod / ..pkg.mod
        level = len(ref) - len(ref.lstrip("."))
        rest = ref.lstrip(".")
        base = PurePosixPath(from_rel).parent
        for _ in range(level - 1):
            base = base.parent
        prefix = "" if str(base) == "." else str(base).replace("/", ".") + "."
        cand = (prefix + rest).strip(".")
        for key in (cand, cand + ".__init__"):
            if key in modules_by_key:
                return modules_by_key[key][0]
        return None
    cleaned = ref.replace("\\", "/")
    if cleaned in paths:
        return paths[cleaned]
    base_name = PurePosixPath(cleaned).name
    keys = (ref, ref.replace("/", "."), base_name)
    if not lang_is_include(ref):
        keys += (PurePosixPath(base_name).stem,)
    for key in keys:
        if key in modules_by_key:
            return modules_by_key[key][0]
    # dotted python module: try suffix match on package path (e.g. "pkg.util" -> "src/pkg/util")
    if lang_is_include(ref):
        return None
    suffix = "/" + ref.replace(".", "/")
    for p, mid in paths.items():
        stem = str(PurePosixPath(p).with_suffix(""))
        if stem.endswith(suffix):
            return mid
    return None


def rebuild_reference_edges(conn: sqlite3.Connection, root: Path) -> dict:
    """Second pass: (re)build 'calls' and 'imports' edges among ACTIVE sources."""
    sources = conn.execute("SELECT id, path FROM sources WHERE superseded_by IS NULL ORDER BY id").fetchall()
    conn.execute(
        "DELETE FROM edges WHERE kind IN ('calls', 'imports') AND src IN"
        " (SELECT sym.id FROM symbols sym JOIN sources s ON s.id = sym.source_id WHERE s.superseded_by IS NULL)"
    )
    symbols_by_name: dict[str, list] = {}
    module_sym: dict[int, int] = {}
    modules_by_key: dict[str, list[int]] = {}
    paths: dict[str, int] = {}
    sym_rows = conn.execute(
        "SELECT sym.id, sym.source_id, sym.name, sym.kind, sym.file FROM symbols sym"
        " JOIN sources s ON s.id = sym.source_id WHERE s.superseded_by IS NULL"
    ).fetchall()
    for r in sym_rows:
        if r["kind"] == "module":
            module_sym[r["source_id"]] = r["id"]
            paths[r["file"]] = r["id"]
            for key in _module_candidates(r["file"]):
                modules_by_key.setdefault(key, []).append(r["id"])
        else:
            symbols_by_name.setdefault(r["name"], []).append(r)
    active_ids = {r["id"] for r in sym_rows}
    stats = {"calls": 0, "imports": 0}
    for src in sources:
        rel = src["path"]
        lang = detect_lang(rel)
        if lang in (None, "prose"):
            continue
        full = root / rel
        try:
            if has_symlink_component(root, rel) or not full.is_file():
                continue
            data = full.read_bytes()
        except OSError:
            continue
        if is_binary(data):
            continue
        facts = extract(TextDoc(data.decode("utf-8")), rel, lang)
        by_sig = {}
        for r in conn.execute("SELECT id, name, kind, line FROM symbols WHERE source_id = ?", (src["id"],)):
            by_sig.setdefault((r["name"], r["kind"], r["line"]), r["id"])
        key_to_db = {0: module_sym.get(src["id"])}
        for s in facts.symbols:
            sid = by_sig.get((s.name, s.kind, s.line))
            if sid is not None:
                key_to_db[s.key] = sid
        seen: set = set()

        def add_edge(frm, t, kind):
            if frm is None or t is None or t == frm or t not in active_ids or (frm, t, kind) in seen:
                return
            seen.add((frm, t, kind))
            conn.execute("INSERT OR IGNORE INTO edges(src, dst, kind) VALUES (?, ?, ?)", (frm, t, kind))
            stats[kind] += 1

        for from_key, name, kind, hint in facts.refs:
            frm = key_to_db.get(from_key if from_key is not None else 0) or module_sym.get(src["id"])
            if kind == "imports":
                if hint == "from":
                    mod_ref, _, member = name.rpartition(".")
                    mod_id = _resolve_module(mod_ref, rel, modules_by_key, paths) if mod_ref.strip(".") else None
                    if mod_id is not None:
                        mod_src = next((sid for sid, mid in module_sym.items() if mid == mod_id), None)
                        members = [r["id"] for r in symbols_by_name.get(member, []) if r["source_id"] == mod_src]
                        for t in members or [mod_id]:
                            add_edge(frm, t, "imports")
                    else:
                        sub = _resolve_module(name, rel, modules_by_key, paths)
                        if sub is not None:
                            add_edge(frm, sub, "imports")
                else:
                    add_edge(frm, _resolve_module(name, rel, modules_by_key, paths), "imports")
            else:
                cands = [r for r in symbols_by_name.get(name, []) if r["kind"] != "variable"]
                same = [r for r in cands if r["source_id"] == src["id"]]
                for r in (same if same else cands)[:MAX_SYMBOLS_PER_NAME]:
                    add_edge(frm, r["id"], "calls")
    return stats


def _supersede_removed(conn, root: Path, seen: set[str], stats: IngestStats) -> None:
    """Files that vanished from disk: supersede the active row with a tombstone version (0 chunks)."""
    for r in conn.execute("SELECT id, path, topic FROM sources WHERE superseded_by IS NULL").fetchall():
        if r["path"] in seen or detect_lang(r["path"]) is None:
            continue
        full = root / r["path"]
        if full.exists() or os.path.islink(full):
            continue
        cur = conn.execute(
            "INSERT INTO sources(path, topic, content_hash, byte_size, extractor_version, superseded_by)"
            " VALUES (?, 'deleted', ?, 0, ?, ?)",
            (r["path"], "deleted:" + str(r["id"]), EXTRACTOR_VERSION, r["id"]),
        )
        tomb = int(cur.lastrowid)
        conn.execute("UPDATE sources SET superseded_by = ? WHERE id = ?", (tomb, r["id"]))
        conn.execute("UPDATE sources SET superseded_by = NULL WHERE id = ?", (tomb,))
        stats.removed += 1


def ingest_repo(
    conn: sqlite3.Connection,
    repo_dir: str | os.PathLike,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_chunk_lines: int = 60,
    chunk_overlap: int = 8,
    topic: str | None = None,
    license_note: str | None = None,
    detect_removed: bool = True,
    force: bool = False,
    use_ctags: bool | None = None,
) -> IngestStats:
    root = resolve_root(repo_dir)
    ctags_on = (ctags_path() is not None) if use_ctags is None else (use_ctags and ctags_path() is not None)
    stats = IngestStats()
    seen: set[str] = set()
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        kept = []
        for d in sorted(dirnames):
            if d in SKIP_DIRS:
                continue
            full_d = Path(dirpath) / d
            if os.path.islink(full_d):
                stats.skipped.append((full_d.relative_to(root).as_posix() + "/", "symlink"))
                continue
            kept.append(d)
        dirnames[:] = kept
        for fn in sorted(filenames):
            rel = (Path(dirpath) / fn).relative_to(root).as_posix()
            if detect_lang(rel) is not None:
                files.append(rel)

    for rel in files:
        stats.scanned += 1
        try:
            rel = normalize_rel_path(rel)
        except ValueError as e:
            stats.skipped.append((rel, f"bad_path: {e}"))
            continue
        full = root / rel
        if has_symlink_component(root, rel):
            stats.skipped.append((rel, "symlink"))
            seen.add(rel)
            continue
        try:
            st = full.stat()
        except OSError as e:
            stats.skipped.append((rel, f"stat_error: {e.__class__.__name__}"))
            seen.add(rel)
            continue
        if not stat.S_ISREG(st.st_mode):
            stats.skipped.append((rel, "not_regular_file"))
            seen.add(rel)
            continue
        if st.st_size > max_file_bytes:
            stats.skipped.append((rel, f"too_large: {st.st_size} > {max_file_bytes}"))
            seen.add(rel)
            continue
        active = _active_source(conn, rel)
        # Fast skip: unchanged (mtime, size) on the active row -> no read, no SHA-256.
        if (
            not force and active and active["extractor_version"] == EXTRACTOR_VERSION
            and not active["reindex_needed"] and active["topic"] != "deleted"
            and active["source_mtime"] == int(st.st_mtime) and active["byte_size"] == st.st_size
        ):
            seen.add(rel)
            stats.unchanged += 1
            stats.fast_skipped += 1
            continue
        data = full.read_bytes()
        if is_binary(data):
            stats.skipped.append((rel, "binary"))
            seen.add(rel)
            continue
        seen.add(rel)
        h = sha256_hex(data)
        if not force and active and active["content_hash"] == h and active["extractor_version"] == EXTRACTOR_VERSION:
            stats.unchanged += 1
            # refresh stat signature so the next run can fast-skip (e.g. touch without content change)
            conn.execute(
                "UPDATE sources SET reindex_needed = 0, source_mtime = ?, byte_size = ? WHERE id = ?",
                (int(st.st_mtime), len(data), active["id"]),
            )
            continue
        doc = TextDoc(data.decode("utf-8"))
        lang = detect_lang(rel)
        facts = extract(doc, rel, lang)
        if ctags_on and lang not in ("python", "prose", None):
            tags = ctags_symbols(full)
            if tags:
                facts = merge_ctags(facts, tags, doc)
                stats.ctags_files += 1
        conn.execute("BEGIN IMMEDIATE")
        try:
            if active:
                # Insert the new version pre-marked as superseded by the old row so the partial unique
                # index on active paths is never violated; activate it after superseding the old row.
                new_id = _insert_source(conn, rel, h, len(data), int(st.st_mtime), topic, license_note, active["id"])
                _write_content(conn, new_id, rel, doc, facts, max_chunk_lines, chunk_overlap)
                conn.execute("UPDATE sources SET superseded_by = ? WHERE id = ?", (new_id, active["id"]))
                conn.execute("UPDATE sources SET superseded_by = NULL WHERE id = ?", (new_id,))
                # new chunks were inserted while the new source was marked superseded -> index now
                conn.execute("INSERT INTO chunks_fts(rowid, text) SELECT id, text FROM chunks WHERE source_id = ?", (new_id,))
                stats.updated += 1
            else:
                new_id = _insert_source(conn, rel, h, len(data), int(st.st_mtime), topic, license_note, None)
                _write_content(conn, new_id, rel, doc, facts, max_chunk_lines, chunk_overlap)
                stats.added += 1
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    conn.execute("BEGIN IMMEDIATE")
    try:
        if detect_removed:
            _supersede_removed(conn, root, seen, stats)
        stats.edges = rebuild_reference_edges(conn, root)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return stats
