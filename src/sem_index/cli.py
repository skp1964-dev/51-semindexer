#!/usr/bin/env python3
"""Sem-index — full + semantic index over the books and documents in this folder hierarchy.

Built for coding/design agents: citation-first search across every book
(PDF/EPUB) and document (Markdown/TXT/RST) in this folder tree.

Usage:
    sem-index doctor [--no-install]  # check tools, install missing ones (default)
    sem-index all                    # doctor + build + index + embed
    sem-index build                  # extract text for new/changed sources
    sem-index index                  # chunk + FTS5 full-text index
    sem-index embed                  # semantic embeddings via ollama (incremental)
    sem-index search "query" [-k N] [--folder F] [--mode hybrid|fts|semantic] [--json]
    sem-index list
    sem-index stats

The indexed tree defaults to the current working directory; pass --root PATH
or set SEMINDEX_ROOT to index a different folder.

Outputs (all in sem-index/):
    text/<folder>/<slug>.md   extracted text, page/section markers
    catalog.json              manifest of sources and chunks
    chunks.db                 SQLite FTS5 (full-text)
    vectors.db                SQLite semantic vectors (ollama nomic-embed-text)

Detects and installs missing tools: poppler-utils (pdftotext), pandoc (EPUB),
numpy, ollama (external), ollama model nomic-embed-text. Pass --install is
default; --no-install disables all install attempts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "sem-index"
TEXT_DIR = OUT / "text"
CATALOG = OUT / "catalog.json"
DB = OUT / "chunks.db"
VDB = OUT / "vectors.db"


def set_root(root):
    """Point the index at the given folder tree (default: current directory)."""
    global ROOT, OUT, TEXT_DIR, CATALOG, DB, VDB
    ROOT = Path(root).expanduser().resolve()
    OUT = ROOT / "sem-index"
    TEXT_DIR = OUT / "text"
    CATALOG = OUT / "catalog.json"
    DB = OUT / "chunks.db"
    VDB = OUT / "vectors.db"
SKIP_DIRS = {"index", "sem-index", ".git", ".codegraph", "graphify-out", "__pycache__"}

CHUNK_SIZE = 1400
BOOK_EXTS = {".pdf", ".epub"}
DOC_EXTS = {".md", ".txt", ".rst"}
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_BATCH = 32

SITE_RE = re.compile(r"\s*\((?:z-library\.sk|1lib\.sk|z-lib\.sk|z-lib\.[a-z]+|libgen|annas-archive)[^)]*\)", re.I)
ISBN_RE = re.compile(r"[_\s-]*(?:97[89][-\s]?\d[\d\s-]{8,16}|B0[A-Z0-9]{8})")
YEAR_RE = re.compile(r"_?(?:19|20)\d{2}_?")
NOISE_RE = re.compile(r"\s{2,}|\s+([,.;:)])")
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
PAGE_MARKER_RE = re.compile(r"<!-- page (\d+) -->")
DOC_MARKER_RE = re.compile(r"<!-- section line (\d+) -->")


# ---------------------------------------------------------------- tools

def run(cmd: list[str], timeout: int = 900) -> tuple[bool, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           errors="replace")
        return r.returncode == 0, (r.stdout or "") + (r.stderr or "")
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return False, str(e)


def has_cmd(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def have_numpy() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def ollama_models() -> list[str]:
    try:
        req = urllib.request.Request(OLLAMA_URL + "/api/tags")
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.load(r)
        return [m.get("name", "") for m in data.get("models", [])]
    except Exception:
        return []


def doctor(install: bool = True) -> dict:
    """Check every required tool; install the ones that are missing."""
    status: dict = {}

    def check(name, present, remedy, installer):
        if present:
            status[name] = "ok"
            print(f"  ✓ {name}")
            return
        if install:
            print(f"  … {name} missing — installing ({remedy})")
            ok, out = installer()
            if ok:
                print(f"  ✓ {name} installed")
                status[name] = "installed"
            else:
                print(f"  ✗ {name}: install failed — {remedy}")
                if out:
                    print("    " + out.replace("\n", "\n    ")[:600])
                status[name] = "missing"
        else:
            print(f"  ✗ {name} missing — {remedy}")
            status[name] = "missing"

    print("doctor — checking required tools")
    check("pdftotext", has_cmd("pdftotext"),
          "apt-get install poppler-utils",
          lambda: run(["sudo", "-n", "apt-get", "install", "-y", "poppler-utils"], timeout=1800))
    check("pandoc", has_cmd("pandoc"),
          "apt-get install pandoc",
          lambda: run(["sudo", "-n", "apt-get", "install", "-y", "pandoc"], timeout=1800))
    check("numpy", have_numpy(),
          "pip install numpy",
          lambda: run([sys.executable, "-m", "pip", "install", "--quiet", "numpy"], timeout=900))
    check("ollama", has_cmd("ollama"),
          "https://ollama.com/download/linux (install script)",
          lambda: run(["bash", "-c", "curl -fsSL https://ollama.com/install.sh | bash"], timeout=1800))

    if status.get("ollama") in ("ok", "installed"):
        models = ollama_models()
        if any(m.split(":")[0] == EMBED_MODEL for m in models):
            print(f"  ✓ ollama model {EMBED_MODEL}")
            status["ollama-model"] = "ok"
        else:
            if install:
                print(f"  … pulling {EMBED_MODEL} (ollama pull)")
                ok, _ = run(["ollama", "pull", EMBED_MODEL], timeout=3600)
                status["ollama-model"] = "installed" if ok else "missing"
                print("  ✓ pulled" if ok else "  ✗ pull failed — run: ollama pull " + EMBED_MODEL)
            else:
                print(f"  ✗ ollama model {EMBED_MODEL} missing — run: ollama pull {EMBED_MODEL}")
                status["ollama-model"] = "missing"
    else:
        status["ollama-model"] = "missing"

    print()
    missing = [k for k, v in status.items() if v == "missing"]
    if missing:
        print("doctor: missing after install attempt: " + ", ".join(missing))
        print("→ build/search still work for full-text; semantic search needs the semantic extra.")
    else:
        print("doctor: all required tools present")
    return status


# ---------------------------------------------------------------- sources

def sources() -> list[dict]:
    items = []
    for root, dirs, files in os.walk(ROOT):
        rel_root = Path(root).relative_to(ROOT)
        if any(p in SKIP_DIRS for p in rel_root.parts):
            continue
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            p = Path(root) / f
            ext = p.suffix.lower()
            if ext in BOOK_EXTS or ext in DOC_EXTS:
                rel = str(p.relative_to(ROOT))
                try:
                    st = p.stat()
                    size, mtime = st.st_size, st.st_mtime
                except OSError:
                    continue
                items.append({
                    "path": rel,
                    "folder": rel_root.name if rel_root.parts != () else "(root)",
                    "ext": ext.lstrip("."),
                    "kind": "book" if ext in BOOK_EXTS else "doc",
                    "mtime": mtime,
                    "size": size,
                })
    return sorted(items, key=lambda x: (x["folder"], x["path"]))


def slugify(stem: str) -> str:
    name = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    name = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return name[:100] or "untitled"


def clean_title(stem: str) -> str:
    t = SITE_RE.sub("", stem)
    t = ISBN_RE.sub("", t)
    t = YEAR_RE.sub(" ", t)
    t = t.replace("_", " ").replace("—", " ")
    t = NOISE_RE.sub(r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip(" -,_()")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- extraction

def extract_pdf(src: Path) -> list[tuple[int, str]]:
    ok, out = run(["pdftotext", "-layout", "-enc", "UTF-8", str(src), "-"], timeout=600)
    if not ok or not out.strip():
        raise RuntimeError(f"pdftotext failed for {src.name}: {out[:200]}")
    pages = out.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return [(i + 1, p) for i, p in enumerate(pages) if p.strip()]


def extract_epub(src: Path) -> list[tuple[int, str]]:
    ok, out = run(["pandoc", "-f", "epub", "-t", "gfm", str(src)], timeout=600)
    if not ok or not out.strip():
        raise RuntimeError(f"pandoc failed for {src.name}: {out[:200]}")
    return [(1, out)]


def extract_doc(src: Path) -> list[tuple[int, str]]:
    text = src.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    sections: list[tuple[int, str]] = []
    cur_line, cur_parts = 1, []

    def flush():
        body = "\n".join(cur_parts).strip()
        if body:
            sections.append((cur_line, body))

    for i, line in enumerate(lines, 1):
        m = HEADING_RE.match(line)
        if m and i > 1:
            flush()
            cur_line, cur_parts = i, [line]
        else:
            cur_parts.append(line)
    flush()
    return sections


def clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\x0c", "\n")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{4,}", "\n\n\n", s)
    return s.strip()


def extract_source(item: dict) -> dict:
    src = ROOT / item["path"]
    ext = item["ext"]
    if ext == "pdf":
        pages = extract_pdf(src)
    elif ext == "epub":
        pages = extract_epub(src)
    else:
        pages = extract_doc(src)
    pages = [(n, clean_text(t)) for n, t in pages]
    pages = [(n, t) for n, t in pages if t]
    title = clean_title(src.stem) if item["kind"] == "book" else src.stem
    return {"title": title, "pages": pages, "kind": item["kind"]}


# ---------------------------------------------------------------- storage

def load_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_catalog(catalog: dict) -> None:
    CATALOG.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")


def md_rel_for(key: str, folder: str) -> str:
    return f"text/{folder}/{key}.md"


# ---------------------------------------------------------------- build

def cmd_build() -> dict:
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = load_json(CATALOG, {})
    srcs = sources()
    print(f"found {len(srcs)} sources ({sum(1 for s in srcs if s['kind']=='book')} books, "
          f"{sum(1 for s in srcs if s['kind']=='doc')} documents)")
    changed = []
    for item in srcs:
        key = slugify(Path(item["path"]).stem)
        src = ROOT / item["path"]
        digest = sha256_file(src)
        prev = catalog.get(item["path"])
        if prev and prev.get("hash") == digest and prev.get("mtime") == item["mtime"]:
            continue
        try:
            data = extract_source(item)
        except Exception as e:
            print(f"  FAIL {item['path']}: {e}")
            continue
        md_rel = md_rel_for(key, item["folder"])
        md_path = OUT / md_rel
        md_path.parent.mkdir(parents=True, exist_ok=True)
        kind = item["kind"]
        body_parts = []
        for n, page in data["pages"]:
            if kind == "book":
                body_parts.append(f"<!-- page {n} -->\n\n{page}")
            else:
                body_parts.append(f"<!-- section line {n} -->\n\n{page}")
        body = "\n\n".join(body_parts)
        front = (
            "---\n"
            f"title: {json.dumps(data['title'])}\n"
            f"folder: {item['folder']}\n"
            f"source: {json.dumps(item['path'])}\n"
            f"kind: {kind}\n"
            f"format: {item['ext']}\n"
            "---\n\n"
        )
        md_path.write_text(front + body + "\n", encoding="utf-8")
        catalog[item["path"]] = {
            "id": key, "title": data["title"], "folder": item["folder"],
            "source": item["path"], "kind": kind, "format": item["ext"],
            "md": md_rel, "sections": len(data["pages"]),
            "chars": len(body), "mtime": item["mtime"], "hash": digest,
        }
        changed.append(item["path"])
        print(f"  ok  {item['folder']}/{key}  ({len(data['pages'])} sections, {len(body)//1000}k chars)")
    live = {s["path"] for s in srcs}
    removed = [k for k in list(catalog) if k not in live]
    for k in removed:
        catalog.pop(k)
        print(f"  pruned {k}")
    write_catalog(catalog)
    return {"catalog": catalog, "changed": changed}


# ---------------------------------------------------------------- index

def cmd_index() -> None:
    catalog = load_json(CATALOG, {})
    if not catalog:
        sys.exit("catalog.json missing/empty — run: sem-index build")
    OUT.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(DB)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            slug TEXT NOT NULL,
            folder TEXT NOT NULL,
            title TEXT NOT NULL,
            section INTEGER NOT NULL,
            kind TEXT NOT NULL,
            text TEXT NOT NULL
        )""")
    con.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            text, content='chunks', content_rowid='id', tokenize='porter unicode61'
        )""")

    for src_path, meta in catalog.items():
        md_path = OUT / meta["md"]
        if not md_path.exists():
            continue
        old_ids = [r[0] for r in con.execute("SELECT id FROM chunks WHERE source=?", (src_path,))]
        con.executemany(
            "INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', ?, (SELECT text FROM chunks WHERE id=?))",
            [(i, i) for i in old_ids],
        )
        con.execute("DELETE FROM chunks WHERE source=?", (src_path,))

        body = md_path.read_text(encoding="utf-8", errors="replace")
        body = body.split("---\n", 2)[-1]
        kind = meta["kind"]
        pattern = PAGE_MARKER_RE if kind == "book" else DOC_MARKER_RE
        segments: list[tuple[int, str]] = []
        cur, parts = 1, []
        for line in body.splitlines():
            m = pattern.match(line)
            if m:
                if "\n".join(parts).strip():
                    segments.append((cur, "\n".join(parts)))
                cur, parts = int(m.group(1)), []
            else:
                parts.append(line)
        if "\n".join(parts).strip():
            segments.append((cur, "\n".join(parts)))

        new_rows = []
        for n, seg in segments:
            units = [p for p in re.split(r"\n\s*\n", clean_text(seg)) if p.strip()]
            buf, buf_len = [], 0
            for para in units:
                if buf_len + len(para) > CHUNK_SIZE and buf:
                    new_rows.append((src_path, meta["id"], meta["folder"], meta["title"], n, kind, "\n\n".join(buf)))
                    buf, buf_len = [para], len(para)
                    continue
                buf.append(para)
                buf_len += len(para) + 2
            if buf:
                new_rows.append((src_path, meta["id"], meta["folder"], meta["title"], n, kind, "\n\n".join(buf)))
        con.executemany(
            "INSERT INTO chunks (source, slug, folder, title, section, kind, text) VALUES (?,?,?,?,?,?,?)",
            new_rows,
        )
        con.execute(
            "INSERT INTO chunks_fts(rowid, text) SELECT id, text FROM chunks WHERE source=?",
            (src_path,),
        )
    con.commit()
    total = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    con.close()
    print(f"chunks.db: {total} chunks indexed")


# ---------------------------------------------------------------- embed

def embed_texts(texts, batch=EMBED_BATCH):
    vectors = []
    for i in range(0, len(texts), batch):
        body = json.dumps({"model": EMBED_MODEL, "input": texts[i:i + batch]}).encode("utf-8")
        req = urllib.request.Request(OLLAMA_URL + "/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)
        vectors.extend(data["embeddings"])
        done = min(i + batch, len(texts))
        if done % 256 < batch:
            print(f"    {done}/{len(texts)} embedded")
    return vectors


def vec_connect():
    con = sqlite3.connect(VDB)
    con.execute(
        "CREATE TABLE IF NOT EXISTS vec ("
        "chunk_id INTEGER PRIMARY KEY, source TEXT, slug TEXT, folder TEXT, section INTEGER, "
        "title TEXT, kind TEXT, text TEXT, vector BLOB NOT NULL)"
    )
    return con


def cmd_embed() -> None:
    import numpy as np
    if not DB.exists():
        sys.exit("chunks.db not found — run: sem-index index")
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT id, source, slug, folder, section, title, kind, text FROM chunks ORDER BY id").fetchall()
    con.close()
    if not rows:
        sys.exit("chunks.db is empty — run index first")
    vcon = vec_connect()
    known = {r[0] for r in vcon.execute("SELECT chunk_id FROM vec")}
    live = {r[0] for r in rows}
    stale = known - live
    if stale:
        vcon.executemany("DELETE FROM vec WHERE chunk_id=?", [(s,) for s in stale])
        vcon.commit()
    missing = [r for r in rows if r[0] not in known]
    print(f"{len(rows)} chunks, {len(rows) - len(missing)} already embedded, {len(missing)} to embed")
    if missing:
        vecs = embed_texts([r[7] for r in missing])
        vcon.executemany(
            "INSERT OR REPLACE INTO vec (chunk_id, source, slug, folder, section, title, kind, text, vector) VALUES (?,?,?,?,?,?,?,?,?)",
            [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], np.array(v, dtype=np.float32).tobytes())
             for r, v in zip(missing, vecs, strict=True)],
        )
        vcon.commit()
    total = vcon.execute("SELECT count(*) FROM vec").fetchone()[0]
    vcon.close()
    print(f"vectors.db: {total} vectors ({EMBED_MODEL})")


# ---------------------------------------------------------------- search

def snippet_of(text, n=280):
    s = re.sub(r"\s+", " ", text).strip()
    return s[:n] + (" …" if len(s) > n else "")


def semantic_scores(query, k2, folder=None):
    import numpy as np
    vcon = vec_connect()
    rows = vcon.execute(
        "SELECT chunk_id, source, slug, folder, section, title, kind, text, vector FROM vec"
        + (" WHERE folder=?" if folder else ""),
        (folder,) if folder else (),
    ).fetchall()
    vcon.close()
    if not rows:
        return []
    q = np.array(embed_texts([query])[0], dtype=np.float32)
    q /= np.linalg.norm(q)
    hits = []
    for chunk_id, source, slug, fld, sec, title, kind, text, blob in rows:
        v = np.frombuffer(blob, dtype=np.float32)
        n = np.linalg.norm(v)
        if n == 0:
            continue
        hits.append((float(q @ v / n), chunk_id, source, slug, fld, sec, title, kind, text))
    hits.sort(key=lambda h: -h[0])
    return hits[:k2]


def cmd_search(query, k=8, folder=None, mode="hybrid", as_json=False) -> None:
    if not DB.exists():
        sys.exit("chunks.db not found — run: sem-index all")
    con = sqlite3.connect(DB)

    fts_hits = []
    if mode != "semantic":
        sql = """
            SELECT c.id, c.title, c.folder, c.section, c.slug, c.kind, c.source,
                   snippet(chunks_fts, 0, '**', '**', ' … ', 24) AS snip,
                   bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
        """
        params: list = [query]
        if folder:
            sql += " AND c.folder = ?"
            params.append(folder)
        sql += " ORDER BY rank LIMIT ?"
        params.append(k * 3)
        try:
            fts_rows = con.execute(sql, params).fetchall()
        except sqlite3.OperationalError as e:
            sys.exit(f"bad query: {e}")
        fts_hits = [
            {"id": r[0], "title": r[1], "folder": r[2], "section": r[3],
             "slug": r[4], "kind": r[5], "source": r[6],
             "snip": re.sub(r"\s+", " ", r[7]).strip()}
            for r in fts_rows
        ]

    sem_hits = []
    if mode in ("hybrid", "semantic"):
        if VDB.exists():
            sem_hits = [
                {"id": cid, "title": t, "folder": f, "section": sec,
                 "slug": s, "kind": kind, "source": src,
                 "snip": snippet_of(txt), "score": sc}
                for sc, cid, src, s, f, sec, t, kind, txt in semantic_scores(query, k * 3, folder)
            ]
        else:
            print("note: vectors.db missing — run: sem-index embed")

    if mode == "fts":
        merged = fts_hits
    elif mode == "semantic":
        merged = sem_hits
    else:
        rrf: dict = {}
        for rank, hit in enumerate(fts_hits, 1):
            rrf.setdefault(hit["id"], {**hit, "score": 0.0, "tags": []})["score"] += 1 / (60 + rank)
            rrf[hit["id"]]["tags"].append("fts")
        for rank, hit in enumerate(sem_hits, 1):
            rrf.setdefault(hit["id"], {**hit, "score": 0.0, "tags": []})["score"] += 1 / (60 + rank)
            rrf[hit["id"]]["tags"].append("sem")
        merged = sorted(rrf.values(), key=lambda h: -h["score"])

    if as_json:
        print(json.dumps({
            "query": query,
            "hits": [{
                "title": h["title"], "folder": h["folder"], "section": h["section"],
                "kind": h["kind"], "source": h["source"],
                "cite": f"{h['source']} § {h['section']}",
                "snip": h["snip"],
                **({"score": h["score"]} if h.get("score") is not None else {}),
                **({"tags": h.get("tags")} if h.get("tags") else {}),
            } for h in merged[:k]],
        }, indent=2, ensure_ascii=False))
        return

    if not merged:
        print("no results")
        return
    for i, hit in enumerate(merged[:k], 1):
        tags = hit.get("tags")
        tag_str = f"  [{' + '.join(tags)}]" if tags else ""
        kind_label = "book" if hit["kind"] == "book" else "doc"
        print(f"{i}. {hit['title']}  [{hit['folder']}]  {kind_label} — {hit['source']} § {hit['section']}{tag_str}")
        print(f"   {hit['snip']}")
        print()


# ---------------------------------------------------------------- list / stats

def cmd_list() -> None:
    catalog = load_json(CATALOG, {})
    by_folder: dict[str, list] = {}
    for m in catalog.values():
        by_folder.setdefault(m["folder"], []).append(m)
    for folder in sorted(by_folder):
        items = sorted(by_folder[folder], key=lambda x: x["title"].lower())
        print(f"{folder}/  ({len(items)})")
        for m in items:
            print(f"  {m['title']}  [{m['kind']} · {m['format']} · {m['sections']} sections]")
    print(f"\n{len(catalog)} sources total")


def cmd_stats() -> None:
    catalog = load_json(CATALOG, {})
    books = sum(1 for m in catalog.values() if m["kind"] == "book")
    docs = sum(1 for m in catalog.values() if m["kind"] == "doc")
    chars = sum(m["chars"] for m in catalog.values())
    lines = sum(m["sections"] for m in catalog.values())
    total_chunks = 0
    total_vecs = 0
    if DB.exists():
        total_chunks = sqlite3.connect(DB).execute("SELECT count(*) FROM chunks").fetchone()[0]
    if VDB.exists():
        total_vecs = sqlite3.connect(VDB).execute("SELECT count(*) FROM vec").fetchone()[0]
    print(f"sources:   {len(catalog)} ({books} books, {docs} documents)")
    print(f"sections:  {lines}")
    print(f"chars:     {chars:,}")
    print(f"chunks:    {total_chunks:,}")
    print(f"vectors:   {total_vecs:,}")
    if total_chunks and total_vecs == total_chunks:
        print("status:    semantic index complete")
    elif total_chunks and total_vecs < total_chunks:
        print("status:    semantic index partial — run: sem-index embed")
    elif total_chunks == 0:
        print("status:    no index yet — run: sem-index all")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="Sem-index: full + semantic index for coding/design agents.")
    ap.add_argument("command", nargs="?", default="all",
                    choices=["doctor", "build", "index", "embed", "search", "list", "stats", "all"])
    ap.add_argument("query", nargs="*", help="search query (for search)")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--folder", default=None, help="restrict to one topic folder")
    ap.add_argument("--mode", choices=["hybrid", "fts", "semantic"], default="hybrid")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--no-install", action="store_true", help="do not attempt to install missing tools")
    ap.add_argument("--root", default=None,
                    help="folder tree to index (default: current directory, or SEMINDEX_ROOT)")
    args = ap.parse_args()
    set_root(args.root or os.environ.get("SEMINDEX_ROOT") or Path.cwd())

    if args.command == "doctor":
        doctor(install=not args.no_install)
        return

    if args.command in ("all", "build", "embed"):
        status = doctor(install=not args.no_install)
        missing = [t for t, v in status.items() if v == "missing"]
    else:
        missing = []

    if args.command == "all":
        cmd_build()
        cmd_index()
        if "ollama" not in missing and "ollama-model" not in missing:
            cmd_embed()
        else:
            print("skipping embed (semantic dependency missing or --no-install)")
        cmd_stats()
        return

    if args.command == "build":
        if "pdftotext" in missing and any(s["ext"] == "pdf" for s in sources()):
            print("hint: pdftotext missing — PDFs will not extract; fix with: sudo apt-get install poppler-utils")
        cmd_build()
    elif args.command == "index":
        cmd_index()
    elif args.command == "embed":
        if "ollama" in missing:
            sys.exit("ollama missing — https://ollama.com")
        if "ollama-model" in missing:
            sys.exit(f"ollama model {EMBED_MODEL} missing — run: ollama pull {EMBED_MODEL}")
        cmd_embed()
    elif args.command == "search":
        if not args.query:
            ap.error("search requires a query")
        cmd_search(" ".join(args.query), k=args.k, folder=args.folder, mode=args.mode, as_json=args.json)
    elif args.command == "list":
        cmd_list()
    elif args.command == "stats":
        cmd_stats()


if __name__ == "__main__":
    main()
