# 51-semindexer

Project home for **sem-index** — full + semantic index and citation-first
search over every book (PDF/EPUB) and document (Markdown/TXT/RST) in a
folder tree. Built for coding/design agents: citation-first search across all
of them, with hybrid BM25 + semantic (ollama) ranking.

Python 3.12 project initialized with [mise](https://mise.jdx.dev/) + [uv](https://docs.astral.sh/uv/).

## Quick start

```bash
mise trust     # allow mise.toml to run (once)
mise install   # install python, uv, ruff
mise run install  # install dependencies from pyproject.toml
```

## Structure

- `mise.toml` — tool versions, environment, tasks
- `pyproject.toml` — project metadata, dependencies (uv + setuptools)
- `src/sem_index/` — the sem-index package (see below)
- `debian/` — Debian packaging for the `.deb` (see below)
- `.envrc` — direnv: loads the environment on cd

## Commands

| Task | Command |
|------|---------|
| Install deps | `mise run install` |
| Build package | `mise run build` |
| Lint | `mise run lint` |
| Format | `mise run fmt` |
| Run CLI | `mise run run` |
| Shell with env | `mise shell` |
| Run arbitrary cmd | `mise exec -- <cmd>` |

## Adding dependencies

```bash
mise run add pandas        # runtime dep (uv add)
mise run add-dev pytest    # dev dep (uv add --dev)
```

## Usage

```bash
sem-index doctor      # check tools, install missing ones (pass --no-install)
sem-index all         # doctor + build + index + embed
sem-index build       # extract text for new/changed sources
sem-index index       # chunk + FTS5 full-text index
sem-index embed       # semantic embeddings via ollama (incremental)
sem-index search "query" [-k N] [--folder F] [--mode hybrid|fts|semantic] [--json]
sem-index list
sem-index stats
```

The indexed tree defaults to the current working directory. Pass `--root PATH`
or set `SEMINDEX_ROOT` to index a different folder.

## Outputs (in <root>/sem-index/)

- `text/<folder>/<slug>.md` — extracted text with page/section markers
- `catalog.json` — manifest of sources and chunks
- `chunks.db` — SQLite FTS5 (full-text)
- `vectors.db` — SQLite semantic vectors (ollama nomic-embed-text)

Outputs are derived data: safe to delete `sem-index/` and rebuild.

## Requirements

- `pdftotext` (poppler-utils) for PDFs
- `pandoc` for EPUBs
- `numpy` (installed automatically)
- `ollama` with the `nomic-embed-text` model for semantic search

## Debian package

The project ships a `debian/` packaging set (pybuild + setuptools). Build:

```bash
dpkg-buildpackage -us -uc -b
```

This produces `../sem-index_1.0.0_all.deb`. Install with:

```bash
sudo apt install ./sem-index_1.0.0_all.deb
```

This provides the `sem-index` command (and the `sem_index` Python package).
