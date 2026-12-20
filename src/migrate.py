"""Carry non-text state from an old store into a freshly ingested one.

A full re-ingest rebuilds every text chunk from the books, but two things in a
store are not rebuilt by `ingest`:
  - figure descriptions (kind="figure"): written by a local vision model, which
    takes hours to redo. Their vectors, text and metadata are copied as-is
    (same embedding model, so the vectors are valid in the new store).
  - state files: the dedup exclude list, and the figure caption cache +
    manifest (so a later `cli.py figures` run skips books already done).
"""
import shutil
from pathlib import Path

import chromadb

from src.ingest import _upsert_batched, get_collection

STATE_FILES = ["excluded_sources.json", "figures_manifest.json"]
STATE_DIRS = ["figures"]
_PAGE = 1000


def copy_state_files(old_path, cfg):
    """Copy the exclude list (needed BEFORE ingest, so excluded books are
    skipped; never overwritten) and the figure caption cache + manifest
    (refreshed on every run, so captions made in the old store later are
    carried over too)."""
    old, new = Path(old_path), Path(cfg.chroma_path)
    new.mkdir(parents=True, exist_ok=True)
    for f in STATE_FILES:
        refresh = f.startswith("figures")
        if (old / f).exists() and (refresh or not (new / f).exists()):
            shutil.copy2(old / f, new / f)
            print(f"copied {f}")
    for d in STATE_DIRS:
        if (old / d).is_dir():
            shutil.copytree(old / d, new / d, dirs_exist_ok=True)
            print(f"copied {d}/")


def copy_figures(old_path, cfg, collection_name=None):
    """Copy every kind="figure" entry (vector + text + metadata) from the old
    store's collection into cfg's collection. Idempotent (upsert by id)."""
    src = chromadb.PersistentClient(path=str(old_path)).get_collection(
        collection_name or cfg.collection_name)
    _, dst = get_collection(cfg)
    n, off = 0, 0
    while True:
        got = src.get(where={"kind": "figure"}, limit=_PAGE, offset=off,
                      include=["embeddings", "documents", "metadatas"])
        ids = got.get("ids") or []
        if not ids:
            break
        _upsert_batched(dst, ids, [list(map(float, e)) for e in got["embeddings"]],
                        got["documents"], got["metadatas"])
        n += len(ids)
        off += _PAGE
    print(f"copied {n} figure entries; new store holds {dst.count()} vectors")
    return n
