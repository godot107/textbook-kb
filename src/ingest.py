"""Ingest pipeline: walk PDFs/EPUBs -> extract -> chunk -> embed -> upsert into Chroma.

Resumable: a manifest records each file's mtime+size, so re-running only
processes new or changed books.
"""
import glob
import hashlib
import json
import os
from pathlib import Path

import chromadb
from tqdm import tqdm

from src.chunk import Chunker
from src.embed import Embedder
from src.extract import BOOK_EXTS, extract_book


def _fingerprint(path):
    st = os.stat(path)
    return f"{int(st.st_mtime)}:{st.st_size}"


def _doc_id(rel_path, idx):
    h = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16]
    return f"{h}:{idx}"


def _dedup_chunks(chunks):
    """Drop exact-duplicate chunks within a book (repeated headers/boilerplate
    that PDF extraction can emit), preserving order."""
    seen, out = set(), []
    for c in chunks:
        h = hashlib.sha1(c["text"].encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(c)
    return out


def get_collection(cfg):
    client = chromadb.PersistentClient(path=cfg.chroma_path)
    coll = client.get_or_create_collection(
        name=cfg.collection_name,
        configuration={
            "hnsw": {
                "space": cfg.hnsw.get("space", "cosine"),
                "ef_construction": cfg.hnsw.get("ef_construction", 200),
                "max_neighbors": cfg.hnsw.get("max_neighbors", 32),
                "ef_search": cfg.hnsw.get("ef_search", 80),
            }
        },
    )
    return client, coll


def _upsert_batched(coll, ids, embeddings, documents, metadatas, batch=1000):
    for i in range(0, len(ids), batch):
        sl = slice(i, i + batch)
        coll.upsert(
            ids=ids[sl],
            embeddings=embeddings[sl],
            documents=documents[sl],
            metadatas=metadatas[sl],
        )


def ingest(cfg):
    from src.dedup import load_excluded

    _, coll = get_collection(cfg)
    embedder = Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                        cache_folder=cfg.models_dir)
    chunker = Chunker(cfg.model_name, cfg.max_tokens, cfg.overlap_tokens, cfg.min_chunk_chars)

    store = Path(cfg.chroma_path)
    store.mkdir(parents=True, exist_ok=True)
    manifest_path = store / "ingest_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    excluded = load_excluded(cfg)  # duplicate books pruned by `dedup --apply`

    books = sorted(
        p for ext in BOOK_EXTS
        for p in glob.glob(os.path.join(cfg.source_dir, "**", f"*{ext}"), recursive=True)
    )
    print(f"Found {len(books)} books ({'/'.join(e[1:] for e in BOOK_EXTS)}) under "
          f"{cfg.source_dir}  (device={embedder.device})")
    if excluded:
        print(f"Skipping {len(excluded)} source(s) on the exclude list.")

    new_chunks = new_pieces = 0
    for book in tqdm(books, desc="Books"):
        rel = os.path.relpath(book, cfg.source_dir)
        if rel in excluded:
            continue
        fp = _fingerprint(book)
        if manifest.get(rel) == fp:
            continue
        try:
            pages, meta = extract_book(book)
        except Exception as e:  # noqa: BLE001
            tqdm.write(f"[skip] {rel}: {e}")
            continue
        if not pages:
            # Image-only scan: nothing to embed. Leave it out of the manifest so
            # it is picked up automatically once an OCR'd copy replaces it.
            tqdm.write(f"[skip] {rel}: no extractable text ({meta['n_pages']} pages; "
                       "scanned? needs OCR)")
            continue

        chunks = _dedup_chunks(chunker.chunk_pages(pages))
        if chunks:
            texts = [c["text"] for c in chunks]
            embs = embedder.embed_documents(texts, batch_size=cfg.batch_size).tolist()
            ids = [_doc_id(rel, i) for i in range(len(chunks))]
            metadatas = [
                {
                    "source": rel,
                    "title": meta["title"],
                    "page_start": c["page_start"],
                    "page_end": c["page_end"],
                    "chunk_index": i,
                }
                for i, c in enumerate(chunks)
            ]
            _upsert_batched(coll, ids, embs, texts, metadatas)
            new_chunks += len(chunks)

            if cfg.pieces_enabled:
                # small-to-big: extra vectors for small pieces of each chunk.
                # No chunk_index on purpose: expand_context and anything that
                # walks chunks by index must never see them.
                p_ids, p_texts, p_meta = [], [], []
                for i, c in enumerate(chunks):
                    for j, piece in enumerate(chunker.pieces(
                            c["text"], cfg.piece_tokens, cfg.piece_step)):
                        p_ids.append(f"{ids[i]}:p{j}")
                        p_texts.append(piece)
                        p_meta.append({"source": rel, "title": meta["title"],
                                       "page_start": c["page_start"],
                                       "page_end": c["page_end"],
                                       "kind": "piece", "parent": ids[i]})
                if p_ids:
                    p_embs = embedder.embed_documents(
                        p_texts, batch_size=cfg.batch_size * 2).tolist()
                    _upsert_batched(coll, p_ids, p_embs, p_texts, p_meta)
                    new_pieces += len(p_ids)

        manifest[rel] = fp
        manifest_path.write_text(json.dumps(manifest, indent=2))

    extra = f" + {new_pieces} piece vectors" if cfg.pieces_enabled else ""
    print(f"Done. Added/updated {new_chunks} chunks{extra}. "
          f"Collection holds {coll.count()} vectors total.")
