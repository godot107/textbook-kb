"""Figure captioning: make the pictures in design books searchable.

For each book in the configured folders (default: Design/), every page whose
images cover a meaningful share of the page is rendered to PNG and described by a
local vision model (Ollama, default gemma3:12b). The page's own text goes into the
prompt, so the description says which principle the picture demonstrates, not
just what it shows. Each description is embedded with the same BGE model and
stored in the main collection with metadata kind="figure" and the page number,
so normal searches surface figures next to the text that explains them.

Pages never leave the machine: rendering, captioning and embedding are all local.
Resumable: descriptions are cached per page in <chroma_path>/figures/*.jsonl and a
book is marked done in figures_manifest.json (mtime+size+model).
"""
import base64
import glob
import hashlib
import json
import os
import time
from pathlib import Path
from urllib import request

import fitz  # PyMuPDF
from tqdm import tqdm

from src.embed import Embedder
from src.extract import BOOK_EXTS
from src.ingest import _fingerprint, _upsert_batched, get_collection

PROMPT = """You are cataloguing the illustrations in a design book so a designer can find them later.

Book: {title}
Text printed on this page (may be partial or OCR noise):
\"\"\"{page_text}\"\"\"

Look at the page image. Ignore the body text itself; describe the PICTURES on the page
(paintings, photos, layout examples, type specimens, diagrams).
Write 60-120 words covering what is shown and its visual qualities that matter to a
designer: composition and focal point, color palette and temperature, light, contrast,
typography and layout. Then one sentence starting "Principle:" naming the design or
color idea the picture demonstrates, using the page text.
If the page has no real illustration (only a logo, ornament, blank area or a text
block), reply with exactly: SKIP"""


def _sha(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def figure_pages(doc, min_cover=0.08, min_side=120):
    """Yield (page_index, cover_fraction) for pages whose raster images cover at
    least `min_cover` of the page. Tiny images (icons, bullets) are ignored."""
    for i, page in enumerate(doc):
        area = page.rect.width * page.rect.height or 1.0
        covered = 0.0
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
            if info.get("width", 0) < min_side and info.get("height", 0) < min_side:
                continue
            covered += w * h
        frac = min(1.0, covered / area)
        if frac >= min_cover:
            yield i, frac


def render_png(page, max_side=1024):
    scale = max_side / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return pix.tobytes("png")


def describe(png, title, page_text, model, url, timeout=300):
    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 260},
        "messages": [{
            "role": "user",
            "content": PROMPT.format(title=title, page_text=page_text[:1500]),
            "images": [base64.b64encode(png).decode()],
        }],
    }
    req = request.Request(url.rstrip("/") + "/api/chat",
                          data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"].strip()


def _load_cache(path):
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["page"]] = row
    return out


def caption_folders(cfg, limit_pages=None, only=None):
    fc = cfg.figures
    model, url = fc["model"], fc["ollama_url"]
    _, coll = get_collection(cfg)
    embedder = Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                        cache_folder=cfg.models_dir)
    store = Path(cfg.chroma_path)
    cache_dir = store / "figures"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = store / "figures_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    books = sorted(
        p for folder in fc["folders"] for ext in BOOK_EXTS
        for p in glob.glob(os.path.join(cfg.source_dir, folder, "**", f"*{ext}"),
                           recursive=True)
    )
    if only:
        books = [b for b in books if only.lower() in b.lower()]
    print(f"Figure captioning: {len(books)} books in {fc['folders']}  model={model}")

    total_new = 0
    for book in books:
        rel = os.path.relpath(book, cfg.source_dir)
        stamp = f"{_fingerprint(book)}|{model}"
        if manifest.get(rel) == stamp and not limit_pages:
            print(f"[done] {rel}")
            continue
        cache_path = cache_dir / f"{_sha(rel)}.jsonl"
        cache = _load_cache(cache_path)
        cache = {p: r for p, r in cache.items() if r.get("model") == model}

        doc = fitz.open(book)
        title = (doc.metadata or {}).get("title") or Path(book).stem
        pages = list(figure_pages(doc, fc["min_cover"]))
        if limit_pages:
            pages = pages[:limit_pages]
        print(f"[book] {rel}: {len(pages)} figure pages of {doc.page_count} "
              f"({len(cache)} cached)")
        t0 = time.time()
        with open(cache_path, "a") as fh:
            for idx, frac in tqdm(pages, desc=Path(book).stem[:40]):
                pno = idx + 1
                if pno in cache:
                    continue
                page = doc[idx]
                try:
                    text = describe(render_png(page, fc["max_side"]), title,
                                    page.get_text("text"), model, url)
                except Exception as e:  # noqa: BLE001 — skip a bad page, keep going
                    tqdm.write(f"  p.{pno}: caption failed: {e}")
                    continue
                row = {"page": pno, "cover": round(frac, 3), "model": model,
                       "text": text}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                cache[pno] = row
        doc.close()

        keep = [r for r in cache.values()
                if r["text"] and not r["text"].upper().startswith("SKIP")]
        if keep:
            docs = [f"[Figure] {title}, p.{r['page']}. {r['text']}" for r in keep]
            embs = embedder.embed_documents(docs, batch_size=cfg.batch_size).tolist()
            ids = [f"fig:{_sha(rel)}:{r['page']}" for r in keep]
            metas = [{"source": rel, "title": title, "page_start": r["page"],
                      "page_end": r["page"], "kind": "figure", "model": model}
                     for r in keep]
            _upsert_batched(coll, ids, embs, docs, metas)
            total_new += len(keep)
        skipped = len(cache) - len(keep)
        print(f"  stored {len(keep)} figure descriptions, {skipped} pages skipped as "
              f"non-illustrations, {time.time() - t0:.0f}s")
        if not limit_pages:
            manifest[rel] = stamp
            manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Done. {total_new} figure entries upserted. Collection holds {coll.count()}.")
