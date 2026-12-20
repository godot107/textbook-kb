"""Experiment: do section context and index-based importance improve retrieval?

One topic folder (default Machine-Learning) is re-chunked four ways and searched
exactly (brute-force cosine, no HNSW noise), then scored against a
passage-level gold set built from the books themselves.

Arms (chunking x embedding):
  base    - today's chunker (src/chunk.py), plain text embedded
  breaks  - new chunk at every outline section start, no overlap across it
  crumbs  - today's packing, but "Book > Chapter > Section" prepended to the
            text that gets embedded
  both    - breaks + crumbs
Each arm is also scored with an importance boost:
  score = cosine + beta * importance(chunk)   (importance from the book's index)
with beta picked on the dev half of the gold set and reported on the test half.

Gold set (passage level): passages sampled from the base chunks; a local LLM
(Ollama, nothing leaves the PC) writes the search question each one answers.
Two question styles per passage:
  A  passage only    - the LLM sees just the passage
  B  section-aware   - the LLM also sees the section heading path, like a
                       reader who knows what chapter they're in
B is the realistic "user names the topic" case but shares the heading words
with the crumbs arms, so A is the stricter test. Both are reported.
A hit = a retrieved chunk from the same book whose pages overlap the gold
passage's pages. Other pages that also answer the question count as misses,
so absolute numbers understate quality; comparisons between arms are fair.

Usage (from projects/textbook-kb, venv python):
  CUDA_VISIBLE_DEVICES=<5060 Ti> python experiments/context_chunking/run.py build
  python experiments/context_chunking/run.py gold [--per-book 12]
  CUDA_VISIBLE_DEVICES=<5060 Ti> python experiments/context_chunking/run.py eval
Outputs live in OUT (on the SSD); the gold questions (no book text) and the
results report are written next to this script.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402

OUT = Path("/mnt/ssd/textbook-kb-exp/context_chunking")
ARMS = {"base": (False, False), "breaks": (True, False),
        "crumbs": (False, True), "both": (True, True)}
GOLD = HERE / "gold.jsonl"
RESULTS = HERE / "RESULTS.md"


def _h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# build: extract once (cached), chunk 4 ways, embed, importance
# --------------------------------------------------------------------------
def _books(cfg, folder):
    from src.dedup import load_excluded
    from src.extract import BOOK_EXTS
    excluded = load_excluded(cfg)
    paths = sorted(p for ext in BOOK_EXTS for p in
                   glob.glob(os.path.join(cfg.source_dir, folder, "**", f"*{ext}"), recursive=True))
    return [p for p in paths if os.path.relpath(p, cfg.source_dir) not in excluded]


def _extract_cached(cfg, path):
    import fitz
    from src.extract import extract_book
    from src.importance import index_page_counts
    rel = os.path.relpath(path, cfg.source_dir)
    f = OUT / "cache" / f"{_h(rel)}.json.gz"
    if f.exists():
        return json.loads(gzip.open(f, "rt").read())
    pages, meta = extract_book(path)
    doc = fitz.open(path)
    toc = [{"level": a, "title": b, "page": c} for a, b, c in doc.get_toc(simple=True)]
    doc.close()
    imp = index_page_counts(path) if pages else {}
    rec = {"source": rel, "meta": meta, "pages": pages, "toc": toc,
           "importance": {str(k): v for k, v in imp.items()}}
    f.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(f, "wt") as fh:
        fh.write(json.dumps(rec))
    return rec


def build(cfg, folder):
    from src.chunk import Chunker
    from src.embed import Embedder
    from src.importance import chunk_importance
    from src.ingest import _dedup_chunks
    from src.structure import StructuredChunker
    from src.titles import clean_title

    books = []
    for p in _books(cfg, folder):
        t = time.time()
        rec = _extract_cached(cfg, p)
        if rec["pages"]:
            books.append(rec)
        print(f"  {time.time()-t:5.1f}s  {rec['source']}  "
              f"(toc {len(rec['toc'])}, index pages {len(rec['importance'])})", flush=True)

    emb = Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                   cache_folder=cfg.models_dir)
    print(f"embedding on {emb.device}")
    base_chunker = Chunker(cfg.model_name, cfg.max_tokens, cfg.overlap_tokens, cfg.min_chunk_chars)
    for arm, (brk, crm) in ARMS.items():
        t = time.time()
        sc = StructuredChunker(cfg.model_name, cfg.max_tokens, cfg.overlap_tokens,
                               cfg.min_chunk_chars, breaks=brk, crumbs=crm)
        rows = []
        for rec in books:
            book = clean_title(rec["source"], rec["meta"]["title"])
            if arm == "base":
                chunks = _dedup_chunks(base_chunker.chunk_pages(rec["pages"]))
                for c in chunks:
                    c["embed_text"] = c["text"]
            else:
                chunks = _dedup_chunks(sc.chunk_book(rec["pages"], rec["toc"], book,
                                                     n_pages=rec["meta"]["n_pages"]))
            imp = {int(k): v for k, v in rec["importance"].items()}
            bmax = max(imp.values(), default=0)
            for c in chunks:
                rows.append({"source": rec["source"], "page_start": c["page_start"],
                             "page_end": c["page_end"], "text": c["text"],
                             "crumb": c.get("crumb", ""), "embed_text": c["embed_text"],
                             "importance": chunk_importance(imp, c["page_start"],
                                                            c["page_end"], bmax)})
        vecs = emb.embed_documents([r["embed_text"] for r in rows], batch_size=cfg.batch_size)
        d = OUT / arm
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "emb.npy", vecs.astype(np.float16))
        with open(d / "chunks.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        pps = np.mean([r["page_end"] - r["page_start"] + 1 for r in rows])
        print(f"arm {arm:7} {len(rows):6} chunks  pages/chunk {pps:.2f}  {time.time()-t:.0f}s",
              flush=True)


def _load_arm(arm):
    d = OUT / arm
    rows = [json.loads(l) for l in open(d / "chunks.jsonl")]
    return rows, np.load(d / "emb.npy").astype(np.float32)


# --------------------------------------------------------------------------
# gold: sample passages, have a local LLM write the question each one answers
# --------------------------------------------------------------------------
_JUNK = re.compile(r"\b(et al\.|ISBN|Copyright|All rights reserved|Proceedings|Journal of)\b")

PROMPT = """You write search queries for testing a textbook search engine.
{section}Passage:
\"\"\"
{text}
\"\"\"

Write ONE question that a data-science learner would type into a search box and
that this passage directly answers.
Rules:
- Self-contained: name the concept explicitly. Never write "this method",
  "the passage", "the above", "the author" or "the book".
- Do not copy a phrase of more than 4 words from the passage.
- 8 to 20 words.
- If the passage is not substantive teaching text (a reference list, table of
  contents, index, exercise list, preface, acknowledgments, or code with no
  explanation), set "skip" to true.
Reply as JSON: {{"skip": false, "question": "..."}}"""


def _ollama(prompt, model, url, seed):
    import requests
    r = requests.post(f"{url}/api/chat", timeout=300, json={
        "model": model, "stream": False, "format": "json", "think": False,
        "options": {"temperature": 0.3, "seed": seed},
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def _eligible(row, n_pages, index_start):
    t = row["text"]
    if len(t) < 600 or row["page_start"] < max(5, 0.03 * n_pages):
        return False
    if index_start and row["page_end"] >= index_start:
        return False
    if _JUNK.search(t) or sum(ch.isdigit() for ch in t) / len(t) > 0.12:
        return False
    if sum(ch.isalpha() for ch in t) / len(t) < 0.6:
        return False
    return True


def gold(cfg, per_book, model, url):
    from src.importance import _INDEX_TITLE
    from src.structure import _norm, section_paths
    from src.toc import page_to_section

    rows, _ = _load_arm("base")
    recs = {}
    for f in (OUT / "cache").glob("*.json.gz"):
        rec = json.loads(gzip.open(f, "rt").read())
        recs[rec["source"]] = rec
    by_src = {}
    for i, r in enumerate(rows):
        by_src.setdefault(r["source"], []).append(i)

    done = {}
    if GOLD.exists():
        for l in open(GOLD):
            g = json.loads(l)
            done[(g["chunk_key"], g["style"])] = g
    rng = random.Random(42)
    out = open(GOLD, "a")
    n_new = 0
    for src in sorted(by_src):
        rec = recs[src]
        toc, n_pages = rec["toc"], rec["meta"]["n_pages"]
        idx_start = next((e["page"] for e in toc if _INDEX_TITLE.match(e["title"])), None)
        cand = [i for i in by_src[src] if _eligible(rows[i], n_pages, idx_start)]
        if len(cand) < 30:
            print(f"skip {src} ({len(cand)} eligible passages)")
            continue
        rng.shuffle(cand)
        paths = section_paths(toc)
        kept = 0
        for i in cand:
            if kept >= per_book:
                break
            r = rows[i]
            key = f"{src}:{r['page_start']}-{r['page_end']}:{_h(r['text'])}"
            sec = page_to_section(toc, r["page_start"])
            path = paths[toc.index(sec)] if sec else []
            last = _norm(path[-1]) if path else ""
            orphan = bool(last) and last not in _norm(r["text"])
            got_any = False
            for style in ("A", "B"):
                if (key, style) in done:
                    got_any = got_any or not done[(key, style)].get("skip")
                    continue
                section = ("Section: " + " > ".join(path) + "\n") if style == "B" and path else ""
                if style == "B" and not path:
                    continue
                try:
                    ans = _ollama(PROMPT.format(section=section, text=r["text"][:3000]),
                                  model, url, seed=int(_h(key)[:6], 16))
                except Exception as e:  # noqa: BLE001
                    print(f"  LLM error: {e}")
                    continue
                q = (ans.get("question") or "").strip()
                skip = bool(ans.get("skip")) or not (5 <= len(q.split()) <= 30)
                g = {"chunk_key": key, "style": style, "source": src,
                     "pages": [r["page_start"], r["page_end"]], "query": q, "skip": skip,
                     "orphan": orphan, "section": " > ".join(path),
                     "split": "dev" if int(_h(key), 16) % 2 == 0 else "test"}
                out.write(json.dumps(g) + "\n")
                out.flush()
                done[(key, style)] = g
                n_new += 1
                got_any = got_any or not skip
                if style == "A" and skip:
                    break                      # not teaching text; skip B too
            kept += got_any
        print(f"{src}: {kept} passages", flush=True)
    out.close()
    items = [g for g in done.values() if not g["skip"]]
    print(f"gold: {len(items)} usable questions ({n_new} new LLM calls)")


# --------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------
def _ranks(qv, rows, E, gold_items, beta, k=10, cand=40):
    sims = qv @ E.T                                  # (n_q, n_chunks)
    imp = np.array([r["importance"] for r in rows], dtype=np.float32)
    src = np.array([r["source"] for r in rows])
    ps = np.array([r["page_start"] for r in rows])
    pe = np.array([r["page_end"] for r in rows])
    out = []
    for qi, g in enumerate(gold_items):
        top = np.argpartition(-sims[qi], cand)[:cand]
        score = sims[qi, top] + beta * imp[top]
        top = top[np.argsort(-score)][:k]
        lo, hi = g["pages"]
        ok = (src[top] == g["source"]) & (ps[top] <= hi) & (pe[top] >= lo)
        out.append(int(np.argmax(ok)) + 1 if ok.any() else None)
    return out


def _metrics(ranks):
    n = len(ranks)
    rr = [1.0 / r if r else 0.0 for r in ranks]
    return {"n": n, "hit1": sum(1 for r in ranks if r == 1) / n,
            "hit5": sum(1 for r in ranks if r and r <= 5) / n,
            "hit10": sum(1 for r in ranks if r) / n, "mrr": float(np.mean(rr)), "rr": rr}


def _boot_ci(a, b, n=4000, seed=0):
    a, b = np.array(a), np.array(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = (b[idx] - a[idx]).mean(axis=1)
    return float((b - a).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def evaluate(cfg):
    from src.embed import Embedder
    items = [json.loads(l) for l in open(GOLD)]
    items = [g for g in items if not g["skip"]
             and not re.search(r"\b(the|this) (passage|text|excerpt|author|book)\b", g["query"], re.I)]
    # "orphan" only means something when the book's outline is dense enough to
    # be used (see structure.MIN_TOC_PAGES); sparse-outline books are excluded.
    from src.structure import MIN_TOC_PAGES
    dense = set()
    for f in (OUT / "cache").glob("*.json.gz"):
        rec = json.loads(gzip.open(f, "rt").read())
        if len(rec["toc"]) >= rec["meta"]["n_pages"] / MIN_TOC_PAGES:
            dense.add(rec["source"])
    for g in items:
        g["orphan"] = g["orphan"] and g["source"] in dense
    emb = Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                   cache_folder=cfg.models_dir)
    qv = np.vstack([emb.embed_query(g["query"]) for g in items]).astype(np.float32)
    betas = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]

    lines = ["# Context chunking + index importance: results", "",
             f"Folder: Machine-Learning · {len(items)} questions "
             f"({sum(g['style']=='A' for g in items)} passage-only A, "
             f"{sum(g['style']=='B' for g in items)} section-aware B) · "
             "exact cosine search · hit = same book, overlapping pages", ""]
    table = {}
    for arm in ARMS:
        rows, E = _load_arm(arm)
        dev = [i for i, g in enumerate(items) if g["split"] == "dev"]
        best = max(betas, key=lambda b: _metrics(
            [r for j, r in enumerate(_ranks(qv[dev], rows, E, [items[i] for i in dev], b))]
        )["mrr"])
        for beta_name, beta in (("", 0.0), ("+boost", best)):
            ranks = _ranks(qv, rows, E, items, beta)
            table[arm + beta_name] = {"ranks": ranks, "beta": beta, "n_chunks": len(rows)}
        print(f"{arm}: {len(rows)} chunks, dev-best beta {best}", flush=True)

    def section(title, sel):
        idx = [i for i, g in enumerate(items) if sel(g)]
        if not idx:
            return
        base = _metrics([table["base"]["ranks"][i] for i in idx])
        lines.extend([f"## {title} (n={len(idx)})", "",
                      "| arm | beta | hit@1 | hit@5 | hit@10 | MRR@10 | ΔMRR vs base [95% CI] |",
                      "|---|---|---|---|---|---|---|"])
        for name, t in table.items():
            m = _metrics([t["ranks"][i] for i in idx])
            d, lo, hi = _boot_ci(base["rr"], m["rr"])
            ci = "—" if name == "base" else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            lines.append(f"| {name} | {t['beta']} | {m['hit1']:.3f} | {m['hit5']:.3f} | "
                         f"{m['hit10']:.3f} | {m['mrr']:.3f} | {ci} |")
        lines.append("")

    section("Test half, all questions", lambda g: g["split"] == "test")
    section("Test half, A: passage-only questions (strict)",
            lambda g: g["split"] == "test" and g["style"] == "A")
    section("Test half, B: section-aware questions",
            lambda g: g["split"] == "test" and g["style"] == "B")
    section("Test half, orphan passages (never name their own section)",
            lambda g: g["split"] == "test" and g["orphan"])
    section("All questions (dev + test; beta was tuned on dev)", lambda g: True)
    RESULTS.write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "gold", "eval"])
    ap.add_argument("--folder", default="Machine-Learning")
    ap.add_argument("--per-book", type=int, default=12)
    ap.add_argument("--model", default="qwen3:14b")
    args = ap.parse_args()
    cfg = Config(str(ROOT / "config.yaml"))
    if args.cmd == "build":
        build(cfg, args.folder)
    elif args.cmd == "gold":
        gold(cfg, args.per_book, args.model, cfg.figures["ollama_url"])
    else:
        evaluate(cfg)


if __name__ == "__main__":
    main()
