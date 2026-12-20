"""Serial-position tests: is information at the start and end easier to find
than information in the middle? Three levels, one position-stratified quiz.

quiz       Sample outline sections (dense-outline books only). From each, take a
           ~600-character excerpt at the BEGINNING, MIDDLE and END of the
           section. A local LLM (Ollama) writes the quiz question each excerpt
           answers. Each item also records where the excerpt sits inside its
           base chunk (start/middle/end third) and where its section sits in the
           book (early/middle/late third).

retrieval  Search every arm built by run.py with the quiz; hit rates broken down
           by position in section, position in chunk, and position in book.

embedpos   Controlled embedding test: move the excerpt to the start, middle or
           end of its own chunk (everything else unchanged), re-embed, and
           measure the query's cosine similarity and the chunk's rank in the
           whole folder. Isolates BGE's own position bias from the content.

reader     "Lost in the middle": give the local LLM 10 passages (the right one +
           9 hard distractors = the query's top other hits) with the right one at
           position 1, 3, 5, 7 or 10, question last. Score whether it cites the
           right passage. Tests the LLM's working memory, not retrieval.

Usage (from projects/textbook-kb, venv python; GPU = 5060 Ti):
  python experiments/context_chunking/position.py quiz [--per-book 6]
  python experiments/context_chunking/position.py retrieval
  python experiments/context_chunking/position.py embedpos
  python experiments/context_chunking/position.py reader [--n 100]
Results append to POSITION_RESULTS.md next to this script.
"""
import argparse
import gzip
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import run  # noqa: E402  (OUT, ARMS, _load_arm, _h, _ranks, _metrics, _boot_ci)
from src.config import Config  # noqa: E402

QUIZ = HERE / "quiz.jsonl"
READER = run.OUT / "reader.jsonl"
REPORT = HERE / "POSITION_RESULTS.md"
EXCERPT = 600
_WS = re.compile(r"\s+")
_SENT_START = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def _norm_ws(s):
    return _WS.sub(" ", s).strip()


def _third(x):
    return "start" if x < 1 / 3 else ("middle" if x < 2 / 3 else "end")


def _load_cache():
    recs = {}
    for f in (run.OUT / "cache").glob("*.json.gz"):
        rec = json.loads(gzip.open(f, "rt").read())
        recs[rec["source"]] = rec
    return recs


def _ollama(messages, model, url, seed, num_ctx=4096, fmt="json"):
    import requests
    r = requests.post(f"{url}/api/chat", timeout=600, json={
        "model": model, "stream": False, "format": fmt, "think": False,
        "options": {"temperature": 0.2, "seed": seed, "num_ctx": num_ctx},
        "messages": messages})
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


# --------------------------------------------------------------------------
# quiz
# --------------------------------------------------------------------------
def _snap(body, off):
    """Move `off` forward to the next sentence start."""
    if off <= 0:
        return 0
    m = _SENT_START.search(body, off)
    return m.end() if m else off


def _excerpt(body, off):
    start = _snap(body, off)
    end = start + EXCERPT
    m = re.search(r"[.!?](?=\s|$)", body[end:end + 300])
    end = end + m.end() if m else end
    return start, min(end, len(body))


def quiz(cfg, per_book, model):
    from src.importance import _INDEX_TITLE
    from src.structure import MIN_TOC_PAGES, assign_sections, section_paths

    recs = _load_cache()
    rows, _ = run._load_arm("base")
    base_by_src = defaultdict(list)
    for r in rows:
        base_by_src[r["source"]].append(r)
    done = set()
    if QUIZ.exists():
        done = {json.loads(l)["key"] for l in open(QUIZ)}
    out = open(QUIZ, "a")
    rng = random.Random(7)
    url = cfg.figures["ollama_url"]

    for src in sorted(recs):
        rec = recs[src]
        toc, n_pages = rec["toc"], rec["meta"]["n_pages"]
        if len(toc) < n_pages / MIN_TOC_PAGES:
            print(f"skip {src} (sparse outline)")
            continue
        idx_start = next((e["page"] for e in toc if _INDEX_TITLE.match(e["title"])), n_pages + 1)
        paths = section_paths(toc)
        units = assign_sections(rec["pages"], toc)
        secs = defaultdict(list)
        for u in units:
            if u["sec"] >= 0 and len(u["text"]) >= 40:
                secs[u["sec"]].append(u)
        cand = []
        for s, us in secs.items():
            title = toc[s]["title"]
            if re.search(r"exercise|problem|reference|bibliograph|summary|further reading|notes",
                         title, re.I) or toc[s]["page"] >= idx_start or toc[s]["page"] < 0.03 * n_pages:
                continue
            body = "\n\n".join(u["text"] for u in us)
            if len(body) >= 3500:                 # long enough for 3 distinct excerpts
                cand.append(s)
        rng.shuffle(cand)
        kept = 0
        for s in cand:
            if kept >= per_book:
                break
            us = secs[s]
            body, spans, pos = "", [], 0
            for u in us:                          # char offset -> page map
                if body:
                    body += "\n\n"
                    pos += 2
                spans.append((pos, pos + len(u["text"]), u["page"]))
                body += u["text"]
                pos += len(u["text"])
            # the heading line itself is not "content": begin after ~1 short line
            first = len(us[0]["text"]) + 2 if len(us[0]["text"]) < 120 else 0
            offs = {"begin": first, "middle": len(body) // 2 - EXCERPT // 2,
                    "end": max(first, len(body) - EXCERPT - 150)}
            got = 0
            for where, off in offs.items():
                a, b = _excerpt(body, off)
                text = body[a:b]
                key = f"{src}:{s}:{where}"
                if key in done or len(text) < 300:
                    continue
                pages = sorted({p for x, y, p in spans if x < b and y > a})
                # where the excerpt sits inside the base chunk that holds it
                probe = _norm_ws(text[:80])
                chunk_pos = None
                for r in base_by_src[src]:
                    t = _norm_ws(r["text"])
                    i = t.find(probe)
                    if i >= 0:
                        chunk_pos = (i + len(_norm_ws(text)) / 2) / max(len(t), 1)
                        break
                try:
                    ans = _ollama([{"role": "user", "content": run.PROMPT.format(
                        section="", text=text)}], model, url, seed=int(run._h(key)[:6], 16))
                except Exception as e:  # noqa: BLE001
                    print(f"  LLM error: {e}")
                    continue
                q = (ans.get("question") or "").strip()
                skip = bool(ans.get("skip")) or not (5 <= len(q.split()) <= 30)
                item = {"key": key, "source": src, "section": " > ".join(paths[s]),
                        "sec_pos": where, "book_pos": _third(toc[s]["page"] / n_pages),
                        "chunk_pos": _third(min(chunk_pos, 0.999)) if chunk_pos is not None else None,
                        "pages": [pages[0], pages[-1]], "query": q, "skip": skip,
                        "excerpt_hash": run._h(text)}
                out.write(json.dumps(item) + "\n")
                out.flush()
                done.add(key)
                got += not skip
            kept += got > 0
        print(f"{src}: {kept} sections", flush=True)
    out.close()
    items = [json.loads(l) for l in open(QUIZ)]
    print(f"quiz: {sum(not g['skip'] for g in items)} usable questions of {len(items)}")


def _excerpt_maker(recs):
    """Rebuild a quiz item's excerpt from the extraction cache (quiz.jsonl
    stores no book text)."""
    from src.structure import assign_sections
    sec_units = {}

    def excerpt_for(g):
        src, s, where = g["key"].rsplit(":", 2)
        s = int(s)
        if (src, s) not in sec_units:
            if src not in sec_units:
                sec_units[src] = assign_sections(recs[src]["pages"], recs[src]["toc"])
            sec_units[(src, s)] = [u for u in sec_units[src]
                                   if u["sec"] == s and len(u["text"]) >= 40]
        us = sec_units[(src, s)]
        body = "\n\n".join(u["text"] for u in us)
        first = len(us[0]["text"]) + 2 if len(us[0]["text"]) < 120 else 0
        off = {"begin": first, "middle": len(body) // 2 - EXCERPT // 2,
               "end": max(first, len(body) - EXCERPT - 150)}[where]
        a, b = _excerpt(body, off)
        return body[a:b]
    return excerpt_for


def _host_chunk(rows, idxs, excerpt):
    """(row index, relative position 0..1) of the base chunk holding the excerpt.
    Matching is case/punctuation-insensitive: oversized paragraphs are re-decoded
    by BGE's uncased tokenizer at chunk time, so stored text can be lowercased."""
    ex = _qnorm(excerpt)
    probe = ex[:60]
    for i in idxs:
        t = _qnorm(rows[i]["text"])
        k = t.find(probe)
        if k >= 0:
            return i, min((k + len(ex) / 2) / max(len(t), 1), 0.999)
    return None, None


_BAD_Q = re.compile(r"\b(the|this) (passage|text|excerpt|author|book)\b", re.I)


def fix_chunk_pos(cfg):
    """Recompute chunk_pos for every quiz item with the robust matcher."""
    recs = _load_cache()
    rows, _ = run._load_arm("base")
    by_src = defaultdict(list)
    for i, r in enumerate(rows):
        by_src[r["source"]].append(i)
    excerpt_for = _excerpt_maker(recs)
    items = [json.loads(l) for l in open(QUIZ)]
    found = 0
    for g in items:
        ex = excerpt_for(g)
        _, rel = _host_chunk(rows, by_src[g["source"]], ex)
        g["chunk_pos"] = _third(rel) if rel is not None else None
        found += rel is not None
    with open(QUIZ, "w") as fh:
        for g in items:
            fh.write(json.dumps(g) + "\n")
    print(f"chunk_pos located for {found}/{len(items)} items")


def _quiz_items():
    return [g for g in (json.loads(l) for l in open(QUIZ))
            if not g["skip"] and not _BAD_Q.search(g["query"])]


def _embedder(cfg):
    from src.embed import Embedder
    return Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                    cache_folder=cfg.models_dir)


def _table(title, items, ranks_by_arm, field, order):
    lines = [f"### {title}", "", "| arm | " + " | ".join(
        f"{o} hit@5 / MRR (n)" for o in order) + " |",
        "|---|" + "---|" * len(order)]
    for arm, ranks in ranks_by_arm.items():
        cells = []
        for o in order:
            idx = [i for i, g in enumerate(items) if g.get(field) == o]
            if not idx:
                cells.append("—")
                continue
            m = run._metrics([ranks[i] for i in idx])
            cells.append(f"{m['hit5']:.2f} / {m['mrr']:.2f} ({len(idx)})")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return lines + [""]


# --------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------
def retrieval(cfg):
    items = _quiz_items()
    emb = _embedder(cfg)
    qv = np.vstack([emb.embed_query(g["query"]) for g in items]).astype(np.float32)
    ranks = {}
    for arm in run.ARMS:
        rows, E = run._load_arm(arm)
        ranks[arm] = run._ranks(qv, rows, E, items, 0.0)
        print(f"{arm}: done", flush=True)
    lines = [f"## Retrieval by position (quiz, n={len(items)}, exact cosine, no boost)", "",
             "hit = same book, overlapping pages; hit@5 / MRR@10, n per cell in brackets", ""]
    lines += _table("Position of the excerpt in its SECTION", items, ranks, "sec_pos",
                    ["begin", "middle", "end"])
    lines += _table("Position of the excerpt in its base CHUNK", items, ranks, "chunk_pos",
                    ["start", "middle", "end"])
    lines += _table("Position of the section in the BOOK", items, ranks, "book_pos",
                    ["start", "middle", "end"])
    _append(lines)


# --------------------------------------------------------------------------
# embedpos: controlled move of the excerpt within its own chunk
# --------------------------------------------------------------------------
def embedpos(cfg):
    from src.titles import clean_title  # noqa: F401
    items = _quiz_items()
    recs = _load_cache()
    emb = _embedder(cfg)
    rows, E = run._load_arm("base")
    by_src = defaultdict(list)
    for i, r in enumerate(rows):
        by_src[r["source"]].append(i)

    excerpt_for = _excerpt_maker(recs)

    res = {"start": [], "middle": [], "end": []}
    rank_res = {"start": [], "middle": [], "end": []}
    n_used = 0
    for g in items:
        ex = excerpt_for(g)
        if run._h(ex) != g["excerpt_hash"]:
            continue
        host, _ = _host_chunk(rows, by_src[g["source"]], ex)
        if host is None:
            continue
        # work in the normalized form so the excerpt can be cut out reliably,
        # whatever casing the stored chunk ended up with
        hn, exn = _qnorm(rows[host]["text"]), _qnorm(ex)
        if exn not in hn:                  # excerpt spills past this chunk's end
            continue
        rest = _norm_ws(hn.replace(exn, " "))
        if len(rest) < 400:                # chunk is mostly the excerpt: nothing to move
            continue
        # split the remainder at a sentence boundary near its middle
        mid = _SENT_START.search(rest, len(rest) // 2)
        cut = mid.end() if mid else len(rest) // 2
        variants = {"start": exn + " " + rest,
                    "middle": rest[:cut] + " " + exn + " " + rest[cut:],
                    "end": rest + " " + exn}
        V = emb.embed_documents(list(variants.values()), batch_size=3).astype(np.float32)
        q = emb.embed_query(g["query"]).astype(np.float32)
        others = np.delete(E, host, axis=0) @ q
        for (k, _), v in zip(variants.items(), V):
            s = float(v @ q)
            res[k].append(s)
            rank_res[k].append(int((others > s).sum()) + 1)
        n_used += 1
    lines = [f"## Embedding position bias (BGE, controlled; n={n_used} excerpts)", "",
             "Same chunk text, only the excerpt's position changes. Higher similarity and a",
             "lower rank (among all Machine-Learning chunks) = easier to retrieve.", "",
             "| excerpt at | mean cosine | Δ vs start | median rank | hit@5 | hit@10 |",
             "|---|---|---|---|---|---|"]
    s0 = np.array(res["start"])
    for k in ("start", "middle", "end"):
        s = np.array(res[k])
        rk = np.array(rank_res[k])
        lines.append(f"| {k} | {s.mean():.4f} | {(s - s0).mean():+.4f} | {np.median(rk):.0f} | "
                     f"{(rk <= 5).mean():.2f} | {(rk <= 10).mean():.2f} |")
    d_mid = np.array(res["middle"]) - s0
    d_end = np.array(res["end"]) - s0
    lines += ["", f"Share of excerpts scoring higher at the start than the middle: "
              f"{(d_mid < 0).mean():.2f}; than the end: {(d_end < 0).mean():.2f}", ""]
    _append(lines)


# --------------------------------------------------------------------------
# reader: lost in the middle
# --------------------------------------------------------------------------
READER_PROMPT = """Below are {n} numbered passages from data-science textbooks.

{passages}

Question: {question}

Answer the question using ONLY these passages.
Reply as JSON with three fields:
  "passage": the number of the ONE passage that best answers the question
  "quote":   an exact, word-for-word sentence copied from that passage that
             supports your answer (copy it character for character)
  "answer":  your answer in one or two sentences
{{"passage": <number>, "quote": "...", "answer": "..."}}"""


def _qnorm(s):
    import unicodedata
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"-\s+", "", s)               # de-hyphenate line breaks
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def quote_in(quote, passage):
    """True if the quote appears verbatim in the passage (ignoring case,
    punctuation, whitespace and ligatures). Quotes split by "..." must have
    every piece present. Very short quotes (< 20 chars) don't count."""
    pieces = [_qnorm(x) for x in re.split(r"\.\.\.|…", quote or "")]
    pieces = [x for x in pieces if x]
    if not pieces or sum(len(x) for x in pieces) < 20:
        return False
    hay = _qnorm(passage)
    return all(x in hay for x in pieces)

POSITIONS = [1, 3, 5, 7, 10]


def reader(cfg, n, model):
    items = _quiz_items()
    rng = random.Random(3)
    rng.shuffle(items)
    items = items[:n]
    rows, E = run._load_arm("base")
    emb = _embedder(cfg)
    by_src = defaultdict(list)
    for i, r in enumerate(rows):
        by_src[r["source"]].append(i)
    done = {}
    if READER.exists():
        for l in open(READER):
            d = json.loads(l)
            done[(d["key"], d["pos"])] = d
    out = open(READER, "a")
    url = cfg.figures["ollama_url"]
    for j, g in enumerate(items):
        lo, hi = g["pages"]
        q = emb.embed_query(g["query"]).astype(np.float32)
        sims = E @ q
        order = np.argsort(-sims)
        gold_i = next((i for i in order[:200] if rows[i]["source"] == g["source"]
                       and rows[i]["page_start"] <= hi and rows[i]["page_end"] >= lo), None)
        if gold_i is None:
            gold_i = next((i for i in by_src[g["source"]] if rows[i]["page_start"] <= hi
                           and rows[i]["page_end"] >= lo), None)
        if gold_i is None:
            continue
        # hard distractors: top hits that are NOT from the gold pages of the gold book
        dis = [i for i in order[:60] if not (rows[i]["source"] == g["source"]
               and rows[i]["page_start"] <= hi + 1 and rows[i]["page_end"] >= lo - 1)][:9]
        for pos in POSITIONS:
            if (g["key"], pos) in done:
                continue
            seq = list(dis)
            seq.insert(pos - 1, gold_i)
            passages = "\n\n".join(f"[{k}] {rows[i]['text']}" for k, i in enumerate(seq, 1))
            try:
                ans = _ollama([{"role": "user", "content": READER_PROMPT.format(
                    n=len(seq), passages=passages, question=g["query"])}],
                    model, url, seed=pos, num_ctx=12288)
                pick = int(ans.get("passage", -1))
                quote = str(ans.get("quote", ""))
            except Exception as e:  # noqa: BLE001
                print(f"  LLM error: {e}")
                pick, quote = -1, ""
            cited = rows[seq[pick - 1]]["text"] if 1 <= pick <= len(seq) else ""
            in_cited = quote_in(quote, cited)
            in_any = in_cited or any(quote_in(quote, rows[i]["text"]) for i in seq)
            d = {"key": g["key"], "pos": pos, "pick": pick, "correct": pick == pos,
                 "quote_in_cited": in_cited,              # citation is honest
                 "quote_in_gold": quote_in(quote, rows[gold_i]["text"]),  # grounded + right
                 "quote_anywhere": in_any,                # not invented
                 "sec_pos": g["sec_pos"]}
            out.write(json.dumps(d) + "\n")
            out.flush()
            done[(g["key"], pos)] = d
        if (j + 1) % 10 == 0:
            acc = np.mean([d["correct"] for d in done.values()])
            print(f"{j+1}/{len(items)} questions, accuracy so far {acc:.3f}", flush=True)
    out.close()
    res = defaultdict(list)
    for d in done.values():
        res[d["pos"]].append(d)
    lines = [f"## Reader test: lost in the middle + source grounding ({model}, 10 passages, "
             "question last)", "",
             "The right passage is placed at each position among 9 hard distractors. The model",
             "must name a passage and copy a supporting sentence; code checks the quote.", "",
             "- **picked right**: named the passage that holds the answer",
             "- **quote real**: the quote is word-for-word in the passage it cited (honest citation)",
             "- **grounded+right**: the quote is word-for-word in the right passage",
             "- **invented**: the quote appears in none of the 10 passages", "",
             "| position | picked right | quote real | grounded+right | invented | n |",
             "|---|---|---|---|---|---|"]
    for p in POSITIONS:
        ds = res[p]
        if not ds:
            continue
        f = lambda k: np.mean([bool(x.get(k)) for x in ds])  # noqa: E731
        inv = np.mean([not x.get("quote_anywhere") for x in ds])
        lines.append(f"| {p} | {f('correct'):.3f} | {f('quote_in_cited'):.3f} | "
                     f"{f('quote_in_gold'):.3f} | {inv:.3f} | {len(ds)} |")
    _append(lines + [""])


def _append(lines):
    print("\n".join(lines))
    with open(REPORT, "a") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["quiz", "fixpos", "retrieval", "embedpos", "reader"])
    ap.add_argument("--per-book", type=int, default=6)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="qwen3:14b")
    args = ap.parse_args()
    cfg = Config(str(HERE.parents[1] / "config.yaml"))
    if args.cmd == "quiz":
        quiz(cfg, args.per_book, args.model)
    elif args.cmd == "fixpos":
        fix_chunk_pos(cfg)
    elif args.cmd == "retrieval":
        retrieval(cfg)
    elif args.cmd == "embedpos":
        embedpos(cfg)
    else:
        reader(cfg, args.n, args.model)


if __name__ == "__main__":
    main()
