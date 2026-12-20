"""Follow-up: fix BGE's primacy bias by giving every passage a turn near the
start of some chunk.

Arms (token windows cut from the ORIGINAL text via tokenizer offsets, so case
and spacing are preserved; unlike src/chunk.py's oversized-paragraph path):
  win480    480-token windows, step 480 (no overlap): control for "windows vs
            paragraph packing"
  stride    480-token windows, step 240 (50% overlap): every sentence sits in
            the first half of some window
  s2b       small-to-big: 128-token windows, step 64, are embedded and searched;
            each maps to the 480-token parent window centred on it, and the
            parent's pages are what gets returned
  s2b_base  small-to-big with today's chunks as parents: 128/64 windows inside
            each base chunk, returning that chunk. Same pages per hit as base,
            so it isolates the effect of searching small pieces.

Every arm, base included, is ranked the same way: exact cosine, then hits
that overlap an earlier hit's pages in the same book are dropped (overlapping
windows would otherwise fill the top 10 with near-copies), then top 10.

Usage (from projects/textbook-kb, venv python, 5060 Ti):
  python experiments/context_chunking/windows.py build
  python experiments/context_chunking/windows.py eval
"""
import argparse
import bisect
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import position  # noqa: E402
import run  # noqa: E402
from src.config import Config  # noqa: E402

REPORT = HERE / "WINDOWS_RESULTS.md"
ARMS = {"win480": (480, 480, None), "stride": (480, 240, None), "s2b": (128, 64, 480)}


def _book_tokens(tok, rec):
    """Book text, token char offsets, and a char->page lookup."""
    text, starts, pages = "", [], []
    for p in rec["pages"]:
        if text:
            text += "\n\n"
        starts.append(len(text))
        pages.append(p["page"])
        text += p["text"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    return text, enc["offset_mapping"], starts, pages


def _page_at(starts, pages, char):
    return pages[max(0, bisect.bisect_right(starts, char) - 1)]


def build(cfg):
    from transformers import AutoTokenizer

    from src.embed import Embedder
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    tok.model_max_length = 10**9
    emb = Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                   cache_folder=cfg.models_dir)
    recs = position._load_cache()
    for arm, (size, step, parent) in ARMS.items():
        t = time.time()
        rows = []
        for src in sorted(recs):
            rec = recs[src]
            if not rec["pages"]:
                continue
            text, offs, starts, pages = _book_tokens(tok, rec)
            n = len(offs)
            for s in range(0, max(n - size // 4, 1), step):
                e = min(s + size, n)
                a, b = offs[s][0], offs[e - 1][1]
                if parent:            # parent window centred on the child
                    c = (s + e) // 2
                    ps = max(0, min(c - parent // 2, n - parent))
                    pe = min(ps + parent, n)
                    pa, pb = offs[ps][0], offs[pe - 1][1]
                else:
                    pa, pb = a, b
                chunk = text[a:b].strip()
                if len(chunk) < cfg.min_chunk_chars:
                    continue
                rows.append({"source": src,
                             "page_start": _page_at(starts, pages, pa),
                             "page_end": _page_at(starts, pages, max(pa, pb - 1)),
                             "text": chunk, "importance": 0.0})
        _save(emb, cfg, arm, rows, t)
    _build_s2b_base(tok, emb, cfg)


def _build_s2b_base(tok, emb, cfg, size=128, step=64):
    t = time.time()
    base, _ = run._load_arm("base")
    rows = []
    for r in base:
        enc = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        n = len(offs)
        for s in range(0, max(n - size // 4, 1), step):
            e = min(s + size, n)
            if e <= s:
                break
            piece = r["text"][offs[s][0]:offs[e - 1][1]].strip()
            if len(piece) >= cfg.min_chunk_chars:
                rows.append({"source": r["source"], "page_start": r["page_start"],
                             "page_end": r["page_end"], "text": piece, "importance": 0.0})
    _save(emb, cfg, "s2b_base", rows, t)


def _save(emb, cfg, arm, rows, t):
    vecs = emb.embed_documents([r["text"] for r in rows], batch_size=cfg.batch_size * 2)
    d = run.OUT / arm
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "emb.npy", vecs.astype(np.float16))
    with open(d / "chunks.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    pps = np.mean([r["page_end"] - r["page_start"] + 1 for r in rows])
    print(f"arm {arm:7} {len(rows):6} vectors  pages/result {pps:.2f}  "
          f"{time.time()-t:.0f}s", flush=True)


def _ranks_dedup(qv, rows, E, items, k=10, cand=300):
    """Rank with page-overlap dedup per book; also returns pages per returned hit."""
    sims = qv @ E.T
    src = np.array([r["source"] for r in rows])
    ps = np.array([r["page_start"] for r in rows])
    pe = np.array([r["page_end"] for r in rows])
    out, spans = [], []
    for qi, g in enumerate(items):
        top = np.argpartition(-sims[qi], cand)[:cand]
        top = top[np.argsort(-sims[qi, top])]
        kept = []
        for i in top:
            if any(src[j] == src[i] and ps[j] <= pe[i] and pe[j] >= ps[i] for j in kept):
                continue
            kept.append(i)
            if len(kept) == k:
                break
        lo, hi = g["pages"]
        rank = next((n for n, i in enumerate(kept, 1) if src[i] == g["source"]
                     and ps[i] <= hi and pe[i] >= lo), None)
        out.append(rank)
        spans.extend(pe[kept] - ps[kept] + 1)
    return out, float(np.mean(spans))


def evaluate(cfg):
    from src.embed import Embedder
    emb = Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                   cache_folder=cfg.models_dir)
    gold = [json.loads(l) for l in open(run.GOLD)]
    gold = [g for g in gold if not g["skip"] and not position._BAD_Q.search(g["query"])]
    quiz = position._quiz_items()
    qg = np.vstack([emb.embed_query(g["query"]) for g in gold]).astype(np.float32)
    qq = np.vstack([emb.embed_query(g["query"]) for g in quiz]).astype(np.float32)

    arms = ["base", "crumbs", "win480", "stride", "s2b", "s2b_base"]
    res = {}
    for arm in arms:
        rows, E = run._load_arm(arm)
        rg, sg = _ranks_dedup(qg, rows, E, gold)
        rq, sq = _ranks_dedup(qq, rows, E, quiz)
        res[arm] = {"gold": rg, "quiz": rq, "span": (sg + sq) / 2, "n": len(rows)}
        print(f"{arm}: done", flush=True)

    L = ["# Window / overlap / small-to-big follow-up", "",
         "All arms ranked identically: exact cosine, page-overlap dedup per book, top 10.",
         "`pages/hit` = average pages spanned by a returned hit (bigger = easier to hit,",
         "so compare it before crediting a win). ΔMRR = paired bootstrap 95% CI vs base.", "",
         f"## Passage gold set (n={len(gold)}, dev+test; nothing tuned)", "",
         "| arm | vectors | pages/hit | hit@1 | hit@5 | hit@10 | MRR@10 | ΔMRR vs base |",
         "|---|---|---|---|---|---|---|---|"]
    base = run._metrics(res["base"]["gold"])
    for a in arms:
        m = run._metrics(res[a]["gold"])
        d, lo, hi = run._boot_ci(base["rr"], m["rr"])
        ci = "—" if a == "base" else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        L.append(f"| {a} | {res[a]['n']} | {res[a]['span']:.2f} | {m['hit1']:.3f} | "
                 f"{m['hit5']:.3f} | {m['hit10']:.3f} | {m['mrr']:.3f} | {ci} |")
    L += ["", f"## Position quiz (n={len(quiz)}): hit@5 / MRR@10 by where the excerpt sat", ""]
    for field, order, label in (("chunk_pos", ["start", "middle", "end"], "in its base chunk"),
                                ("sec_pos", ["begin", "middle", "end"], "in its section")):
        L += [f"### Excerpt position {label}", "",
              "| arm | " + " | ".join(order) + " | all |", "|---|" + "---|" * (len(order) + 1)]
        for a in arms:
            cells = []
            for o in order + [None]:
                idx = [i for i, g in enumerate(quiz) if o is None or g.get(field) == o]
                m = run._metrics([res[a]["quiz"][i] for i in idx])
                cells.append(f"{m['hit5']:.2f} / {m['mrr']:.2f} ({len(idx)})")
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L.append("")
    # paired CI on the slice the fix targets
    idx = [i for i, g in enumerate(quiz) if g.get("chunk_pos") == "end"]
    b = run._metrics([res["base"]["quiz"][i] for i in idx])["rr"]
    L += ["### Chunk-end slice: ΔMRR vs base (paired bootstrap 95% CI)", ""]
    for a in arms[1:]:
        m = run._metrics([res[a]["quiz"][i] for i in idx])["rr"]
        d, lo, hi = run._boot_ci(b, m)
        L.append(f"- {a}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    REPORT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "build-s2b-base", "eval"])
    args = ap.parse_args()
    cfg = Config(str(HERE.parents[1] / "config.yaml"))
    if args.cmd == "build":
        build(cfg)
    elif args.cmd == "build-s2b-base":
        from transformers import AutoTokenizer

        from src.embed import Embedder
        tok = AutoTokenizer.from_pretrained(cfg.model_name)
        emb = Embedder(cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
                       cache_folder=cfg.models_dir)
        _build_s2b_base(tok, emb, cfg)
    else:
        evaluate(cfg)


if __name__ == "__main__":
    main()
