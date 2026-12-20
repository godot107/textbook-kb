"""Before/after check on the LIVE pipeline: old store vs re-ingested store.

Runs the passage gold set and the position quiz through src.retrieve.Retriever
(the code MCP uses: HNSW, relevance floor off, rerank/MMR off so only the
vectors differ) against two configs, and writes LIVE_CHECK.md. Also prints a
few spot queries from other folders and a verify_quote smoke test.

  python experiments/context_chunking/live_check.py \
      --old config.yaml --new config.v2.yaml
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import position  # noqa: E402
import run  # noqa: E402
from src.config import Config  # noqa: E402

OUT = HERE / "LIVE_CHECK.md"
SPOT = [("Design", "contrast between type sizes creates hierarchy"),
        ("Causal-Inference", "instrumental variable exclusion restriction"),
        ("Statistics", "posterior predictive check"),
        ("Finance", "duration and convexity of a bond")]


def _ranks(retr, items, k=10):
    ranks = []
    for g in items:
        hits = retr.search(g["query"], k=k, folder="Machine-Learning",
                           rerank=False, mmr=False, min_sim=0.0, kind="text")
        lo, hi = g["pages"]
        ranks.append(next((i for i, h in enumerate(hits, 1) if h["source"] == g["source"]
                           and h["page_start"] <= hi and h["page_end"] >= lo), None))
    return ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=str(ROOT / "config.yaml"))
    ap.add_argument("--new", default=str(ROOT / "config.v2.yaml"))
    args = ap.parse_args()
    from src.retrieve import Retriever

    gold = [g for g in map(json.loads, open(run.GOLD))
            if not g["skip"] and not position._BAD_Q.search(g["query"])]
    quiz = position._quiz_items()
    res, spot, timing = {}, {}, {}
    for name, path in (("old", args.old), ("new", args.new)):
        cfg = Config(path)
        retr = Retriever(cfg)
        t = time.time()
        res[name] = {"gold": _ranks(retr, gold), "quiz": _ranks(retr, quiz),
                     "count": retr.coll.count(), "pieces": cfg.pieces_enabled}
        timing[name] = (time.time() - t) / (len(gold) + len(quiz))
        spot[name] = [(f, q, [(h["title"][:50], h["page_start"]) for h in
                              retr.search(q, k=3, folder=f)]) for f, q in SPOT]
        if name == "new":
            from src.grounding import verify_quote
            h = retr.search("bias-variance tradeoff", k=1, folder="Machine-Learning")[0]
            sent = max(h["text"].split(". "), key=len)[:200]
            ok = verify_quote(retr.coll, sent, h["source"], page=h["page_start"])
            bad = verify_quote(retr.coll, "Gradient boosting always beats every "
                               "neural network on images", h["source"], page=h["page_start"])
            res[name]["verify"] = (ok["found"], bad["found"])
        del retr

    L = ["# Live check: old store vs re-ingested store (Retriever, HNSW, k=10)", "",
         f"old: {res['old']['count']} vectors · new: {res['new']['count']} vectors "
         f"(pieces={res['new']['pieces']}) · mean query time old "
         f"{timing['old']*1000:.0f} ms, new {timing['new']*1000:.0f} ms", "",
         "| set | n | old MRR | new MRR | ΔMRR [95% CI] | old hit@5 | new hit@5 |",
         "|---|---|---|---|---|---|---|"]
    for setname, items in (("passage gold", gold), ("position quiz", quiz)):
        mo, mn = run._metrics(res["old"][setname.split()[1]]), run._metrics(
            res["new"][setname.split()[1]])
        d, lo, hi = run._boot_ci(mo["rr"], mn["rr"])
        L.append(f"| {setname} | {len(items)} | {mo['mrr']:.3f} | {mn['mrr']:.3f} | "
                 f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {mo['hit5']:.3f} | {mn['hit5']:.3f} |")
    end = [i for i, g in enumerate(quiz) if g.get("chunk_pos") == "end"]
    me = [run._metrics([res[n]["quiz"][i] for i in end])["mrr"] for n in ("old", "new")]
    L += ["", f"Chunk-end quiz items (n={len(end)}): MRR old {me[0]:.3f} -> new {me[1]:.3f}", ""]
    if "verify" in res["new"]:
        ok, bad = res["new"]["verify"]
        L.append(f"verify_quote smoke test: real sentence found={ok} (want True), "
                 f"made-up sentence found={bad} (want False)")
    L += ["", "## Spot queries (top 3, default pipeline)", ""]
    for (f, q, old_hits), (_, _, new_hits) in zip(spot["old"], spot["new"]):
        L.append(f"- **{f}: {q}**  \n  old: {old_hits}  \n  new: {new_hits}")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
