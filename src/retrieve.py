"""Retrieval pipeline and store helpers.

search() runs: ANN over-fetch -> cosine floor -> optional cross-encoder rerank
-> optional MMR diversification -> top-k. The Retriever holds the embedder,
collection, and reranker resident so the MCP server pays load costs once.
"""
import numpy as np

from src.embed import Embedder
from src.ingest import get_collection
from src.rerank import Reranker
from src.titles import clean_title


class Retriever:
    def __init__(self, cfg):
        self.cfg = cfg
        _, self.coll = get_collection(cfg)
        self.embedder = Embedder(
            cfg.model_name, cfg.device, cfg.use_fp16, cfg.query_prefix,
            cache_folder=cfg.models_dir,
        )
        self.reranker = Reranker(
            cfg.rerank_model,
            device=self.embedder.device,
            cache_folder=cfg.models_dir,
            batch_size=cfg.rerank_batch_size,
        ) if cfg.rerank_enabled else None

    # -- main search -------------------------------------------------------
    def _sources_in(self, folder):
        """Source paths under a top-level folder (cached; Chroma has no prefix filter)."""
        if not hasattr(self, "_src_cache"):
            from src.store import iter_metadata
            self._src_cache = sorted({m.get("source", "") for m in iter_metadata(self.coll)})
        pre = folder.strip("/") + "/"
        return [s for s in self._src_cache if s.startswith(pre)]

    def search(self, text, k=5, source=None, contains=None,
               rerank=None, mmr=None, min_sim=None, folder=None, kind=None):
        cfg = self.cfg
        rerank = cfg.rerank_enabled if rerank is None else rerank
        mmr = cfg.mmr_enabled if mmr is None else mmr
        min_sim = cfg.min_sim if min_sim is None else min_sim
        cand_k = max(cfg.candidate_k, k)

        qemb = self.embedder.embed_query(text)
        clauses = []
        if source:
            clauses.append({"source": source})
        elif folder:
            srcs = self._sources_in(folder)
            if not srcs:
                return []
            clauses.append({"source": {"$in": srcs}})
        if kind == "figure":
            clauses.append({"kind": "figure"})
        where = (clauses[0] if len(clauses) == 1
                 else {"$and": clauses} if clauses else None)
        where_document = {"$contains": contains} if contains else None
        use_pieces = cfg.pieces_enabled and kind != "figure"
        res = self.coll.query(
            query_embeddings=[qemb.tolist()],
            # pieces crowd the candidate list (~5 per chunk), so over-fetch
            n_results=cand_k * (cfg.piece_overfetch if use_pieces else 1),
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        hits = self._to_hits(res)
        if use_pieces:
            hits = self._group_pieces(hits)[:cand_k]
        hits = [h for h in hits if h["sim"] >= min_sim]
        if kind == "text":
            hits = [h for h in hits if h["kind"] != "figure"]
        if not hits:
            return []

        # Stage 2: cross-encoder rerank (sets each hit's primary score).
        if rerank and self.reranker is not None:
            scores = self.reranker.rerank(text, [h["text"] for h in hits])
            if scores is not None:
                for h, s in zip(hits, scores):
                    h["rerank"] = s
                hits.sort(key=lambda h: h["rerank"], reverse=True)

        # Stage 3: MMR diversification (counters near-duplicate passages).
        if mmr and len(hits) > k:
            hits = self._mmr(qemb, hits, k, cfg.mmr_lambda)
        else:
            hits = hits[:k]
        return hits

    def _group_pieces(self, hits):
        """Small-to-big: map piece hits to their parent chunk, score each chunk
        by the BEST of its own vector and its pieces' vectors, and return the
        chunks (fetching any parent that wasn't itself a candidate)."""
        best, chunks = {}, {}
        for h in hits:
            pid = h["meta"].get("parent") if h["kind"] == "piece" else h["id"]
            if not pid:
                continue
            if h["kind"] != "piece":
                chunks[pid] = h
            if pid not in best or h["sim"] > best[pid][0]:
                best[pid] = (h["sim"], h["kind"] == "piece")
        missing = [pid for pid in best if pid not in chunks]
        if missing:
            got = self.coll.get(ids=missing,
                                include=["documents", "metadatas", "embeddings"])
            embs = got.get("embeddings")
            for i, (pid, doc, meta) in enumerate(zip(got["ids"], got["documents"],
                                                     got["metadatas"])):
                chunks[pid] = self._make_hit(pid, doc, meta, 0.0,
                                             embs[i] if embs is not None else None)
        out = []
        for pid, (sim, via_piece) in best.items():
            if pid in chunks:
                h = chunks[pid]
                h["sim"], h["via_piece"] = sim, via_piece
                out.append(h)
        out.sort(key=lambda h: h["sim"], reverse=True)
        return out

    @staticmethod
    def _make_hit(id_, doc, meta, sim, emb):
        return {
            "id": id_,
            "text": doc,
            "meta": meta,
            "sim": sim,
            "rerank": None,
            "emb": np.asarray(emb, dtype=np.float32) if emb is not None else None,
            "title": clean_title(meta.get("source", ""), meta.get("title", "")),
            "source": meta.get("source", "?"),
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
            "kind": meta.get("kind", "text"),
            "chunk_index": meta.get("chunk_index"),
        }

    def _to_hits(self, res):
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        embs = (res.get("embeddings") or [[]])[0]
        return [self._make_hit(ids[i], doc, meta, 1.0 - dist,   # cosine dist -> sim
                               embs[i] if len(embs) else None)
                for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists))]

    @staticmethod
    def _mmr(qemb, hits, k, lam):
        """Maximal Marginal Relevance. Relevance = primary score (rerank if set,
        else cosine), min-max normalized so it mixes with the cosine diversity
        penalty on a comparable [0,1] scale."""
        if any(h["emb"] is None for h in hits):
            return hits[:k]
        rel = np.array([h["rerank"] if h["rerank"] is not None else h["sim"]
                        for h in hits], dtype=np.float32)
        lo, hi = float(rel.min()), float(rel.max())
        rel = (rel - lo) / (hi - lo) if hi > lo else np.ones_like(rel)
        D = np.vstack([h["emb"] for h in hits])
        D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        sim_mat = D @ D.T  # pairwise cosine among candidates

        selected, remaining = [], list(range(len(hits)))
        while remaining and len(selected) < k:
            if not selected:
                j = int(rel[remaining].argmax())
                selected.append(remaining.pop(j))
                continue
            best, best_score = None, -1e9
            for idx in remaining:
                penalty = max(sim_mat[idx][s] for s in selected)
                score = lam * rel[idx] - (1 - lam) * penalty
                if score > best_score:
                    best, best_score = idx, score
            selected.append(best)
            remaining.remove(best)
        return [hits[i] for i in selected]

    # -- context expansion -------------------------------------------------
    def expand_context(self, source, chunk_index=None, page=None, window=1):
        """Fetch neighbouring chunks around a hit (small-to-big retrieval).

        Give either chunk_index (preferred) or a page. Returns the stitched text
        of chunks [i-window, i+window] from the same source, in reading order.
        """
        if chunk_index is None and page is None:
            raise ValueError("expand_context needs chunk_index or page")
        if chunk_index is None:
            anchor = self.coll.get(
                where={"$and": [{"source": source},
                                {"page_start": {"$lte": page}},
                                {"page_end": {"$gte": page}},
                                {"chunk_index": {"$gte": 0}}]},
                include=["metadatas"], limit=1,
            )
            metas = anchor.get("metadatas") or []
            if not metas:
                return None
            chunk_index = metas[0].get("chunk_index", 0)
        lo, hi = max(0, chunk_index - window), chunk_index + window
        got = self.coll.get(
            where={"$and": [{"source": source},
                            {"chunk_index": {"$gte": lo}},
                            {"chunk_index": {"$lte": hi}}]},
            include=["documents", "metadatas"],
        )
        rows = sorted(
            zip(got.get("documents", []), got.get("metadatas", [])),
            key=lambda r: r[1].get("chunk_index", 0),
        )
        if not rows:
            return None
        text = "\n\n".join(d for d, _ in rows)
        metas = [m for _, m in rows]
        return {
            "source": source,
            "title": clean_title(source, metas[0].get("title", "")),
            "page_start": min(m.get("page_start") for m in metas),
            "page_end": max(m.get("page_end") for m in metas),
            "chunk_index_range": [lo, hi],
            "text": text,
        }


def format_hits(hits):
    """Render search hits with citations (clean title, page range, scores)."""
    if not hits:
        return "No results above the relevance floor."
    out = []
    for i, h in enumerate(hits, 1):
        ps, pe = h["page_start"], h["page_end"]
        pages = f"p.{ps}" if ps == pe else f"pp.{ps}-{pe}"
        score = f"sim={h['sim']:.3f}"
        if h.get("rerank") is not None:
            score += f"  rerank={h['rerank']:.2f}"
        snippet = " ".join(h["text"].split())
        if len(snippet) > 400:
            snippet = snippet[:400] + "…"
        tag = "  [FIGURE description]" if h.get("kind") == "figure" else ""
        loc = f"  chunk_index={h['chunk_index']}" if h.get("chunk_index") is not None else ""
        out.append(f"[{i}] {h['title']} ({pages})  {score}{tag}\n"
                   f"    source: {h['source']}{loc}\n    {snippet}")
    return "\n\n".join(out)


def format_refs(retr, queries, folders, k=2, chars=600):
    """Markdown digest: for each query, the top hits in each folder, deduplicated
    across queries by (source, page, kind). Every excerpt carries its citation."""
    seen, out = set(), []
    for q in queries:
        rows = []
        for folder in folders:
            for h in retr.search(q, k=k, folder=folder):
                key = (h["source"], h["page_start"], h["kind"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(h)
        if not rows:
            continue
        out.append(f"### {q}")
        for h in rows:
            ps, pe = h["page_start"], h["page_end"]
            pages = f"p.{ps}" if ps == pe else f"pp.{ps}-{pe}"
            what = ("figure description (written by a local vision model)"
                    if h["kind"] == "figure" else "passage")
            text = " ".join(h["text"].split())
            if len(text) > chars:
                text = text[:chars] + "…"
            out.append(f"- **{h['title']}, {pages}** ({what}, sim {h['sim']:.2f}): {text}")
        out.append("")
    return "\n".join(out) if out else "No references above the relevance floor."
