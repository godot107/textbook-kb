"""Structure-aware chunking: give each chunk the chapter/section it belongs to.

The default chunker (src/chunk.py) packs paragraphs through a whole book in one
pass. It ignores headings, so a chunk can straddle the end of one chapter and
the start of the next, and each chunk is embedded with no idea which section it
came from. A paragraph in the middle of a section ("this estimator is unbiased
when...") often never names its topic, so its vector misses queries that do.

This module adds two independent options, so each can be measured on its own:

  breaks  - start a new chunk wherever a new outline (TOC) section begins, and
            never carry overlap across that boundary.
  crumbs  - prepend a breadcrumb ("Book > Chapter > Section") to the text that
            is EMBEDDED. The stored/displayed text stays the plain passage.

Section starts come from the PDF/EPUB outline (1-based pages, same as chunk
pages). Within a page we switch section at the paragraph that contains the
heading title; if the heading text can't be found on its page, the section
starts at the top of that page.
"""
import re

from src.chunk import Chunker, _PARA

_NORM = re.compile(r"[^a-z0-9]+")
_LEADNUM = re.compile(r"^\s*(?:chapter|part|section|appendix)?\s*[\dIVXLC]+(?:\.\d+)*[.:]?\s+",
                      re.IGNORECASE)
SEP = " › "
MIN_TOC_PAGES = 15


def _norm(s):
    return _NORM.sub(" ", s.lower()).strip()


def section_paths(toc, max_depth=3):
    """For each outline entry, its breadcrumb path (ancestors + itself), keeping
    the deepest `max_depth` levels so crumbs stay short."""
    paths, stack = [], []
    for e in toc:
        lvl = e["level"]
        stack = stack[:lvl - 1]
        while len(stack) < lvl - 1:   # malformed outlines can skip levels
            stack.append("")
        stack.append(e["title"].strip())
        paths.append([t for t in stack if t][-max_depth:])
    return paths


def _heading_keys(title):
    """Normalized forms of a heading to look for in page text."""
    keys = {_norm(title)}
    bare = _LEADNUM.sub("", title)
    if bare != title:
        keys.add(_norm(bare))
    return [k for k in keys if len(k) >= 4]


def assign_sections(pages, toc):
    """Split pages into paragraph units tagged with the outline entry (index into
    `toc`, or -1 before the first heading) that each one belongs to."""
    by_page = {}
    for i, e in enumerate(toc):
        by_page.setdefault(e["page"], []).append(i)

    units, cur = [], -1
    for p in pages:
        paras = [x.strip() for x in _PARA.split(p["text"]) if x.strip()]
        pending = by_page.get(p["page"], [])
        if pending:
            heads = [(_norm(x[:300]), x) for x in paras]
            match_at = {}                         # para index -> last entry starting there
            search_from = 0
            for ei in pending:
                keys = _heading_keys(toc[ei]["title"])
                for j in range(search_from, len(heads)):
                    if any(k in heads[j][0] for k in keys):
                        match_at[j] = ei
                        search_from = j
                        break
            first = min(match_at) if match_at else len(paras)
            # entries we couldn't place (or that precede the first placed one)
            # take effect at the top of the page
            unplaced = [ei for ei in pending if ei not in match_at.values()
                        and ei < (match_at[first] if match_at else 10**9)]
            if unplaced:
                cur = unplaced[-1]
            if not match_at and pending:
                cur = pending[-1]
        else:
            match_at = {}
        for j, para in enumerate(paras):
            if j in match_at:
                cur = match_at[j]
            units.append({"page": p["page"], "text": para, "sec": cur})
    return units


class StructuredChunker(Chunker):
    """Chunker with optional heading breaks and breadcrumbs (see module doc)."""

    def __init__(self, model_name, max_tokens=480, overlap_tokens=64, min_chunk_chars=64,
                 breaks=False, crumbs=False, crumb_max_tokens=60):
        super().__init__(model_name, max_tokens, overlap_tokens, min_chunk_chars)
        self.breaks, self.crumbs = breaks, crumbs
        self.crumb_max = crumb_max_tokens
        self.split_at = max_tokens - (crumb_max_tokens if crumbs else 0)

    def _crumb(self, book, paths, sec):
        parts = [book] + (paths[sec] if sec >= 0 else [])
        text = SEP.join(parts)
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) > self.crumb_max:     # keep the deepest (most specific) end
            text = "… " + self.tok.decode(ids[-(self.crumb_max - 2):]).strip()
        return text

    def chunk_book(self, pages, toc, book, n_pages=None):
        # A sparse outline (e.g. 9 entries for a 366-page book) leaves most pages
        # under the wrong heading, and a wrong crumb is worse than none, so ignore
        # outlines with fewer than one entry per MIN_TOC_PAGES pages.
        n_pages = n_pages or max((p["page"] for p in pages), default=0)
        if len(toc) < n_pages / MIN_TOC_PAGES:
            toc = []
        paths = section_paths(toc)
        raw = assign_sections(pages, toc)
        units = []
        for u in raw:
            ids = self.tok.encode(u["text"], add_special_tokens=False)
            for i in range(0, max(len(ids), 1), self.split_at):
                piece = (self.tok.decode(ids[i:i + self.split_at]).strip()
                         if len(ids) > self.split_at else u["text"])
                if piece:
                    units.append({**u, "text": piece,
                                  "ntok": min(len(ids) - i, self.split_at)})
                if len(ids) <= self.split_at:
                    break

        crumb_cache = {}

        def crumb_for(sec):
            if sec not in crumb_cache:
                c = self._crumb(book, paths, sec)
                crumb_cache[sec] = (c, self._ntok(c) + 2)
            return crumb_cache[sec]

        def budget(sec):
            return self.max_tokens - (crumb_for(sec)[1] if self.crumbs else 0)

        chunks, cur, cur_tok = [], [], 0
        for u in units:
            if cur and self.breaks and u["sec"] != cur[0]["sec"]:
                chunks.append(self._emit_s(cur, crumb_for))
                cur, cur_tok = [], 0               # no overlap across a section
            elif cur and cur_tok + u["ntok"] > budget(cur[0]["sec"]):
                chunks.append(self._emit_s(cur, crumb_for))
                cur, cur_tok = self._carry_overlap(cur)
                if self.breaks and cur and cur[0]["sec"] != u["sec"]:
                    cur, cur_tok = [], 0
                start_sec = cur[0]["sec"] if cur else u["sec"]
                if cur_tok + u["ntok"] > budget(start_sec):
                    cur, cur_tok = [], 0
            cur.append(u)
            cur_tok += u["ntok"]
        if cur:
            chunks.append(self._emit_s(cur, crumb_for))
        return [c for c in chunks if len(c["text"]) >= self.min_chunk_chars]

    def _emit_s(self, units, crumb_for):
        c = self._emit(units)
        c["sec"] = units[0]["sec"]
        c["crumb"] = crumb_for(units[0]["sec"])[0]
        c["embed_text"] = (c["crumb"] + "\n\n" + c["text"]) if self.crumbs else c["text"]
        return c
