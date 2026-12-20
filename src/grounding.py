"""Source grounding: check that a quoted sentence really is in the cited book.

An answer built from search results should carry a word-for-word quote plus its
book and page. This module checks the quote against the stored text, so a
made-up "supporting" sentence is caught by code instead of trusted. In the
2026-12-18 reader test (experiments/context_chunking) a local model invented
the quote in 5-10% of answers even with the right passage in front of it.

Matching ignores case, punctuation, ALL whitespace, ligatures and line-break
hyphenation, because PDF text extraction varies in all of those (it even puts
spaces inside words: "pandas.Ser ies.quantile").
"""
import re
import unicodedata

MIN_CHARS = 20


def normalize(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"-\s+", "", s)                      # "regular-\nization"
    return re.sub(r"[^a-z0-9]+", "", s)             # letters and digits only


def quote_in(quote, text):
    """True if `quote` appears word for word in `text`. A quote elided with
    "..." matches when every piece is present. Quotes under MIN_CHARS letters
    and digits are too short to prove anything and return False."""
    pieces = [normalize(x) for x in re.split(r"\.\.\.|…", quote or "")]
    pieces = [x for x in pieces if x]
    if not pieces or sum(len(x) for x in pieces) < MIN_CHARS:
        return False
    hay = normalize(text)
    return all(x in hay for x in pieces)


def verify_quote(coll, quote, source, page=None, slack=1):
    """Check a quote against a book's stored chunks.

    page: the cited page; chunks within `slack` pages of it are searched (a
    sentence can straddle a page break). Without a page the whole book is
    searched, which is slower and proves less.
    Returns {"found": bool, "pages": [ps, pe] | None, "chunk_index": int | None}.
    """
    clauses = [{"source": source}, {"chunk_index": {"$gte": 0}}]
    if page is not None:
        clauses += [{"page_start": {"$lte": page + slack}},
                    {"page_end": {"$gte": page - slack}}]
    got = coll.get(where={"$and": clauses}, include=["documents", "metadatas"])
    for doc, meta in zip(got.get("documents") or [], got.get("metadatas") or []):
        if quote_in(quote, doc):
            return {"found": True, "pages": [meta.get("page_start"), meta.get("page_end")],
                    "chunk_index": meta.get("chunk_index")}
    return {"found": False, "pages": None, "chunk_index": None}
