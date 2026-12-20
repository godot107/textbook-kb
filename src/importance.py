"""Page importance from a book's own back-of-book index.

An index is a list of the pages the author (or a professional indexer) judged
worth pointing a reader to. Pages that many index entries cite are where the
book's key ideas are defined and discussed, so the count of index references
per page is a free, expert-made importance signal.

The index prints *printed* page numbers ("bias, 37, 219-223"), while chunks
store 1-based PDF page positions, so we map printed -> PDF pages with the PDF's
page labels when it has them, or else with an offset learned from the page
numbers printed in the page headers/footers.
"""
import re
from collections import Counter

import fitz

import src.extract  # noqa: F401  (silences MuPDF EPUB CSS warnings)

_INDEX_TITLE = re.compile(r"^\s*(?:subject\s+|general\s+)?index\s*$", re.IGNORECASE)
# A page reference: a number (or range) after a comma or at the start of a line,
# e.g. "bias, 37, 219-223" or a continuation line "  412, 415". Numbers inside
# entry names ("L1 regularization", "2-norm") have no comma before them.
_REF = re.compile(r"(?:,|^)\s*(\d{1,4})(?:\s*[–—-]\s*(\d{1,4}))?(?=\s*(?:,|;|$|\n|[a-zA-Z]{0,2}\b))",
                  re.MULTILINE)
_LONE_NUM = re.compile(r"^\s*(\d{1,4})\s*$")
MAX_RANGE = 15
RANGE_BONUS = 2.0


def _index_span(doc, toc):
    """(first, last) 1-based PDF pages of the index, or None."""
    n = doc.page_count
    for i, (lvl, title, page) in enumerate(toc):
        if _INDEX_TITLE.match(title or "") and page >= 1:
            end = n
            for lvl2, _, page2 in toc[i + 1:]:
                if lvl2 <= lvl and page2 > page:
                    end = page2 - 1
                    break
            return page, end
    # no outline entry: look for a page in the last 10% that starts with "Index"
    for p in range(int(n * 0.9), n):
        first = doc[p].get_text("text").strip().split("\n", 1)[0]
        if _INDEX_TITLE.match(first):
            return p + 1, n
    return None


def _printed_to_pdf(doc):
    """Map printed page number (int) -> 1-based PDF page."""
    labels = {}
    if doc.get_page_labels():
        for i in range(doc.page_count):
            lab = doc[i].get_label()
            if lab and lab.isdigit():
                labels.setdefault(int(lab), i + 1)
        if len(labels) > doc.page_count * 0.5:
            return lambda n: labels.get(n)
    # fallback: offset = pdf_page - printed_number, voted over header/footer numbers
    votes = Counter()
    for i in range(0, doc.page_count, max(1, doc.page_count // 120)):
        lines = [l for l in doc[i].get_text("text").split("\n") if l.strip()]
        for line in lines[:2] + lines[-2:]:
            m = _LONE_NUM.match(line)
            if m:
                votes[(i + 1) - int(m.group(1))] += 1
    if not votes:
        return lambda n: None
    off, count = votes.most_common(1)[0]
    n_pages = doc.page_count
    if count < 5:
        return lambda n: None
    return lambda n: n + off if 1 <= n + off <= n_pages else None


def index_page_counts(path, toc=None):
    """{pdf_page: weighted index-reference score} for one book ({} if no index)."""
    doc = fitz.open(path)
    try:
        toc = [(e["level"], e["title"], e["page"]) for e in toc] if toc else doc.get_toc(simple=True)
        span = _index_span(doc, toc)
        if not span:
            return {}
        to_pdf = _printed_to_pdf(doc)
        text = "\n".join(doc[p - 1].get_text("text") for p in range(span[0], span[1] + 1))
    finally:
        doc.close()
    # Weighting, so main treatments beat passing mentions:
    #  - each index line shares one unit of weight across its references (an
    #    entry pointing to 8 places says less about each than one pointing to 1);
    #    this keeps overview pages ("Organization of This Book" mentions every
    #    method once) from topping the list;
    #  - a page RANGE ("lasso, 219-227") marks where a topic is actually taught,
    #    so every page in it gets the full reference weight x RANGE_BONUS.
    counts = Counter()
    for line in text.split("\n"):
        refs = []
        for m in _REF.finditer(line):
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.group(2) else lo
            if hi < lo:                  # "219-23" style abbreviated range
                hi = (int(str(lo)[: len(str(lo)) - len(str(hi))] + str(hi))
                      if len(str(hi)) < len(str(lo)) else lo)
            if hi - lo > MAX_RANGE:
                hi = lo
            refs.append((lo, hi))
        if not refs:
            continue
        w = 1.0 / len(refs)
        for lo, hi in refs:
            bonus = RANGE_BONUS if hi > lo else 1.0
            for printed in range(lo, hi + 1):
                pdf = to_pdf(printed)
                if pdf and not (span[0] <= pdf <= span[1]):
                    counts[pdf] += w * bonus
    return dict(counts)


def chunk_importance(counts, page_start, page_end, book_max):
    """0..1 score for a chunk: log-scaled max index count over its pages,
    relative to the book's busiest page. 0 for books without an index."""
    import math
    if not counts or not book_max:
        return 0.0
    c = max(counts.get(p, 0) for p in range(page_start, page_end + 1))
    return math.log1p(c) / math.log1p(book_max)
