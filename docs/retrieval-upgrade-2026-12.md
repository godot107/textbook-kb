# Textbook KB retrieval upgrade (December 2026)

**Date:** 2026-12-18 to 2026-12-19
**Status:** in production since 2026-12-19 (`config.yaml` → `/mnt/ssd/textbook-kb-v2`)
**Scope:** all 173 books (pdf/epub) under the Textbooks drive

## Summary

The knowledge base now finds the right passage more often, mostly when the
answer sits near the end of a chunk. The fix keeps every chunk's own vector and
adds vectors for small overlapping pieces inside each chunk. Search still
returns whole chunks. Measured on the whole library:

| Test | Before (MRR) | After (MRR) | Change [95% CI] | Right passage in top 5 |
|---|---|---|---|---|
| Passage questions (n=383) | 0.712 | 0.747 | +0.035 [+0.009, +0.062] | 84% → 90% |
| Position quiz (n=258) | 0.645 | 0.770 | +0.125 [+0.083, +0.169] | 80% → 91% |
| Answer at the end of its chunk (n=107) | 0.600 | 0.792 | | |

MRR (mean reciprocal rank) is 1 when the right passage comes first, 0.5 when
it comes second, and so on. The 95% ranges come from a paired bootstrap, and
both stay above zero.

There are three other changes. The tool can now check quotes against the books
(`verify_quote`). A bug that stored some text in lowercase is fixed. And there
is a `migrate` command for carrying figures and state into a rebuilt store.

The cost is speed and disk space. A search takes about 0.6 s instead of 0.1 s,
and the store is 5.6 GB with 598,598 vectors, up from 99,064.

## Why: the serial position effect in retrieval

People remember the start and end of a list better than the middle. The work
began with a question: does the same happen in search? It does, but only at
the start:

- **The embedding model favours the start of a chunk.** In a controlled test
  (n=143), the same chunk was embedded with only the answering excerpt moved.
  The excerpt was in the top 5 for 77% of questions at the start, 65% in the
  middle and 62% at the end. For 87% of excerpts the start scored higher than
  the end. There was no recency effect.
- **Real chunks show it too.** On the position quiz (n=258), content at the end
  of its chunk was in the top 5 72% of the time, against 86% at the start. The
  book's chapter order made no difference.
- **The local LLM reader has the same lean.** qwen3:14b got 10 passages and had
  to pick the one with the answer. It was right 82% of the time when the
  passage came first and 71% when it came tenth (+0.11 [+0.04, +0.19]). Part
  of that is a habit of picking passage 1: 50 of its 122 wrong picks were
  passage 1.

## What was tried (Machine-Learning folder: 18 books, about 10,000 chunks)

| Idea | Result | Decision |
|---|---|---|
| Section titles at the top of each chunk ("breadcrumbs") | +0.020 MRR [−0.024, +0.065]; helps end-of-chunk content but costs a little at the start | not adopted |
| Starting a new chunk at each heading | +0.004 | not adopted |
| Boost from the back-of-book index | best weight on dev was 0 to 0.01; no gain | dropped |
| Larger plain windows (480 tokens) | −0.092 | rejected |
| 50% overlapping windows | −0.008 overall, +0.084 at chunk end | rejected |
| Small pieces only (128 tokens, step 64) | −0.014 on passages, +0.12 on quiz | rejected alone |
| **Hybrid: whole chunk + small pieces, best score wins** | **+0.029 [+0.003, +0.056] passages, +0.121 [+0.078, +0.167] quiz** | **adopted** |

The hybrid works because each kind of vector covers the other's weak spot.
Piece vectors catch specific facts anywhere in a chunk, because every
sentence is near the start of some piece. Whole-chunk vectors still win on
questions about a passage as a whole. A hit covers the same number of pages
as before (1.13), so the gain does not come from returning bigger chunks.

## What changed in the code

- **Ingest** (`src/ingest.py`, `src/chunk.py`): when `pieces.enabled`, each
  chunk also gets 128-token pieces, step 64 (`kind="piece"`, `parent=<chunk id>`).
- **Search** (`src/retrieve.py`): fetches 8× more candidates, groups pieces by
  parent chunk, and scores each chunk by its best vector. It returns the whole
  chunk, so callers see no change. Reranking, MMR, figures and
  `expand_context` work as before.
- **Counts and audits** (`src/store.py`): `iter_metadata` skips pieces, so
  source lists, duplicate checks and the audit count chunks only.
- **Lowercase bug fix** (`src/chunk.py`): long paragraphs used to be split by
  decoding tokens with BGE's uncased tokenizer, which stored them in
  lowercase. They are now cut from the original text by character offset.
  The rebuild fixed all stored text.
- **Source grounding** (`src/grounding.py`, MCP tool `verify_quote`): checks
  that a quoted sentence appears word for word on the cited page (±1 page),
  ignoring case, spacing, hyphenation and punctuation. Quotes must be at least
  20 characters, and "..." splits a quote into parts that are checked
  separately. In the reader test, 5–10% of the LLM's quotes were invented, so
  quotes should be checked before anyone relies on them.
- **Migrate** (`cli.py migrate --from OLD`): copies figure entries, the
  figures manifest and exclusions into a rebuilt store.
- **Config**: a `pieces:` block (`enabled`, `piece_tokens` 128, `piece_step`
  64, `overfetch` 8).

## The rebuild

- Started 2026-12-18 21:50. It was paused at book 96 of 173 to free the GPU,
  then resumed by the night queue at 01:39 on 12-19 and finished at 02:26.
- Result: 41,800 chunks, 211,637 pieces and 670 figures (598,598 vectors,
  5.6 GB) at `/mnt/ssd/textbook-kb-v2`.
- The live check (`experiments/context_chunking/live_check.py` →
  `LIVE_CHECK.md`) compared the old and new stores through the normal search
  code. Spot queries kept the same top result. `verify_quote` found a real
  sentence and rejected a made-up one.

## Follow-up fix: slow first start (12-19)

After the switch, the MCP server took about 5 minutes to answer its first call.
The startup quality audit scanned every vector, pieces included, with
OFFSET paging that rescans earlier rows on every page. On top of that, the
check that decides when to rerun the audit compared a count without pieces
to one with them, so the audit would have rerun on every start.
`iter_metadata` now asks the store for only chunks and figures, and the
audit report is keyed on the total vector count. A full scan takes 20–35 s,
the same as on the old store. The new store's audit matches the old one: 173
books, 0 duplicate groups, 1 junk title.

## Caveats

- An LLM wrote the gold and quiz questions from the passages, so they share
  the passages' wording. That makes them easier than real questions for every
  method. Only the gold pages count as a hit, so the absolute scores are
  understated.
- The quiz excerpts are about one piece long, which favours pieces. The
  passage-question gain (+0.035) is the safer number.
- All tests used one embedding model (BGE-large-en-v1.5) and one reader
  (qwen3:14b).

## Rollback

Set `chroma_path: /mnt/ssd/textbook-kb` and `pieces.enabled: false` in
`config.yaml`, then restart the MCP server. The old store will be kept for a
few days, then deleted to free 3+ GB.

## Advice for whoever uses the search results

- Put the best passage first when handing results to an LLM. That suits its
  bias toward the start.
- Ask for a verbatim quote and check it with `verify_quote` before trusting an
  answer.

## Evidence

`experiments/context_chunking/`: `README.md` (findings), `RESULTS.md`,
`POSITION_RESULTS.md`, `WINDOWS_RESULTS.md`, `LIVE_CHECK.md`, and the scripts
`run.py`, `position.py`, `windows.py` and `live_check.py`. Experiment vectors
and the reader log are in `/mnt/ssd/textbook-kb-exp/` and stay out of git
because they contain book text.
