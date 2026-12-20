# Context chunking, importance and serial position (2026-12-18)

Question: textbook chunks lose their chapter/section context, and information in
the middle of a context is often handled worse than at its start or end (the
serial position effect; "lost in the middle" for LLMs). Does that hurt this KB,
and what fixes it? Folder: `Machine-Learning/` (18 books, ~10k chunks). All local:
BGE on the 5060 Ti, questions and reader by `qwen3:14b` in Ollama.

Scripts: `run.py` (build arms, passage gold set, eval) and `position.py`
(position quiz, retrieval by position, controlled embedding test, reader test).
Full tables: `RESULTS.md`, `POSITION_RESULTS.md`. Vectors, extraction cache and
reader log: `/mnt/ssd/textbook-kb-exp/context_chunking/` (book text stays off git).

## Findings

1. **Section context (breadcrumbs, heading breaks) and index importance: no
   significant gain.** Passage-level gold (383 questions; test half n=186):
   base MRR@10 0.690; breadcrumbs +0.020 [95% CI −0.024, +0.065]; heading
   breaks +0.004. The index-importance boost was tuned to β=0 or 0.01 on the dev
   half and never helped. Baseline is already strong (hit@10 0.91).
2. **BGE has a strong primacy bias.** Controlled test (n=143): same chunk, only
   the answering excerpt moved. hit@5 0.77 at the start, 0.65 middle, 0.62 end;
   87% of excerpts score higher at the start than the end. No recency effect.
3. **It shows in real chunks too** (position quiz, n=258): content at the end of
   its chunk hit@5 0.72 vs 0.86 at the start. Breadcrumbs lift chunk-end and
   section-end content (0.72→0.79, 0.71→0.80) but cost a little at the start,
   which is why their average is flat. Position of the section in the book
   (early/mid/late) doesn't matter.
4. **The reader (qwen3:14b, 10 passages) shows primacy, mild middle/end loss.**
   Picked the right passage 82% at position 1, 75% at 3/5/7, 71% at 10
   (pos1−pos10 +0.11 [+0.04, +0.19]). Part of this is a default-to-[1] habit:
   50 of 122 wrong picks were passage 1.
5. **Source grounding.** The model must quote a supporting sentence; code checks
   it word for word. Quotes were real in the cited passage 88–95% of the time;
   5–10% were invented (in none of the 10 passages), lowest at position 1.

6. **Fix that works: hybrid small-to-big** (`windows.py`, `WINDOWS_RESULTS.md`).
   Keep each chunk's own vector AND add vectors for 128-token pieces (step 64)
   inside it; a chunk scores the max over its vectors; the chunk is returned.
   Same pages per hit as base (1.13), so not a bigger-target artifact.
   Gold MRR 0.715→0.744 (+0.029 [+0.003, +0.056]); position quiz 0.643→0.764
   (+0.121 [+0.078, +0.167]); chunk-end content 0.60→0.79. Pieces alone help
   the quiz (+0.12) but not the gold set (−0.014): pieces win on specific
   questions, whole-chunk vectors on questions about a whole passage, and the
   max keeps both. 50% overlap: +0.08 on chunk-end, flat overall. Plain
   480-token windows without overlap: worse than base (−0.09 gold).
   Caveat: quiz excerpts (~600 chars) are about one piece long, which favours
   pieces; the gold-set gain is the conservative number.

## Implications

- **Adopt hybrid small-to-big** in production: ~5x more vectors (≈0.5M for the
  whole KB, ~2 GB), query over-fetch + dedup by parent chunk.
- Keep the best passage first when handing results to an LLM (works with both
  the reader's primacy and its default-to-[1] habit); require a verbatim quote
  and verify it in code before trusting an answer.
- Drop the index-importance boost.

## Side bug (production chunker)

`Chunker._split_oversized` re-decodes oversized paragraphs with BGE's uncased
tokenizer, so those chunks are stored **lowercased** with altered spacing
("5. 4 exercises"). Display/quote text should be sliced from the original
string instead (e.g. via offset mapping), then a re-ingest.

## Caveats

Gold questions were written by an LLM reading the passage, so they share its
wording (easier than real queries, for every arm). A hit requires the gold
pages; other pages that also answer count as misses, so absolute numbers
understate quality. One folder, one embedding model (BGE-large), one reader.
