# textbook-kb

Local semantic-search knowledge base over a library of data-science textbooks (PDF + EPUB).
Books are extracted, chunked, embedded with **BAAI/bge-large-en-v1.5** (on a GTX 1660
via sentence-transformers), and stored in a **persistent ChromaDB** collection.

## Run

```bash
# one-time, from this directory, with the project venv active:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python cli.py ingest                       # build/refresh the index (resumable)
python cli.py query "bias-variance tradeoff" -k 5
python cli.py query "gradient boosting" --no-rerank   # disable cross-encoder
python cli.py sources --filter "data mining"  # list books + exact source paths
python cli.py audit [--deep]                # data-quality report (dups/titles/garble)
python cli.py dedup [--apply]               # remove duplicate books (content-based)
python cli.py toc "<source path>"           # a book's table of contents
python cli.py eval                          # baseline vs full pipeline (recall@k, MRR)
python cli.py info
python cli.py query "complementary halo" --folder Design --kind figure
python cli.py figures [--only Lupton] [--limit-pages 3]   # caption design-book illustrations
python cli.py refs "q1" "q2" --folder Design -k 2      # cited digest (greeting-cards critic)
python cli.py --config config.v2.yaml migrate --from /mnt/ssd/textbook-kb [--state-only]  # carry figures/state into a re-ingested store
```

### Query from Claude Code (MCP)

`mcp_server.py` exposes the KB to Claude Code over stdio (registered in the
workspace-root `.mcp.json`). Tools: `search_textbooks`, `list_sources`,
`get_toc`, `expand_context`, `verify_quote`, `data_quality_report`, `collection_info`. The
embedder, collection, and reranker load **once per session** (lazily, on first
call) and stay resident — no per-query cold start. A cached data-quality health
check runs on load and warns (to stderr) when the corpus has issues. Restart
`claude` and approve the server on first use; check it with `/mcp`.

## Retrieval pipeline

**Small-to-big pieces (2026-12-18, `pieces:` in config).** Besides each chunk's own
vector, ingest can embed overlapping 128-token pieces of it (`kind="piece"`,
metadata `parent=<chunk id>`, no `chunk_index`). Search over-fetches
(`candidate_k × overfetch`), scores each chunk by the best of its vectors, and
returns whole chunks. Why: BGE weights the start of a text most (same text, answer
moved from start to end of a chunk: hit@5 0.77 → 0.62), and pieces give every
sentence a start position. Measured on Machine-Learning/: MRR +0.029 on the passage
gold set, +0.121 on the position quiz. Evidence and scripts:
`experiments/context_chunking/` (README). `iter_metadata` skips pieces by default,
so source counts, dedup and the audit see chunks only. A store must be ingested
with pieces before `pieces.enabled: true` means anything. **Production since
2026-12-19:** `config.yaml` points at `/mnt/ssd/textbook-kb-v2` (598,598 vectors:
41,800 chunks + 211,637 pieces + figures) with pieces on; whole-KB live check MRR
+0.035 (gold) / +0.125 (quiz), search ~0.6 s vs 0.1 s. Rollback: chroma_path
`/mnt/ssd/textbook-kb` + `pieces.enabled: false` (old store kept for now). Report:
`docs/retrieval-upgrade-2026-12.md`.
12-19 fix: `iter_metadata` filters chunks (`chunk_index >= 0`) and figures
(`kind=figure`) in the query, since OFFSET paging over 0.5M piece rows took >5 min;
the startup quality report is keyed on `vectors` (coll.count() includes pieces).

**Source grounding:** `src/grounding.py` + MCP `verify_quote(quote, source, page)`
check that a quoted sentence is word for word on the cited page (ignoring case,
punctuation, spacing, ligatures, hyphenation). Answers should quote one sentence
from a hit and verify it; a local reader invented quotes 5–10% of the time.

`search_textbooks` runs: ANN over-fetch (`candidate_k`) → cosine **relevance
floor** (`min_sim`, so it can honestly return nothing) → **cross-encoder rerank**
(opt-in; `bge-reranker-base`, degrades to dense-only if the model can't load) →
**MMR** diversification (`mmr_lambda`, stops near-duplicate passages crowding the
top-k) → top-k. All tunable under `retrieval:` / `rerank:` in `config.yaml`.

**Reranker is OFF by default.** On the current gold set it regressed MRR
(0.596→0.525), but that metric matches the *source book* and can't see
content-precision gains, so it's unproven, not disproven. Enable per call
(`--rerank`, or `rerank=True` on the tool). **TODO before defaulting it on:**
switch to `bge-reranker-v2-m3` and build a passage/relevance-level gold set
(current `eval/gold.yaml` is source-level and saturated at 0.93 recall). MMR is
on by default (metric-neutral, and it fixes the near-duplicate-passage problem
we actually observed).

## Layout

- `config.yaml` — all paths and tunables (model cache, chunking, HNSW, retrieval, quality).
- `src/extract.py` — PyMuPDF text extraction (PDF + EPUB, one code path) + de-hyphenation cleanup.
  Drops download-site stamp lines (`_WATERMARK`, 2026-12-29); books ingested earlier keep theirs until re-indexed.
- `src/chunk.py` — token-aware, page-tracking chunker (480-token budget, 64 overlap) +
  `pieces()` for small-to-big. Oversized paragraphs are cut from the original string by
  tokenizer offsets (until 2026-12-18 they were decoded from token ids, which stored them
  LOWERCASED because BGE's tokenizer is uncased; the old store still has that).
- `src/grounding.py` — quote verification for source grounding (`verify_quote`).
- `src/migrate.py` — copy figure entries + state files from an old store after a re-ingest.
- `src/structure.py`, `src/importance.py` — section breadcrumbs / heading breaks and
  back-of-book-index page importance. Experimental: measured no significant gain, not wired in.
- `src/embed.py` — BGE wrapper: fp16, normalize, **query-only instruction prefix**, `cache_folder`.
- `src/rerank.py` — lazy cross-encoder reranker with graceful fallback.
- `src/retrieve.py` — `Retriever`: over-fetch → floor → rerank → MMR; `expand_context`; `format_hits`.
- `src/store.py` — whole-collection scans: `list_sources`, `source_stats`, `content_duplicate_groups`.
- `src/titles.py` — clean display titles from filenames (embedded PDF titles are unreliable).
- `src/quality.py` — data-quality audit + cached on-load health check.
- `src/dedup.py` — content-based duplicate detection/removal + ingest exclude list.
- `src/toc.py` — PDF outline extraction + page→section mapping.
- `src/evaluate.py` — gold-set eval (recall@k, MRR); gold in `eval/gold.yaml`.
- `src/ingest.py` — orchestration, Chroma collection (cosine HNSW), resumable manifest,
  exclude-list + intra-book chunk dedup.
- `src/query.py` — legacy single-stage search (kept; CLI/MCP now use `retrieve.py`).
- `src/figures.py` — figure captioning: pages with images (>= `min_cover`) in `figures.folders`
  are rendered and described by a local Ollama vision model (gemma3:12b) with the page text as
  context, then BGE-embedded as `kind="figure"` entries (no `chunk_index`; ids `fig:<hash>:<page>`).
  Per-page cache `chroma_path/figures/*.jsonl`, done-books in `figures_manifest.json`.
- `cli.py` — `ingest`/`query`/`sources`/`audit`/`dedup`/`toc`/`eval`/`info`.
- `mcp_server.py` — stdio MCP server; resident `Retriever` + on-load health check.

## Key decisions / constraints

- **Figures are words, not image vectors** (2026-12-11): a local vision model describes each
  illustrated page and the description is embedded with BGE, so figures live in the same text
  index and every hit keeps book + page (pairing with the surrounding text is by page). Chosen
  over CLIP/SigLIP (weak on design concepts) and ColPali (separate multi-vector index). Limited
  to `Design/`. Consumer: the greeting-cards skill's `critique.py` → `card-critic`.
- **Filters:** `folder` (top folder; resolved to a `source $in` list since Chroma has no prefix
  match) and `kind` (`figure` via where; `text` post-filtered because text chunks have no `kind`).
- **GPU for one-off jobs:** the 1660 is nearly full (vocalinux + MCP BGE); run `ingest`/`figures`
  with `CUDA_VISIBLE_DEVICES=<5060 Ti UUID>`, and `refs` on CPU (`CUDA_VISIBLE_DEVICES=""`).
- **After any ingest, restart running MCP servers** — they hold a stale HNSW index (new
  sources missing, filtered search errors "Error finding id").

- **GPU:** GTX 1660, 6 GB. bge-large fits in fp32; `use_fp16: true` adds headroom.
  No tensor cores, so fp16 saves memory but not much time. Lower `batch_size` on OOM.
- **BGE asymmetry:** queries get the `query_prefix`; stored passages do **not**.
  This is why we embed manually instead of using Chroma's built-in embedding fn.
- **Cosine space + normalized vectors** — set at collection creation; can't change later.
- **Storage:** PDFs on the HDD (slow, one-time read). Chroma store belongs on an SSD
  (`chroma_path`). The HNSW index is RAM-resident at query time, so SATA SSD ≈ NVMe here.
- **Context limit:** bge-large is 512 tokens. If chunk fragmentation hurts retrieval,
  switch `model_name` to a long-context model (bge-m3, nomic-embed-text-v1.5) and bump
  `max_tokens` — the pipeline is otherwise model-agnostic.
- **EPUB:** MuPDF opens EPUBs natively; their "pages" are reflowed at MuPDF's default
  layout (not print pages), and `get_toc` uses the same layout so refs line up.
- **Scanned (image-only) books** have no text layer and are skipped with a warning and
  *not* recorded in the manifest — replace with an OCR'd copy and re-run `ingest`.
- **Resumability:** `chroma_path/ingest_manifest.json` tracks mtime+size per file;
  re-running `ingest` only processes new/changed PDFs (upsert keeps ids stable).
- **Source paths are identity:** chunk ids, `source` metadata, the manifest, the exclude
  list and `eval/gold.yaml` all key on the path relative to `source_dir`. The library is
  organized into topic folders with `Author - Title (Year).pdf` names; don't move/rename
  books without migrating those (re-key ids, copy stored vectors) or `ingest` will
  re-embed them and leave orphaned duplicate chunks. Course/practice material lives in
  `HDD/Practice/` and non-book leftovers in `HDD/Textbooks-extras/`, outside the KB.
- **Offline by default:** weights are cached under `models_dir`, so `config.py` sets
  `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` (config `offline: true`). Without it,
  transformers HEADs huggingface.co on load and a DNS failure hard-crashes the run
  instead of hitting the cache. Set `offline: false` (or `export HF_HUB_OFFLINE=0`)
  to download a new model/reranker.
