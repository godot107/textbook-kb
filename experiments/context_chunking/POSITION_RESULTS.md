## Retrieval by position (quiz, n=258, exact cosine, no boost)

hit = same book, overlapping pages; hit@5 / MRR@10, n per cell in brackets

### Position of the excerpt in its SECTION

| arm | begin hit@5 / MRR (n) | middle hit@5 / MRR (n) | end hit@5 / MRR (n) |
|---|---|---|---|
| base | 0.81 / 0.62 (86) | 0.85 / 0.68 (88) | 0.71 / 0.63 (84) |
| breaks | 0.84 / 0.64 (86) | 0.85 / 0.67 (88) | 0.74 / 0.64 (84) |
| crumbs | 0.78 / 0.59 (86) | 0.82 / 0.72 (88) | 0.80 / 0.69 (84) |
| both | 0.78 / 0.60 (86) | 0.82 / 0.72 (88) | 0.80 / 0.69 (84) |

### Position of the excerpt in its base CHUNK

| arm | start hit@5 / MRR (n) | middle hit@5 / MRR (n) | end hit@5 / MRR (n) |
|---|---|---|---|
| base | 0.86 / 0.67 (92) | 0.83 / 0.68 (48) | 0.72 / 0.60 (107) |
| breaks | 0.86 / 0.68 (92) | 0.85 / 0.70 (48) | 0.75 / 0.60 (107) |
| crumbs | 0.82 / 0.65 (92) | 0.79 / 0.65 (48) | 0.79 / 0.69 (107) |
| both | 0.82 / 0.66 (92) | 0.79 / 0.66 (48) | 0.79 / 0.69 (107) |

### Position of the section in the BOOK

| arm | start hit@5 / MRR (n) | middle hit@5 / MRR (n) | end hit@5 / MRR (n) |
|---|---|---|---|
| base | 0.78 / 0.60 (67) | 0.80 / 0.65 (95) | 0.80 / 0.67 (96) |
| breaks | 0.81 / 0.59 (67) | 0.81 / 0.67 (95) | 0.81 / 0.67 (96) |
| crumbs | 0.82 / 0.66 (67) | 0.83 / 0.71 (95) | 0.75 / 0.63 (96) |
| both | 0.82 / 0.67 (67) | 0.83 / 0.72 (95) | 0.75 / 0.63 (96) |

## Embedding position bias (BGE, controlled; n=143 excerpts)

Same chunk text, only the excerpt's position changes. Higher similarity and a
lower rank (among all Machine-Learning chunks) = easier to retrieve.

| excerpt at | mean cosine | Δ vs start | median rank | hit@5 | hit@10 |
|---|---|---|---|---|---|
| start | 0.7735 | +0.0000 | 1 | 0.77 | 0.87 |
| middle | 0.7477 | -0.0259 | 2 | 0.65 | 0.75 |
| end | 0.7405 | -0.0331 | 3 | 0.62 | 0.71 |

Share of excerpts scoring higher at the start than the middle: 0.79; than the end: 0.87

## Reader test: lost in the middle + source grounding (qwen3:14b, 10 passages, question last)

The right passage is placed at each position among 9 hard distractors. The model
must name a passage and copy a supporting sentence; code checks the quote.

- **picked right**: named the passage that holds the answer
- **quote real**: the quote is word-for-word in the passage it cited (honest citation)
- **grounded+right**: the quote is word-for-word in the right passage
- **invented**: the quote appears in none of the 10 passages

| position | picked right | quote real | grounded+right | invented | n |
|---|---|---|---|---|---|
| 1 | 0.820 | 0.950 | 0.800 | 0.050 | 100 |
| 3 | 0.750 | 0.880 | 0.700 | 0.100 | 100 |
| 5 | 0.750 | 0.910 | 0.700 | 0.090 | 100 |
| 7 | 0.750 | 0.890 | 0.710 | 0.100 | 100 |
| 10 | 0.710 | 0.920 | 0.690 | 0.070 | 100 |

