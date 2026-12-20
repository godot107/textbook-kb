# Window / overlap / small-to-big follow-up

All arms ranked identically: exact cosine, page-overlap dedup per book, top 10.
`pages/hit` = average pages spanned by a returned hit (bigger = easier to hit,
so compare it before crediting a win). ΔMRR = paired bootstrap 95% CI vs base.

## Passage gold set (n=383, dev+test; nothing tuned)

| arm | vectors | pages/hit | hit@1 | hit@5 | hit@10 | MRR@10 | ΔMRR vs base |
|---|---|---|---|---|---|---|---|
| base | 9762 | 1.13 | 0.606 | 0.854 | 0.919 | 0.715 | — |
| crumbs | 10645 | 1.15 | 0.603 | 0.859 | 0.919 | 0.717 | +0.002 [-0.026, +0.029] |
| win480 | 7444 | 2.03 | 0.501 | 0.781 | 0.851 | 0.623 | -0.092 [-0.133, -0.052] |
| stride | 14879 | 2.02 | 0.585 | 0.872 | 0.937 | 0.707 | -0.008 [-0.045, +0.029] |
| s2b | 55805 | 2.03 | 0.679 | 0.885 | 0.919 | 0.769 | +0.054 [+0.017, +0.091] |
| s2b_base | 51139 | 1.14 | 0.585 | 0.864 | 0.924 | 0.701 | -0.014 [-0.049, +0.023] |

## Position quiz (n=258): hit@5 / MRR@10 by where the excerpt sat

### Excerpt position in its base chunk

| arm | start | middle | end | all |
|---|---|---|---|---|
| base | 0.85 / 0.67 (92) | 0.81 / 0.67 (48) | 0.72 / 0.60 (107) | 0.79 / 0.64 (258) |
| crumbs | 0.83 / 0.65 (92) | 0.79 / 0.65 (48) | 0.80 / 0.69 (107) | 0.81 / 0.67 (258) |
| win480 | 0.82 / 0.63 (92) | 0.77 / 0.66 (48) | 0.78 / 0.62 (107) | 0.80 / 0.63 (258) |
| stride | 0.86 / 0.71 (92) | 0.81 / 0.73 (48) | 0.81 / 0.68 (107) | 0.83 / 0.70 (258) |
| s2b | 0.86 / 0.75 (92) | 0.94 / 0.80 (48) | 0.93 / 0.81 (107) | 0.91 / 0.79 (258) |
| s2b_base | 0.90 / 0.77 (92) | 0.90 / 0.74 (48) | 0.93 / 0.78 (107) | 0.90 / 0.76 (258) |

### Excerpt position in its section

| arm | begin | middle | end | all |
|---|---|---|---|---|
| base | 0.79 / 0.61 (86) | 0.85 / 0.69 (88) | 0.71 / 0.63 (84) | 0.79 / 0.64 (258) |
| crumbs | 0.79 / 0.60 (86) | 0.82 / 0.72 (88) | 0.81 / 0.69 (84) | 0.81 / 0.67 (258) |
| win480 | 0.79 / 0.59 (86) | 0.85 / 0.71 (88) | 0.75 / 0.60 (84) | 0.80 / 0.63 (258) |
| stride | 0.83 / 0.66 (86) | 0.86 / 0.75 (88) | 0.81 / 0.70 (84) | 0.83 / 0.70 (258) |
| s2b | 0.84 / 0.74 (86) | 0.95 / 0.82 (88) | 0.93 / 0.81 (84) | 0.91 / 0.79 (258) |
| s2b_base | 0.90 / 0.74 (86) | 0.91 / 0.78 (88) | 0.90 / 0.77 (84) | 0.90 / 0.76 (258) |

### Chunk-end slice: ΔMRR vs base (paired bootstrap 95% CI)

- crumbs: +0.093 [+0.026, +0.158]
- win480: +0.022 [-0.050, +0.095]
- stride: +0.084 [+0.013, +0.160]
- s2b: +0.213 [+0.136, +0.291]
- s2b_base: +0.184 [+0.101, +0.268]

## Hybrid: whole-chunk vector + small-piece vectors, same parent (score = max)

| arm | gold MRR | gold ΔMRR [95% CI] | quiz MRR | quiz ΔMRR [95% CI] | quiz chunk-end MRR |
|---|---|---|---|---|---|
| base | 0.715 | +0.000 [+0.000, +0.000] | 0.643 | +0.000 [+0.000, +0.000] | 0.601 |
| hybrid (whole chunk + pieces, max) | 0.744 | +0.029 [+0.003, +0.056] | 0.764 | +0.121 [+0.078, +0.167] | 0.788 |
