---
name: research
description: Research papers, techniques, and related work for the Tesina thesis on GPU concurrency. Use this skill when the user asks to find papers, investigate a technique, compare approaches, understand the state of the art, or build a literature review section. Triggers on "buscar papers", "investigar", "qué dice la literatura sobre", "encuentra papers de", "related work", or any question about GPU sharing, scheduling, ensemble training, HPO efficiency, or energy in ML.
---

# Research — Finding and Synthesizing Related Work

## How to frame a search

Search directly with `WebSearch` / `WebFetch`, and check `thesis/docs/papers/` first — a good
share of the relevant literature is already downloaded. Every query should pin three
things, or the results come back too broad to use:

1. The specific question.
2. Which part of the thesis it serves — performance, energy, scheduling, workload type.
3. Whether you want new papers, a summary of known ones, or a comparison.

**Well-framed examples:**

```
CUDA MPS for concurrent DNN training. Training, not inference; T4 or Turing-class;
2019 onward. Connect to wall-clock and GPU-utilization trade-offs.
```

```
Energy efficiency in parallel GPU training. Specifically: papers comparing sequential
vs concurrent training energy cost.
```

```
Parallel hyperparameter optimization on a single GPU, 2-3 recent papers. Compare their
approach to Ray Tune's fractional GPU allocation.
```

## Research topics mapped to thesis sections

| Thesis area | Search topic | Key terms |
|-------------|-------------|-----------|
| GPU sharing mechanisms | MPS, time-slicing, spatial partitioning | `CUDA MPS`, `GPU multiplexing`, `MIG` |
| Concurrent DNN training | Collocated training jobs | `co-located training`, `GPU sharing DNN` |
| Scheduling & resource estimation | Job packing, VRAM estimation | `GPU memory scheduling`, `DNN workload packing` |
| Ensemble training efficiency | Parallel replicas | `deep ensemble training`, `parallel ensemble` |
| HPO on single GPU | Tuning under memory budget | `hyperparameter optimization GPU memory`, `Ray Tune` |
| Energy & power | Training energy cost | `ML training energy`, `MLPerf power`, `carbon-aware training` |

## What to report back

For each relevant paper:
- Title, year, venue
- Relevance to the thesis (1-3 sentences)
- Key finding
- Whether it is already in `thesis/docs/papers/`

Then a synthesis paragraph connecting the findings to the thesis research questions —
not a list of summaries.

## After research: next steps

- If a new paper is relevant → download it and place in `thesis/docs/papers/`
- If it supports or contradicts a thesis claim → note it for the corresponding thesis section
- If it describes a competing technique → add to the "related work" comparison table

## Systematic rigor (adapted from the `literature-review` skill)

For the related-work chapter, borrow the reproducible-review discipline — without the
biomedical machinery (PubMed/PRISMA/parallel-web are not needed for a CS thesis):

- **Log every search.** Record the query string, source (arXiv, Semantic Scholar, ACM DL,
  IEEE Xplore, Google Scholar), date, and result count. A review whose search cannot be
  reproduced is not systematic. Keep this log alongside `thesis/docs/papers/`.
- **Search ≥3 sources.** Any single engine misses papers. For this thesis: arXiv +
  Semantic Scholar + one of ACM DL / IEEE Xplore. Include preprints (arXiv) for recent
  MPS/MIG/scheduling work.
- **Synthesize by theme, not by paper.** Group findings by topic (GPU sharing mechanism,
  scheduling, energy, HPO) and compare/contrast — never a paper-by-paper walkthrough.
- **Verify before citing.** Confirm title/authors/venue/year against the actual source
  (DOI or PDF), not a secondary listing. Use IEEE citation style (this thesis's convention).
- **Common pitfalls:** single-source search, undocumented queries, study-by-study
  summaries, unverified citations, terms too broad or too narrow (include synonyms:
  "GPU sharing" / "GPU multiplexing" / "co-located training").
