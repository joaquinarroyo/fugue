---
name: research
description: Research papers, techniques, and related work for the Tesina thesis on GPU concurrency. Use this skill when the user asks to find papers, investigate a technique, compare approaches, understand the state of the art, or build a literature review section. Triggers on "buscar papers", "investigar", "qué dice la literatura sobre", "encuentra papers de", "related work", or any question about GPU sharing, scheduling, ensemble training, HPO efficiency, or energy in ML.
---

# Research — Finding and Synthesizing Related Work

## When to use this skill

Use the **`researcher`** subagent for research tasks. This skill describes how to invoke it
and what to ask for.

## How to invoke the researcher agent

Launch it via the Agent tool with a focused prompt. Include:
1. The specific topic or question
2. What aspect of the thesis it relates to (performance? energy? scheduling? workload type?)
3. Whether you want new papers, a summary of known ones, or a comparison

**Example prompts to the researcher agent:**

```
Find papers about CUDA MPS for concurrent DNN training. Focus on training (not inference),
T4 or similar Turing-class GPUs, and papers from 2019 onward. Connect findings to
wall-clock time and GPU utilization trade-offs.
```

```
Summarize what is known about energy efficiency in parallel GPU training.
Are there papers that compare sequential vs concurrent training energy costs?
```

```
Find 2-3 recent papers on parallel hyperparameter optimization on a single GPU.
Compare their approach to Ray Tune's fractional GPU allocation.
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

## Output to expect

The researcher agent returns, for each relevant paper:
- Title, year, venue
- Relevance to thesis (1-3 sentences)
- Key finding
- Whether it is already in `docs/papers/`

Followed by a synthesis paragraph connecting findings to the thesis research questions.

## After research: next steps

- If a new paper is relevant → download it and place in `docs/papers/`
- If it supports or contradicts a thesis claim → note it for the corresponding thesis section
- If it describes a competing technique → add to the "related work" comparison table

## Systematic rigor (adapted from the `literature-review` skill)

For the related-work chapter, borrow the reproducible-review discipline — without the
biomedical machinery (PubMed/PRISMA/parallel-web are not needed for a CS thesis):

- **Log every search.** Record the query string, source (arXiv, Semantic Scholar, ACM DL,
  IEEE Xplore, Google Scholar), date, and result count. A review whose search cannot be
  reproduced is not systematic. Keep this log alongside `docs/papers/`.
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
