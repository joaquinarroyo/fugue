---
name: pdf-annotations
description: Read PDF annotations (highlights, sticky notes, strikeouts) written by Preview.app, Skim, PDF Expert or Acrobat, and turn them into an actionable revision list. Use this skill when the user says they annotated / marked up / commented a PDF (typically thesis/src/main.pdf or a paper in thesis/docs/papers/) and wants those comments read, listed, or applied to the LaTeX sources.
---

# Reading PDF Annotations

The user reviews the compiled thesis (`thesis/src/main.pdf`) or a paper in a Mac PDF
editor and leaves highlights and notes **inside the PDF file**. This skill extracts them
so the feedback can be worked through comment by comment.

## Extract

```bash
source venv/bin/activate

# Markdown grouped by page (default)
python .claude/skills/pdf-annotations/read_pdf_annots.py thesis/src/main.pdf

# JSON, for programmatic filtering
python .claude/skills/pdf-annotations/read_pdf_annots.py thesis/src/main.pdf --json

# Write to a file instead of stdout (useful for long review passes)
python .claude/skills/pdf-annotations/read_pdf_annots.py thesis/src/main.pdf -o /tmp/annots.md
```

Output per annotation: page number, kind, the **highlighted text** (`>` quote) and the
user's **comment** (`💬`), plus the author name when the editor recorded one.

Requires `pymupdf` (declared in `pyproject.toml`).

## Annotation kinds recognised

`highlight`, `underline`, `squiggly`, `strikeout` — these carry the covered text, so the
quote shows exactly what the user marked. `note` (sticky note), `textbox`, `ink`, `box`,
`circle`, `polygon`, `line`, `caret`, `stamp`, `attachment` — these carry only the
comment and a position; for those, the page number is the locator.

## If the output is empty

`No annotations found` means the file has none embedded. Common causes:

- **Skim** stores notes in a sidecar/extended attributes by default. The user must export
  via *File → Export → PDF With Embedded Notes*, or the annotations never reach the file.
- The user annotated a **different copy** (e.g. a download in `~/Downloads`) rather than
  `thesis/src/main.pdf`.
- The PDF was **recompiled** after annotating — `tectonic` overwrites `main.pdf` and the
  annotations are lost. Tell the user to annotate a copy, e.g. `main-review.pdf`.

Do not silently report "no feedback"; say the file has zero embedded annotations and ask
which copy they marked up.

## How the user annotates (Mac)

- **Preview.app** — markup toolbar (⌘⇧A): highlighter for text, "Note" for comments. ⌘S
  writes them into the PDF. Simplest option, always works.
- **PDF Expert / Adobe Acrobat / Highlights** — standard annotations, all supported.
- **Skim** — supported only with embedded-notes export (see above).

## Mapping a page back to the LaTeX source

Page numbers refer to the compiled PDF; edits go in `thesis/src/src/*.tex`. To locate the
source for an annotation, grep a distinctive fragment of the quoted text:

```bash
grep -rn "fragmento del texto resaltado" thesis/src/src/
```

Chapter order in `thesis/src/main.tex`: `abstract` → `acknowledgment` → `introduction` →
`motivation` → `objective` → `struture` → `related` → `prev_concepts` → `method` →
`experiments` → `conclusions` → `appendix`. Use it to narrow the search when the quoted
text is reworded, mathematical, or lives inside a table (`table_base.tex`,
`table_hpo.tex`, `table_ablation.tex` are **generated** into `figs/<timestamp>/` and
copied in — fix them in `figs/gen_tables.py`, not by hand).

## Working through the feedback

1. Extract, and present the list to the user grouped by page.
2. Resolve them in document order, not severity order — that is how the user read them.
3. For each: locate the source, propose the edit, apply it after agreement.
4. Annotations that request new analysis (missing CI, extra experiment, a claim needing
   evidence) are *not* text edits — flag them separately, they may need `analyze-results`
   or a rerun on the VM.
5. Recompile only once at the end: `cd thesis/src && tectonic -X compile main.tex`.
   Warn the user first if they are still annotating `main.pdf` — the compile overwrites it.
