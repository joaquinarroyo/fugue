"""Extract PDF annotations (highlights, notes, strikeouts, ...) as Markdown.

Reads the annotations that Preview.app, Skim, PDF Expert, Adobe Acrobat and any
other standard PDF editor write *into the PDF file itself*, and prints them
grouped by page so they can be pasted into a conversation or read by an agent.

Usage:
    python .claude/skills/pdf-annotations/read_pdf_annots.py thesis/src/main.pdf
    python .claude/skills/pdf-annotations/read_pdf_annots.py thesis/src/main.pdf --json
    python .claude/skills/pdf-annotations/read_pdf_annots.py thesis/src/main.pdf -o /tmp/annots.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pymupdf

# PDF annotation subtypes worth reporting, mapped to a short human label.
KINDS: dict[int, str] = {
    pymupdf.PDF_ANNOT_TEXT: "note",
    pymupdf.PDF_ANNOT_FREE_TEXT: "textbox",
    pymupdf.PDF_ANNOT_HIGHLIGHT: "highlight",
    pymupdf.PDF_ANNOT_UNDERLINE: "underline",
    pymupdf.PDF_ANNOT_SQUIGGLY: "squiggly",
    pymupdf.PDF_ANNOT_STRIKE_OUT: "strikeout",
    pymupdf.PDF_ANNOT_INK: "ink",
    pymupdf.PDF_ANNOT_SQUARE: "box",
    pymupdf.PDF_ANNOT_CIRCLE: "circle",
    pymupdf.PDF_ANNOT_POLYGON: "polygon",
    pymupdf.PDF_ANNOT_LINE: "line",
    pymupdf.PDF_ANNOT_CARET: "caret",
    pymupdf.PDF_ANNOT_STAMP: "stamp",
    pymupdf.PDF_ANNOT_FILE_ATTACHMENT: "attachment",
}

# Markup annotations whose quad points cover the text they refer to.
TEXT_MARKUP = {
    pymupdf.PDF_ANNOT_HIGHLIGHT,
    pymupdf.PDF_ANNOT_UNDERLINE,
    pymupdf.PDF_ANNOT_SQUIGGLY,
    pymupdf.PDF_ANNOT_STRIKE_OUT,
}


def _covered_text(page: pymupdf.Page, annot: pymupdf.Annot) -> str:
    """Return the page text under a text-markup annotation's quad points."""
    vertices = annot.vertices or []
    quads = [pymupdf.Quad(vertices[i : i + 4]) for i in range(0, len(vertices) - 3, 4)]
    # Annotations drawn without quad points (some editors omit them) still
    # carry a bounding rect; Rect.quad is the documented conversion — the Quad
    # constructor does not accept a Rect.
    if not quads:
        quads = [annot.rect.quad]
    chunks = [page.get_textbox(q.rect).strip() for q in quads]
    return " ".join(c for c in chunks if c)


def _clean(text: str) -> str:
    """Collapse the hard line breaks PDF text extraction introduces."""
    return " ".join(text.split())


def extract(pdf_path: Path) -> list[dict[str, Any]]:
    """Collect every supported annotation in reading order."""
    out: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            annots = sorted(page.annots() or [], key=lambda a: (a.rect.y0, a.rect.x0))
            for annot in annots:
                kind = annot.type[0]
                if kind not in KINDS:
                    continue
                info = annot.info
                record: dict[str, Any] = {
                    "page": page.number + 1,
                    "kind": KINDS[kind],
                    "quoted": _clean(_covered_text(page, annot))
                    if kind in TEXT_MARKUP
                    else "",
                    "comment": _clean(info.get("content", "")),
                    "author": info.get("title", ""),
                    "date": info.get("modDate", "") or info.get("creationDate", ""),
                }
                out.append(record)
    return out


def to_markdown(records: list[dict[str, Any]], pdf_path: Path) -> str:
    """Render the annotation list as Markdown grouped by page."""
    if not records:
        return f"No annotations found in {pdf_path}.\n"
    lines = [f"# Annotations — {pdf_path.name}", f"\n{len(records)} annotation(s).\n"]
    current_page = None
    for rec in records:
        if rec["page"] != current_page:
            current_page = rec["page"]
            lines.append(f"\n## Page {current_page}\n")
        head = f"- **[{rec['kind']}]**"
        if rec["author"]:
            head += f" _{rec['author']}_"
        lines.append(head)
        if rec["quoted"]:
            lines.append(f"  > {rec['quoted']}")
        if rec["comment"]:
            lines.append(f"  - 💬 {rec['comment']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="path to the annotated PDF")
    parser.add_argument(
        "--json", action="store_true", help="emit JSON instead of Markdown"
    )
    parser.add_argument(
        "-o", "--out", type=Path, help="write to file instead of stdout"
    )
    args = parser.parse_args()

    if not args.pdf.is_file():
        print(f"error: no such file: {args.pdf}", file=sys.stderr)
        return 1

    records = extract(args.pdf)
    text = (
        json.dumps(records, indent=2, ensure_ascii=False)
        if args.json
        else to_markdown(records, args.pdf)
    )

    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {len(records)} annotation(s) to {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
