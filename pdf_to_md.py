#!/usr/bin/env python3
"""
pdf_to_md.py — Convert a PDF into Markdown using a local Gemma 4 vision model
via Ollama, extracting embedded figures and intelligently rendering them.

Pipeline (per page):
  1. Render the page to a high-resolution PNG (preserves small text for OCR).
  2. Extract embedded raster figures from the page and save them to images/.
  3. Send the page image to the model and ask for faithful Markdown, inserting a
     placeholder token wherever each figure appears.
  4. Analyze each figure individually:
       - If it is a schematic/diagram, generate an equivalent **Mermaid** diagram
         and substitute it in place of the image.
       - Otherwise, keep the image embed and attach a model-written **description**
         as its alt text / caption.

The model reads pixels and emits text; it cannot output image bytes. So figures
are pulled straight from the PDF with PyMuPDF, and the model decides where they
belong, describes them, and (for diagrams) reconstructs them as Mermaid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import fitz  # PyMuPDF
from tqdm import tqdm

try:
    import ollama
except ImportError:  # pragma: no cover
    sys.exit("The 'ollama' package is required. Install it with: pip install ollama")


# --- Prompts ---------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise document-to-Markdown converter. You are given an image "
    "of a single page from a document. Transcribe it into clean, faithful "
    "GitHub-Flavored Markdown.\n"
    "Rules:\n"
    "- Preserve the natural reading order, headings, lists, blockquotes, and "
    "emphasis.\n"
    "- Reconstruct tables as Markdown tables.\n"
    "- Render code or monospaced content in fenced code blocks.\n"
    "- Transcribe text exactly; do NOT summarize, translate, or add commentary.\n"
    "- Do NOT wrap your entire answer in a code fence.\n"
    "- If the page is blank, return an empty response."
)

FIGURE_INSTRUCTIONS = (
    "\n\nThis page contains {n} figure(s). Insert the following placeholder "
    "token(s), each on its own line, at the EXACT position where the "
    "corresponding figure appears in the page, in order of appearance:\n{tokens}\n"
    "Copy each token verbatim, use each token exactly once, and do NOT write your "
    "own Markdown image syntax or describe the figures yourself — the tokens will "
    "be replaced automatically later."
)

# Supported Mermaid diagram types the model may produce.
MERMAID_DIAGRAM_TYPES = (
    "flowchart / graph, sequenceDiagram, classDiagram, stateDiagram-v2, "
    "erDiagram, gantt, pie, mindmap, timeline, gitGraph, journey, "
    "quadrantChart, xychart-beta"
)

FIGURE_ANALYSIS_SYSTEM = (
    "You are a figure analyst. You receive a single figure extracted from a "
    "document and must classify it and capture its content.\n"
    "A figure is a DIAGRAM only if its structure can be faithfully reproduced "
    "as a Mermaid diagram — e.g. flowcharts, architecture/box-and-arrow "
    "diagrams, sequence diagrams, state machines, entity-relationship diagrams, "
    "org charts, mind maps, or timelines.\n"
    "Photographs, screenshots, UI mockups, data plots/graphs with continuous "
    "data, icons, logos, and decorative images are NOT diagrams; classify those "
    "as IMAGE."
)

FIGURE_ANALYSIS_PROMPT = (
    "Analyze the attached figure and respond with a JSON object only.\n"
    "Fields:\n"
    '- "type": "diagram" or "image".\n'
    '- "description": one or two plain-sentence description of what the figure '
    "shows (used as a caption / alt text).\n"
    '- "mermaid": if type is "diagram", valid Mermaid source that reproduces the '
    "nodes, labels and connections you can see; otherwise an empty string.\n"
    f"Use one of these Mermaid diagram types: {MERMAID_DIAGRAM_TYPES}.\n"
    "Mermaid syntax rules (follow exactly so the diagram renders):\n"
    "- Start with the diagram-type keyword on the first line.\n"
    "- Node/participant IDs must be a single token of letters, digits or "
    "underscores only — NEVER put spaces or punctuation in an ID.\n"
    "- Put human-readable text in labels, not IDs.\n"
    "- Flowchart example:\n"
    "    flowchart TD\n"
    '        DNS["DNS Zone"] -->|configures| Cust["Customer"]\n'
    '        Cust --> Portal["HCP Portal"]\n'
    "- Sequence example (alias text after 'as' may contain spaces):\n"
    "    sequenceDiagram\n"
    "        participant DNS as DNS Zone\n"
    "        participant Cust as Customer\n"
    "        DNS->>Cust: returns record\n"
    "- Do NOT include backticks or the word 'mermaid' inside the value."
)

FIGURE_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["diagram", "image"]},
        "description": {"type": "string"},
        "mermaid": {"type": "string"},
    },
    "required": ["type", "description", "mermaid"],
}

# First-line keywords that indicate plausibly-valid Mermaid source.
MERMAID_STARTS = (
    "graph",
    "flowchart",
    "sequencediagram",
    "classdiagram",
    "statediagram",
    "erdiagram",
    "gantt",
    "pie",
    "mindmap",
    "timeline",
    "gitgraph",
    "journey",
    "quadrantchart",
    "xychart",
)


def figure_placeholder(name: str) -> str:
    """Token the page model inserts; replaced during post-processing."""
    return f"[[FIGURE:{name}]]"


def build_user_text(figure_tokens: list[str]) -> str:
    text = "Convert this page to Markdown."
    if figure_tokens:
        listing = "\n".join(f"- {tok}" for tok in figure_tokens)
        text += FIGURE_INSTRUCTIONS.format(n=len(figure_tokens), tokens=listing)
    return text


# --- PDF helpers -----------------------------------------------------------


def render_page_png(page: fitz.Page, dpi: int) -> bytes:
    """Rasterize a page to PNG bytes at the requested DPI."""
    zoom = dpi / 72.0  # PDF user space is 72 dpi
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return pix.tobytes("png")


def extract_page_figures(
    doc: fitz.Document,
    page: fitz.Page,
    page_index: int,
    images_dir: Path,
    xref_to_name: dict[int, str],
) -> list[str]:
    """
    Save embedded raster images on this page to images_dir.

    Returns the list of filenames appearing on this page. Images shared across
    multiple pages are saved once (keyed by PDF xref) and reused by name, so
    every returned filename always corresponds to a file that exists on disk.
    """
    saved: list[str] = []
    for fig_index, info in enumerate(page.get_images(full=True), start=1):
        xref = info[0]
        if xref in xref_to_name:
            saved.append(xref_to_name[xref])
            continue

        filename = f"page{page_index + 1:03d}_fig{fig_index:02d}.png"
        target = images_dir / filename
        try:
            pix = fitz.Pixmap(doc, xref)
            if pix.n - pix.alpha >= 4:  # CMYK / other -> convert to RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            pix.save(target)
            pix = None
        except Exception as exc:  # noqa: BLE001 - keep going on bad images
            tqdm.write(f"  ! could not extract image xref {xref}: {exc}")
            continue

        xref_to_name[xref] = filename
        saved.append(filename)
    return saved


# --- Model -----------------------------------------------------------------


def transcribe_page(
    client: ollama.Client,
    model: str,
    page_png: bytes,
    user_text: str,
    *,
    think: bool,
) -> str:
    """Send one page image to Gemma 4 and return its Markdown transcription."""
    # Gemma 4 best practice: place image content before the text instruction.
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text, "images": [page_png]},
        ],
        think=think,
        options={
            # Gemma 4 recommended sampling parameters.
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "num_ctx": 8192,
        },
    )
    return clean_markdown(response["message"]["content"])


def analyze_figure(
    client: ollama.Client,
    model: str,
    image_bytes: bytes,
    *,
    think: bool,
) -> dict[str, str]:
    """
    Classify a single figure and capture its content.

    Returns a dict with keys: type ("diagram"|"image"), description, mermaid.
    Falls back to a plain image classification on any error.
    """
    fallback = {"type": "image", "description": "", "mermaid": ""}
    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": FIGURE_ANALYSIS_SYSTEM},
                {
                    "role": "user",
                    "content": FIGURE_ANALYSIS_PROMPT,
                    "images": [image_bytes],
                },
            ],
            think=think,
            format=FIGURE_SCHEMA,
            options={"temperature": 0.2, "top_p": 0.95, "top_k": 64},
        )
        data = json.loads(response["message"]["content"])
    except (json.JSONDecodeError, KeyError, TypeError, ollama.ResponseError) as exc:
        tqdm.write(f"  ! figure analysis failed, treating as image: {exc}")
        return fallback

    kind = data.get("type", "image")
    return {
        "type": "diagram" if kind == "diagram" else "image",
        "description": (data.get("description") or "").strip(),
        "mermaid": strip_code_fence(data.get("mermaid") or ""),
    }


def clean_markdown(text: str) -> str:
    """Strip an accidental outer ```markdown fence the model sometimes adds."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines[0].lstrip("`").strip().lower() in ("", "markdown", "md"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines)
    return stripped.strip()


def strip_code_fence(code: str) -> str:
    """Remove an accidental ```/```mermaid fence wrapping generated code."""
    stripped = code.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines[0].lstrip("`").strip().lower() in ("", "mermaid"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines)
    return stripped.strip()


def looks_like_mermaid(code: str) -> bool:
    """Heuristic check that generated code opens with a Mermaid diagram type."""
    if not code.strip():
        return False
    first_line = code.strip().splitlines()[0].strip().lower()
    return any(first_line.startswith(start) for start in MERMAID_STARTS)


def render_figure_block(
    name: str,
    images_rel_dir: str,
    analysis: dict[str, str],
    *,
    mermaid_enabled: bool,
) -> str:
    """Turn a figure + its analysis into the Markdown that replaces its token."""
    description = analysis.get("description", "").strip()
    mermaid = analysis.get("mermaid", "").strip()

    if (
        mermaid_enabled
        and analysis.get("type") == "diagram"
        and looks_like_mermaid(mermaid)
    ):
        block = f"```mermaid\n{mermaid}\n```"
        if description:
            block += f"\n\n*Figure: {description}*"
        return block

    alt = description or name
    embed = f"![{alt}]({images_rel_dir}/{name})"
    return embed


# --- Driver ----------------------------------------------------------------


def weave_figures(
    markdown: str,
    figure_names: list[str],
    *,
    images_dir: Path,
    images_rel_dir: str,
    client: ollama.Client,
    model: str,
    analysis_cache: dict[str, dict[str, str]],
    mermaid_enabled: bool,
    think: bool,
) -> str:
    """Replace each figure placeholder with a Mermaid block or described image."""
    unplaced: list[str] = []
    for name in figure_names:
        if name in analysis_cache:
            analysis = analysis_cache[name]
        else:
            try:
                image_bytes = (images_dir / name).read_bytes()
                analysis = analyze_figure(client, model, image_bytes, think=think)
            except OSError as exc:
                tqdm.write(f"  ! could not read {name}: {exc}")
                analysis = {"type": "image", "description": "", "mermaid": ""}
            analysis_cache[name] = analysis

        block = render_figure_block(
            name, images_rel_dir, analysis, mermaid_enabled=mermaid_enabled
        )
        token = figure_placeholder(name)
        if token in markdown:
            markdown = markdown.replace(token, block)
        else:
            unplaced.append(block)

    if unplaced:
        markdown = markdown.rstrip() + "\n\n" + "\n\n".join(unplaced)
    return markdown


def convert(
    pdf_path: Path,
    out_dir: Path,
    *,
    model: str,
    dpi: int,
    extract_images: bool,
    mermaid_enabled: bool,
    think: bool,
    host: str | None,
) -> Path:
    doc = fitz.open(pdf_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_rel_dir = "images"
    if extract_images:
        images_dir.mkdir(exist_ok=True)

    client = ollama.Client(host=host) if host else ollama.Client()

    xref_to_name: dict[int, str] = {}
    analysis_cache: dict[str, dict[str, str]] = {}
    page_chunks: list[str] = []

    for i in tqdm(range(doc.page_count), desc="Pages", unit="page"):
        page = doc.load_page(i)
        figure_names: list[str] = []
        if extract_images:
            figure_names = extract_page_figures(doc, page, i, images_dir, xref_to_name)

        png = render_page_png(page, dpi)
        tokens = [figure_placeholder(name) for name in figure_names]
        user_text = build_user_text(tokens)
        markdown = transcribe_page(client, model, png, user_text, think=think)

        if figure_names:
            markdown = weave_figures(
                markdown,
                figure_names,
                images_dir=images_dir,
                images_rel_dir=images_rel_dir,
                client=client,
                model=model,
                analysis_cache=analysis_cache,
                mermaid_enabled=mermaid_enabled,
                think=think,
            )

        if markdown:
            page_chunks.append(markdown)

    doc.close()

    out_file = out_dir / f"{pdf_path.stem}.md"
    out_file.write_text("\n\n---\n\n".join(page_chunks) + "\n", encoding="utf-8")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a PDF to Markdown with Gemma 4 (via Ollama)."
    )
    parser.add_argument("pdf", type=Path, help="Path to the input PDF file.")
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=Path("output"),
        help="Output directory (default: ./output).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="gemma4:12b",
        help="Ollama model tag (default: gemma4:12b).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Render DPI; higher preserves small text for OCR (default: 200).",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Do not extract embedded figures; transcribe text/layout only.",
    )
    parser.add_argument(
        "--no-mermaid",
        action="store_true",
        help="Do not convert diagrams to Mermaid; embed all figures as images "
        "(still described).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable Gemma 4 thinking mode (slower; off by default).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama host URL (default: http://localhost:11434).",
    )
    args = parser.parse_args()

    if not args.pdf.is_file():
        sys.exit(f"Input PDF not found: {args.pdf}")

    out_file = convert(
        args.pdf,
        args.out_dir,
        model=args.model,
        dpi=args.dpi,
        extract_images=not args.no_images,
        mermaid_enabled=not args.no_mermaid,
        think=args.think,
        host=args.host,
    )
    print(f"\nDone -> {out_file}")


if __name__ == "__main__":
    main()
