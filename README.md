# pdf-to-md-gemma4

Convert a PDF into Markdown — text, layout, tables, and figures — using a local
**Gemma 4** vision model served by [Ollama](https://ollama.com).

Each page is rendered to a high-resolution image and sent to `gemma4:12b`, which
transcribes it to GitHub-Flavored Markdown. Embedded figures are pulled straight
out of the PDF with PyMuPDF and then analyzed individually:

- **Diagrams** (flowcharts, sequence/architecture/state diagrams, ER, mind maps,
  timelines, …) are reconstructed as a **Mermaid** diagram and embedded *in place
  of the image*, so they render as live, editable diagrams.
- **Other images** (photos, screenshots, dashboards, charts with data) are kept
  as image embeds with a model-written **description** as their alt text/caption.

> **Why extract figures separately?** A vision-language model reads *pixels* and
> emits *text* — it cannot output the raw image bytes embedded in a PDF. So we
> extract the real figures with PyMuPDF and let Gemma decide where they belong,
> describe them, and (for diagrams) reconstruct them as Mermaid.

## Pipeline

```
PDF ─┬─► render each page to PNG ──► gemma4:12b ──► Markdown + figure placeholders
     └─► extract embedded figures ─► images/*.png
                                          │
                                          ▼  (per figure)
                              gemma4:12b classifies each figure
                              ├─ diagram ─► generate Mermaid, replace placeholder
                              └─ image ───► describe, embed with alt text
                                          │
                                          ▼
                                  output/<name>.md
```

## Requirements

- [Ollama](https://ollama.com/download) installed and running
- [Conda](https://docs.conda.io/) (Miniconda/Anaconda)
- The `gemma4:12b` model pulled locally

## Setup

```bash
# 1. Create the environment (project-local at ./.conda)
conda create -y -p ./.conda python=3.12

# 2. Install Python dependencies
./.conda/bin/pip install -r requirements.txt

# 3. Pull the model (~7.6 GB)
ollama pull gemma4:12b
```

To activate the env in your own shell instead of calling `./.conda/bin/...`:

```bash
conda activate ./.conda
```

## Usage

```bash
# Basic: writes output/<pdfname>.md and output/images/*
./.conda/bin/python pdf_to_md.py path/to/document.pdf

# Custom output directory
./.conda/bin/python pdf_to_md.py document.pdf -o out/

# Higher DPI for dense or small text (better OCR, slower)
./.conda/bin/python pdf_to_md.py document.pdf --dpi 300

# Text/layout only, skip figure extraction
./.conda/bin/python pdf_to_md.py document.pdf --no-images

# Keep diagrams as images (with descriptions) instead of converting to Mermaid
./.conda/bin/python pdf_to_md.py document.pdf --no-mermaid

# Enable Gemma 4 "thinking" mode (slower, can help with complex tables)
./.conda/bin/python pdf_to_md.py document.pdf --think
```

### Options

| Flag | Default | Description |
| --- | --- | --- |
| `pdf` | — | Path to the input PDF (required). |
| `-o, --out-dir` | `output` | Output directory for the `.md` and `images/`. |
| `-m, --model` | `gemma4:12b` | Ollama model tag. |
| `--dpi` | `200` | Page render DPI. Higher preserves small text. |
| `--no-images` | off | Skip embedded-figure extraction. |
| `--no-mermaid` | off | Don't convert diagrams to Mermaid; embed all figures as (described) images. |
| `--think` | off | Enable Gemma 4 thinking mode. |
| `--host` | `localhost:11434` | Ollama server URL. |

## Output layout

```
output/
├── document.md
└── images/
    ├── page001_fig01.png
    ├── page002_fig01.png
    └── ...
```

Pages are joined with `---` horizontal rules.

## How figures become diagrams or descriptions

During page transcription the model inserts a placeholder token
(`[[FIGURE:pageNNN_figMM.png]]`) wherever a figure appears. Each extracted figure
is then sent back to the model on its own with a structured (JSON-schema)
request that returns:

- `type` — `diagram` or `image`
- `description` — a one/two sentence caption
- `mermaid` — Mermaid source (only for diagrams)

The placeholder is then replaced with either a ` ```mermaid ` block (diagrams) or
a described `![...](images/...)` embed (everything else). Figures shared across
pages are analyzed once and cached.

## Notes & tuning

- **Sampling** follows Google's recommended Gemma 4 defaults
  (`temperature=1.0`, `top_p=0.95`, `top_k=64`).
- **Image-before-text** ordering is used per Gemma 4 multimodal guidance.
- **Mermaid is best-effort.** The model reconstructs diagram structure from
  pixels, so complex diagrams may need minor manual cleanup. Invalid output is
  detected with a lightweight check and safely falls back to a described image
  embed, so you never get a broken code block. Use `--no-mermaid` to disable
  conversion entirely.
- Gemma 4 exposes a configurable *visual token budget* (70–1120) where the
  highest setting is best for OCR/document parsing. Ollama does not currently
  expose that knob via its API, so this tool maximizes fidelity through the
  render **DPI** instead — bump `--dpi` to 300 for small print.
- Bigger models generally parse documents better. If you have the VRAM, try
  `-m gemma4:31b`; for a lighter/faster run use `-m gemma4:e4b`.
- Figure extraction handles embedded **raster** images. Pure vector graphics
  (e.g. some charts) are not embedded as images and will be transcribed by the
  model as text/description rather than extracted as files.

> **Heads-up on model vision:** the `gemma4:12b-mlx` build currently has a
> broken vision encoder in Ollama (it ignores images and hallucinates). Use the
> standard `gemma4:12b` or `gemma4:e4b` builds for image/diagram understanding.

## Troubleshooting

- **`connection refused`** — make sure the Ollama app/server is running
  (`ollama serve` or launch the desktop app).
- **`model 'gemma4:12b' not found`** — run `ollama pull gemma4:12b` first, or
  point `-m` at a model you already have (`ollama list`).
