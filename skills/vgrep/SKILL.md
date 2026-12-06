---
name: vgrep
description: Search local images, screenshots, UI mocks, and diagrams semantically or by exact OCR text, and inspect resized thumbnails via MCP tools (`search_images`, `find_similar_images`, `ocr_search`, `extract_text`, `index_directory`, `preview_images`) or the `vgrep` CLI.
---

# vgrep — Semantic Image Search, OCR & Visual Preview

Use `vgrep` when you need to locate or inspect local image files (screenshots, UI captures, design mocks, diagrams, photos) by visual content, exact embedded text (OCR), or similarity to a reference image.

## Choosing the Right Tool

- **`search_images` / `vgrep`** — visual concepts, scenes, objects, colors, layouts, or diagrams (`"red error modal"`, `"cat sleeping by laptop"`).
- **`ocr_search` / `vgrep --ocr`** — exact words, error strings, stack traces, identifiers, URLs, or regexes inside screenshots and documents (pure-Rust `ocrs`, ~12 MB model, deterministic line matches).
- **`extract_text`** — verbatim OCR text lines from 1–32 known image paths without spending image tokens.
- **`find_similar_images` / `vgrep --like`** — find visually similar images to a reference file.
- **`preview_images`** — visually inspect the top 1–4 hits as resized base64 `image` blocks.

## Recommended MCP Workflow

1. **Pre-index large directories (optional)** with `index_directory`:
   - `path`: directory to scan (respects `recursive`, `include`, `exclude`, `exclude_dir`).
   - Subsequent searches reuse cached embeddings and skip unchanged or corrupt files automatically.

2. **Find candidate images** with `search_images` or `find_similar_images`:
   - `search_images`: pass `query` (e.g., `"red error banner in settings modal"`) or `queries` (array of OR patterns), plus `path`, `max_results` (default `20`), and optional `threshold`, `sort` (`"score" | "path" | "none"`), `invert`, `include`, `exclude`, `exclude_dir`.
   - `find_similar_images`: pass `image_path` to find visually similar files in `path`; `include_self` defaults to `false`.

3. **Visually inspect top hits** with `preview_images`:
   - Pass the top 1–4 returned `paths` to `preview_images` instead of guessing from filenames or loading full-resolution images.
   - Use `max_dimension` (`384`–`512` for quick triage, `32`–`2048` range) and `format` (`"jpeg"` / `"jpg"` for photos/screenshots, `"png"` for crisp UI/diagrams).
   - Returns metadata text blocks (`width`, `height`, `original_width`, `original_height`, `bytes`) alongside native MCP `image` content blocks (`image/jpeg` or `image/png`).

## Parameter Tips

- Keep `max_results` small (`5`–`10`) first, then adjust `threshold` if results are too broad or too sparse.
- Filter noisy asset trees early with `exclude_dir` (e.g., `["node_modules", ".git", "target"]`) and `include` (e.g., `["*.png", "*.webp"]`).

## CLI Equivalents (`vgrep`)

- Visual search: `vgrep -rn "error dialog" ./screenshots`
- Exact OCR text search: `vgrep --ocr -rn "connection refused" ./screenshots`
- Structured JSON output: `vgrep --json -m 5 "architecture diagram" ./docs`
- Image-to-image similarity: `vgrep --like reference.png ./assets`
- First-time setup: `vgrep` never downloads weights without permission; ask the user before running `vgrep --fetch-model` (~1.53 GB SigLIP 2), `vgrep --model tinyclip --fetch-model` (~323 MB TinyCLIP), or `vgrep --ocr --fetch-model` (~12 MB `ocrs`).
