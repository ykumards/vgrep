---
name: vgrep
description: Search local images, screenshots, UI mocks, and diagrams semantically and inspect resized thumbnails via MCP tools (`search_images`, `find_similar_images`, `index_directory`, `preview_images`) or the `vgrep` CLI.
---

# vgrep — Semantic Image Search & Visual Preview

Use `vgrep` when you need to locate or inspect local image files (screenshots, UI captures, design mocks, architecture diagrams, photos) by visual content, embedded text/OCR, or similarity to a reference image.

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

- Text search: `vgrep -rn "error dialog" ./screenshots`
- Structured JSON output: `vgrep --json -m 5 "architecture diagram" ./docs`
- Image-to-image similarity: `vgrep --like reference.png ./assets`
- First-time setup: `vgrep` does not auto-download its ~1.53 GB model without permission; if missing, ask the user before running `vgrep --fetch-model`.
