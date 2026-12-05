# RFC-001: vgrep Rust Workspace Architecture

- **Status:** Accepted
- **Date:** 2026-12-05
- **Reference Implementation:** Git branch `legacy-cpp` (original C++23 CLIP ViT-B/32 CLI)

## 1. Problem & Goal

Local developers and AI coding agents have great text search (`rg`, `grep`), but are blind to folders of screenshots, UI captures, design mocks, diagrams, and photos.

`vgrep` solves this as a fast, local-first semantic image search tool with two frontends over one shared engine:
1. **`vgrep` (CLI)**: grep-compatible bash tool with `--json`, image-to-image search (`--like`), and optional Kitty/Ghostty/tmux inline previews.
2. **`vgrep-mcp` (MCP Server)**: thin local stdio MCP server so AI agents can both **search** images semantically and **see** resized thumbnails via native MCP image content blocks.

## 2. Explicit Non-Goals (v1)

To keep scope sharp and avoid over-engineering:
- No background HTTP server or persistent daemon.
- No external vector database (SQLite WAL + in-memory linear scan scores 10k+ images in milliseconds).
- No multi-model plugin registry UI or runtime dynamic loading.
- No video or multi-page PDF indexing in v1.

## 3. Workspace & Dependency DAG

```mermaid
flowchart TD
    cli["vgrep-cli (binary: vgrep)"] --> core["vgrep-core (library)"]
    mcp["vgrep-mcp (binary: vgrep-mcp)"] --> core
```

### Crate Responsibilities
| Crate | Owns | Strictly Forbidden |
| --- | --- | --- |
| `vgrep-core` | Domain types, `Embedder` trait, SigLIP 2 pure-Rust + BLAS inference, safetensors mmap, tokenizer, model fetcher, image decode/preprocess, file walker, SQLite WAL `EmbeddingStore`, `SearchEngine` | CLI flags, ANSI colors, `stdout`/`stderr` printing, Kitty escape sequences, JSON-RPC / MCP framing |
| `vgrep-cli` | `clap` argument parsing, grep exit codes (`0`/`1`/`2`), text/`--json` formatting, Kitty/tmux graphics | Direct SQLite queries, model math, MCP protocol |
| `vgrep-mcp` | Local stdio MCP server exposing `search_images`, `find_similar_images`, `index_directory`, `preview_images` | Direct SQLite queries, model math, CLI arg formatting |

## 4. Core Domain Contracts (`vgrep-core`)

Locking these traits first allows parallel development of the model, storage, CLI, and MCP crates:

- **`Embedder` trait**:
  - `model_info(&self) -> &ModelInfo` (stable `model_id`, `embedding_dim`, `image_size`, `default_threshold`)
  - `embed_text(&self, text: &str) -> Result<Vec<f32>>` (L2-normalized)
  - `embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>>` (batched, L2-normalized)
  - `score(&self, query: &[f32], image: &[f32]) -> f32` (cosine by default; calibrated sigmoid for SigLIP 2)
- **`EmbeddingStore` trait**:
  - Keyed by canonical path + `(size, mtime_ns)` + `model_id`.
  - Automatically invalidates cached embeddings when `model_id` or preprocessing version changes.
  - Records decode failures (`embedding: None`) so broken files are skipped on future runs until modified.
- **`SearchEngine<E: Embedder, S: EmbeddingStore>`**:
  - Coordinates index lookups, batched embedding of uncached/modified files, multi-pattern OR queries, image-to-image queries (`--like`), thresholding, inversion (`-v`), sorting (`score`, `path`, `none`), and `max_count`.
- **Test Doubles (`feature = "test-doubles"`)**:
  - `FakeEmbedder` (deterministic vector projection, zero model download) and `InMemoryStore` allow `vgrep-core`, `vgrep-cli`, and `vgrep-mcp` test suites to run in milliseconds.

## 5. Flagship Model: SigLIP 2 (`google/siglip2-base-patch16-224`)

Upgrades from the legacy LAION CLIP ViT-B/32 to Google's **SigLIP 2 Base Patch16-224** (Apache-2.0):
- **Why**: Substantially stronger OCR/screenshot/UI retrieval, 109-language support, and calibrated sigmoid similarity (`sigmoid(exp(logit_scale) * dot + logit_bias)`).
- **Architecture (Pure Rust + BLAS)**:
  - Vision tower: 12-layer ViT-B/16 (`224x224` -> `196` patches, `hidden=768`, `mlp=3072`, `heads=12`, `gelu_pytorch_tanh`, `eps=1e-6`) + Multihead Attention Pooling (MAP) head.
  - Text tower: 12-layer Transformer (`hidden=768`, `mlp=3072`, `heads=12`, max context `64`) + Gemma SentencePiece/Unigram tokenizer (`tokenizer.json`).
  - Weights: `model.safetensors` (~1.5 GB F32) memory-mapped read-only, pinned to an exact Hugging Face commit SHA and verified by SHA-256 on download. Only touched pages (vision tower + queried vocab rows) enter resident memory.
  - Linear algebra: CBLAS (`Accelerate` on macOS, `OpenBLAS` on Linux) isolated inside one small FFI module (`kernels.rs`).
- **Future extensibility (without changing callers)**:
  - `google/siglip2-base-patch16-naflex` (aspect-ratio-preserving patches) and an optional HTTP `Embedder` (e.g., local MLX / `llama.cpp` running `Qwen3-VL-Embedding-2B`) drop in behind the exact same `Embedder` trait.

## 6. Blessed Dependency Budget

Keep the dependency tree lean and auditable:
- `vgrep-core`: `memmap2`, `rusqlite` (bundled or system), `image` (JPEG/PNG/WebP/GIF/BMP/TIFF + EXIF), `serde` + `serde_json`, `sha2`, `ureq` (or `curl` spawn), `rayon`, `walkdir` / `globset`, `tokenizers` (or pure-Rust Unigram tokenizer).
- `vgrep-cli`: `vgrep-core`, `clap`, `serde_json`, `flate2`, `base64`.
- `vgrep-mcp`: `vgrep-core`, `serde`, `serde_json`, `base64` (minimal stdio JSON-RPC 2.0 / MCP 2024-11-05+ or `rmcp`).

## 7. Verification Strategy

1. **Fast deterministic checks (every PR & worker commit)**:
   - `cargo fmt --all -- --check`
   - `cargo clippy --workspace --all-targets -- -D warnings`
   - `cargo test --workspace` (runs entirely offline using `FakeEmbedder` + `InMemoryStore`)
2. **Numerical parity oracle (model milestone)**:
   - Compare Rust SigLIP 2 text/image embeddings and sigmoid scores against Hugging Face `transformers` (`AutoModel.from_pretrained("google/siglip2-base-patch16-224")`) to within `1e-5` max abs diff (text/image towers) and `> 0.995` cosine similarity end-to-end on decoded images.
3. **End-to-end CLI & MCP smoke tests**:
   - Generated PNG fixtures in a scratch `VGREP_HOME` verifying ranking, index reuse, invalidation, `--json`, `--like`, exit codes, and MCP JSON-RPC tool calls including base64 thumbnail responses.
