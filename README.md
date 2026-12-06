# vgrep

Local semantic image search for humans and AI agents — `grep` for pictures, plus a local stdio MCP server so agents can both **search** and **see** images.

Powered by Pure Rust + CBLAS inference (Apple Accelerate on macOS, OpenBLAS on Linux) with two selectable vision-language models (**SigLIP 2 Base** and **TinyCLIP**), incremental SQLite WAL indexing, and zero Python or GPU runtime dependencies.

> The original C++23 CLIP implementation is archived on branch `legacy-cpp`.

## Quickstart

```sh
# 1. Fetch a model (vgrep never downloads weights without your permission)
vgrep --fetch-model                    # SigLIP 2 Base (~1.53 GB, default)
vgrep --model tinyclip --fetch-model   # TinyCLIP ViT-40M/32 (~323 MB, fast & light)

# 2. Search a folder recursively with scores and inline previews (Kitty/Ghostty/tmux)
vgrep -rn "architecture diagram" ~/Desktop

# 3. Search using the lighter, faster TinyCLIP model
vgrep -rn --model tinyclip "whiteboard sketch" ~/Pictures

# 4. Find visually similar images
vgrep -r --like hero.png ./assets

# 5. Structured JSON output for scripts and AI agents
vgrep -r --json -m 5 "error dialog screenshot" ~/Screenshots

# 6. Pre-index a directory without running a query
vgrep --index -r ~/Photos

# 7. Inspect installed models and defaults
vgrep --list-models
```

Interactive terminals render ranked results with score bars, `~/`-shortened paths, file sizes, and inline Kitty/Ghostty/tmux image previews (`--no-image` disables thumbnails). When piped or run with `--json` / `-Z` / `-l` / `-c`, `vgrep` emits clean, grep-compatible machine output and standard exit codes (`0` match, `1` no match, `2` error).

## Models & Benchmarks

Switch models per invocation with `--model <name>` or set `VGREP_MODEL=tinyclip`. Each model keeps its own SQLite embedding index so switching models never invalidates the other cache.

| Model | Preset | Download | Cold Index (64 × 720p PNGs) | Warm CLI Search | Peak Private RAM (Search) | Peak RSS (Search) | Best For |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `google/siglip2-base-patch16-224` | `siglip2` *(default)* | ~1.53 GB | 11.44 s (`5.6 img/s`) | 119 ms | 24.9 MB | 358 MB | Best semantic recall, screenshots & OCR |
| `wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M` | `tinyclip` | ~323 MB | 0.60 s (`106.7 img/s`) | 38 ms | 20.6 MB | 100 MB | Fast indexing, low disk/RAM footprint |

*Measured on Apple M4 (10-core, macOS) using release binaries against 64 × 1280×720 PNGs (`batch = 16`). Warm MCP sessions (`vgrep-mcp`) average ~106 ms/query on `siglip2`. Embeddings are stored in SQLite WAL (~3.1 KB/image) and invalidated automatically on file `mtime`/`size` changes.*

## Installation

### Homebrew (macOS & Linux)

```sh
brew install ykumards/tap/vgrep
```

Installs `vgrep`, `vgrep-mcp`, and `skills/vgrep/SKILL.md`.

### Prebuilt Binaries (GitHub Releases)

Download the tarball for your platform (`aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`) from [GitHub Releases](https://github.com/ykumards/vgrep/releases), verify against `SHA256SUMS.txt`, and place `vgrep` and `vgrep-mcp` on your `PATH`.

### From Source (Cargo)

Requires Rust 1.87+ (macOS links Apple Accelerate automatically; Linux requires `libopenblas-dev` and `pkg-config`):

```sh
cargo install --locked --path crates/vgrep-cli
cargo install --locked --path crates/vgrep-mcp
```

## Model Downloads & Cache Layout

`vgrep` **never** silently downloads model weights on first search:

- In an interactive terminal, if the selected model is missing, `vgrep` prints the download size and asks `[y/N]` before downloading in the background.
- In non-interactive shells, pipelines, and `vgrep-mcp`, missing weights fail fast with exit code `2` and print the exact `--fetch-model` command to run.
- All downloads are pinned to exact Hugging Face revisions and verified with SHA-256.

Models and caches live under `~/.cache/vgrep` (override with `VGREP_HOME`):

```text
$VGREP_HOME/
├── models/
│   ├── siglip2-base-patch16-224/
│   └── tinyclip-vit-40m-32/
├── index.sqlite           # SigLIP 2 embedding cache (WAL)
└── index-tinyclip.sqlite  # TinyCLIP embedding cache (WAL)
```

## MCP Server (`vgrep-mcp`) & Agent Skill

`vgrep-mcp` speaks JSON-RPC 2.0 over stdio and exposes four tools:

- `search_images` — semantic text search returning ranked paths, scores, and metadata
- `find_similar_images` — image-to-image similarity search
- `index_directory` — pre-warm or refresh the SQLite cache for a folder
- `preview_images` — return resized thumbnails as native MCP image content blocks so multimodal agents can inspect candidates directly

### Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "vgrep": {
      "command": "/usr/local/bin/vgrep-mcp",
      "args": ["--model", "siglip2"]
    }
  }
}
```

### Codex CLI / Codex Desktop

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.vgrep]
command = "vgrep-mcp"
args = ["--model", "siglip2"]
```

### Coding Agent Skill

For local coding agents with shell access (Claude Code, Codex, Cursor, Antigravity), copy or symlink [skills/vgrep/SKILL.md](skills/vgrep/SKILL.md) into your agent's skills directory.

## Workspace Layout

```text
crates/
├── vgrep-core/   Pure library: Embedder trait, SigLIP 2 & TinyCLIP (Rust + CBLAS), SQLite WAL store, walker, SearchEngine
├── vgrep-cli/    `vgrep` binary: grep-compatible CLI, --json, --like, Kitty/Ghostty/tmux previews
└── vgrep-mcp/    `vgrep-mcp` binary: local stdio MCP server with native thumbnail previews
skills/
└── vgrep/SKILL.md
packaging/
└── homebrew/vgrep.rb
```

## Development & Verification

All default workspace tests run completely offline using deterministic test doubles (`vgrep_core::test_doubles`):

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

To verify numerical parity against Hugging Face `transformers` (requires downloaded weights and Python `transformers` + `torch`):

```sh
cargo test -p vgrep-core -- --ignored
python3 tests/reference_siglip2.py
```

See [docs/rfc-001-architecture.md](docs/rfc-001-architecture.md) and [AGENTS.md](AGENTS.md) for architecture contracts and repository invariants.
