# vgrep

Semantic image search and local OCR over directories (`vgrep`) plus a stdio MCP server (`vgrep-mcp`).

`vgrep` matches image files against natural-language queries, a reference image (`--like`), or exact/regex text inside images (`--ocr`) using `grep`-style flags and exit codes. Inference runs in Rust over CBLAS (Apple Accelerate on macOS, OpenBLAS on Linux) and pure-Rust `ocrs` with no Python or GPU runtime. Embeddings and OCR text live in SQLite (WAL + FTS5) and invalidate automatically when file size or `mtime` changes.

## Usage

Fetch a model first (`vgrep` does not download weights on search without asking):

```sh
vgrep --fetch-model                  # siglip2 (~1.53 GB, default)
vgrep --model tinyclip --fetch-model # tinyclip (~323 MB)
vgrep --ocr --fetch-model            # ocrs (~12.2 MB, for --ocr)
```

Common commands:

```sh
vgrep -rn "architecture diagram" ~/Desktop
vgrep -rn --model tinyclip "whiteboard sketch" ~/Pictures
vgrep -r --like hero.png ./assets
vgrep --ocr -rn "connection refused|timeout" ~/Desktop
vgrep --ocr -F -r "ECONNREFUSED" ~/Screenshots
vgrep -r --json -m 5 "error dialog screenshot" ~/Screenshots
vgrep --index -r ~/Photos
vgrep --list-models
```

On a TTY, `vgrep` prints ranked scores alongside inline Kitty graphics previews (in Kitty, Ghostty, or `tmux` with `allow-passthrough` on):

```text
$ vgrep -rn "architecture diagram" ~/Desktop
1. 0.412 ██░░░  ~/Desktop/system-arch.png  148 KB
2. 0.287 █░░░░  ~/Desktop/notes-board.jpg  92 KB
2 matches · 40 cached, 2 indexed · 138ms
```

Disable inline thumbnails with `--images=never`, or set their height in terminal rows with `--rows=NUM` (default `8`).

When stdout is piped, or when `--json`, `-Z`, `-l`, `-L`, or `-c` is passed, output switches to plain machine-readable lines:

```sh
$ vgrep -rn "architecture diagram" ./screenshots | head -n 2
./screenshots/system-arch.png:0.412
./screenshots/notes-board.jpg:0.287
```

Supported formats are JPEG, PNG, WebP, GIF, BMP, and TIFF. With no `FILE` argument, `vgrep` searches the working directory recursively, or reads an image from stdin if piped. Exit status is `0` on match, `1` on no match, and `2` on error.

## Models and benchmarks

Switch models with `--model <name>` or `VGREP_MODEL=tinyclip`. Each model keeps a separate SQLite file, so switching models leaves the other cache intact.

| Model | Preset | Download | Cold index (64 x 720p PNG) | Warm CLI search | Peak private RAM | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `google/siglip2-base-patch16-224` | `siglip2` (default) | ~1.53 GB | 11.44 s (5.6 img/s) | 119 ms | 24.9 MB | 358 MB |
| `wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M` | `tinyclip` | ~323 MB | 0.60 s (106.7 img/s) | 38 ms | 20.6 MB | 100 MB |

`siglip2` is stronger on text and screenshots across 109 languages. `tinyclip` indexes ~19x faster and fits within 100 MB RSS.

Measured on a 10-core Apple M4 (macOS) with release binaries against 64 x 1280x720 PNGs (`batch = 16`). Warm `vgrep-mcp` sessions average ~106 ms/query on `siglip2`. The SQLite WAL store uses ~3.1 KB per cached image.

## Installation

### Homebrew (macOS and Linux)

```sh
brew install ykumards/tap/vgrep
```

Installs `vgrep`, `vgrep-mcp`, and `skills/vgrep/SKILL.md` under Homebrew `pkgshare`.

### Prebuilt binaries

Tarballs for `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, and `aarch64-unknown-linux-gnu` are attached to [GitHub Releases](https://github.com/ykumards/vgrep/releases). Verify downloads against `SHA256SUMS.txt` and put `vgrep` and `vgrep-mcp` on `PATH`. Linux binaries require `libopenblas0` at runtime.

### Docker (preloaded `tinyclip` demo)

The container image bundles `vgrep`, `vgrep-mcp`, `tinyclip` weights, and sample images under `/demo`:

```sh
docker run --rm -it ghcr.io/ykumards/vgrep --images=always -rn "orange cat" /demo
docker run --rm -it -v ~/Pictures:/images:ro ghcr.io/ykumards/vgrep -rn "sunset" /images
```

To build locally from this repo:

```sh
docker build -t vgrep:demo .
docker run --rm -it vgrep:demo --images=always -rn "orange cat" /demo
```

### From source

Requires Rust 1.87+. macOS links Apple Accelerate automatically; Linux requires `libopenblas-dev` and `pkg-config`:

```sh
cargo install --locked --path crates/vgrep-cli
cargo install --locked --path crates/vgrep-mcp
```

## Model downloads and cache layout

`vgrep` never downloads model weights silently during a search:

- In an interactive terminal, if the selected model is missing, `vgrep` prints the download size and target path and asks `[y/N]`. Confirming starts `--fetch-model` in the background (logged to `$VGREP_HOME/fetch-<model>.log`).
- In pipes, scripts, and `vgrep-mcp`, missing weights fail fast with exit code `2` (or an MCP error) and print the `--fetch-model` command to run.
- Downloads are pinned to exact Hugging Face commit revisions and verified against expected sizes and SHA-256 digests.

Models and caches live under `~/.cache/vgrep` (or `$XDG_CACHE_HOME/vgrep`), overridden by `VGREP_HOME`:

```text
$VGREP_HOME/
├── models/
│   ├── siglip2-base-patch16-224/
│   ├── tinyclip-vit-40m-32-text-19m/
│   └── ocrs/
├── index.sqlite
├── index-tinyclip.sqlite
└── ocr.sqlite
```

## MCP server (`vgrep-mcp`)

`vgrep-mcp` speaks JSON-RPC 2.0 over stdio and accepts `--model siglip2` or `--model tinyclip` (or `VGREP_MODEL`). It exposes six tools:

| Tool | Behavior |
| --- | --- |
| `search_images` | Search a path by `query` or `queries` |
| `find_similar_images` | Find images visually close to a reference file |
| `ocr_search` | Search exact or regex text inside images via local OCR and SQLite FTS5 |
| `extract_text` | Extract full OCR text lines from one or more image files |
| `index_directory` | Populate or refresh the SQLite cache without querying |
| `preview_images` | Resize candidate files into base64 JPEG/PNG `image` blocks with pixel dimensions and byte sizes |

### Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (update the path if `vgrep-mcp` lives under `/opt/homebrew/bin` or `~/.cargo/bin`):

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

### Agent skill

For coding agents with shell access (Claude Code, Codex, Cursor, Antigravity), copy or symlink [skills/vgrep/SKILL.md](skills/vgrep/SKILL.md) into the agent's skills directory.

## Building and testing

The default workspace suite runs offline using `vgrep_core::test_doubles`:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Reference parity checks against Hugging Face `transformers` require downloaded `siglip2` weights plus Python `torch` and `transformers`:

```sh
cargo test -p vgrep-core -- --ignored
python3 tests/reference_siglip2.py
```

## License

[MIT](LICENSE)
