# vgrep

Local semantic image search, OCR, and MCP vision server in Rust.

<p align="center">
  <img src="docs/assets/vgrep-demo.gif" width="520" alt="vgrep demo" />
</p>

`vgrep` searches local directories of images by natural language, reference image (`--like`), or exact/regex text (`--ocr`) using `grep`-style flags and exit codes. Inference runs locally over CBLAS (Apple Accelerate on macOS, OpenBLAS on Linux) and pure-Rust `ocrs` with no Python or GPU runtime. Embeddings and OCR text are cached in SQLite (WAL + FTS5) and invalidated automatically when file size or `mtime` changes.

## Install

```sh
brew install ykumards/tap/vgrep
```

Installs `vgrep`, `vgrep-mcp`, and `skills/vgrep/SKILL.md`. Prebuilt tarballs for macOS and Linux (`aarch64` / `x86_64`) are on [GitHub Releases](https://github.com/ykumards/vgrep/releases).

## Quickstart

Download a model first (`vgrep` never downloads weights silently):

```sh
vgrep --fetch-model                  # siglip2 (~1.53 GB, default)
vgrep --model tinyclip --fetch-model # tinyclip (~323 MB, ~19x faster indexing)
vgrep --ocr --fetch-model            # ocrs (~12.2 MB, for --ocr)
```

Search:

```sh
vgrep -rn "architecture diagram" ~/Desktop
vgrep -r --like hero.png ./assets
vgrep --ocr -rn "connection refused|timeout" ~/Desktop
vgrep -rn "receipt" ~/Downloads | head -n 5
```

- **TTY:** prints ranked scores alongside inline Kitty graphics previews (Kitty, Ghostty, or `tmux` with `allow-passthrough` on). Disable with `--images=never` or adjust height with `--rows=NUM`.
- **Piped / scripts:** switches automatically to plain `path:score` lines (or paths only with `-l`, JSON with `--json`, NUL-delimited with `-Z`).
- **Formats & exit codes:** JPEG, PNG, WebP, GIF, BMP, TIFF. Exit `0` on match, `1` on no match, `2` on error.

## Models & benchmarks

Switch visual models with `--model <name>` or `VGREP_MODEL=tinyclip`. Each model keeps its own SQLite cache.

| Model | Flag | Size | Cold index (64 × 720p) | Warm search | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| `google/siglip2-base-patch16-224` | default (`siglip2`) | 1.53 GB | 11.4 s (5.6 img/s) | 119 ms | 358 MB |
| `wkcn/TinyCLIP-ViT-40M-32-Text-19M` | `--model tinyclip` | 323 MB | 0.60 s (106.7 img/s) | 38 ms | 100 MB |
| `robertknight/ocrs` | `--ocr` | 12.2 MB | per-image OCR | <10 ms (FTS5) | ~60 MB |

Measured on a 10-core Apple M4 (release binaries, `batch = 16`). `siglip2` is stronger on text and screenshots across 109 languages; `tinyclip` indexes ~19x faster in 100 MB RSS.

## MCP server (`vgrep-mcp`)

`vgrep-mcp` speaks JSON-RPC 2.0 over stdio (`--model siglip2|tinyclip` or `VGREP_MODEL`) and exposes six tools:

| Tool | Purpose |
| --- | --- |
| `search_images` | Semantic search by `query` or `queries` |
| `find_similar_images` | Find images visually close to a reference file |
| `ocr_search` | Exact or regex text search inside images (OCR + FTS5) |
| `extract_text` | Extract full OCR text lines from one or more files |
| `index_directory` | Warm or refresh the SQLite cache without querying |
| `preview_images` | Return resized base64 JPEG/PNG `image` blocks for agent inspection |

Add to Claude Desktop (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "vgrep": {
      "command": "vgrep-mcp",
      "args": ["--model", "siglip2"]
    }
  }
}
```

Or Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.vgrep]
command = "vgrep-mcp"
args = ["--model", "siglip2"]
```

For shell-capable agents (Claude Code, Codex, Cursor, Antigravity), copy or symlink [skills/vgrep/SKILL.md](skills/vgrep/SKILL.md) into your skills directory.

<details>
<summary>Docker demo, building from source, and cache layout</summary>

### Docker (preloaded `tinyclip` demo)

```sh
docker run --rm -it ghcr.io/ykumards/vgrep --images=always -rn "orange cat" /demo
docker run --rm -it -v ~/Pictures:/images:ro ghcr.io/ykumards/vgrep -rn "sunset" /images
```

### Build from source

Requires Rust 1.87+. macOS links Apple Accelerate automatically; Linux requires `libopenblas-dev` and `pkg-config`:

```sh
cargo install --locked --path crates/vgrep-cli
cargo install --locked --path crates/vgrep-mcp
```

### Cache layout (`~/.cache/vgrep` or `VGREP_HOME`)

Downloads are pinned to exact Hugging Face revisions and verified by size and SHA-256. Missing models prompt `[y/N]` in a TTY (downloading in the background to `fetch-<model>.log`) and fail fast with exit `2` in pipes/MCP.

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

### Development & tests

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

</details>

## License

[MIT](LICENSE)
