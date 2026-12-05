# vgrep

Local semantic image search for humans and AI agents — `grep` for pictures, plus a local MCP server so agents can both **search** and **see** images.

> **Status:** Stage 1 workspace harness & core contracts are in place. See [docs/rfc-001-architecture.md](docs/rfc-001-architecture.md), [AGENTS.md](AGENTS.md), and [docs/tasks.json](docs/tasks.json). The original C++23 CLIP implementation is archived on branch `legacy-cpp`.

## Workspace Layout

```text
crates/
├── vgrep-core/   Shared library: Embedder trait, SigLIP 2 (Pure Rust + BLAS), SQLite cache, walker, SearchEngine
├── vgrep-cli/    `vgrep` binary: grep-compatible CLI, --json, --like, Kitty/Ghostty/tmux previews
└── vgrep-mcp/    `vgrep-mcp` binary: local stdio MCP server with native thumbnail previews
```

## Development & Verification

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

All default workspace tests run completely offline with deterministic test doubles (`vgrep_core::test_doubles`).
