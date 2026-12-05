# AGENTS.md — Repository Contract for Humans & Coding Agents

Read `docs/rfc-001-architecture.md` and `docs/tasks.json` before starting work.

## 1. Workspace Layout

```text
crates/
  vgrep-core/   Pure library (domain types, Embedder trait, SigLIP 2, storage, search)
  vgrep-cli/    `vgrep` binary (grep-compatible CLI, --json, kitty/tmux rendering)
  vgrep-mcp/    `vgrep-mcp` binary (local stdio MCP server for AI agents)
docs/
  rfc-001-architecture.md   Architecture & design contract
  tasks.json                Structured milestone tasks & acceptance criteria
```

## 2. Hard Architectural Invariants

1. **Strict Dependency DAG**:
   - `vgrep-cli` -> `vgrep-core`
   - `vgrep-mcp` -> `vgrep-core`
   - `vgrep-cli` and `vgrep-mcp` MUST NEVER depend on each other.
   - `vgrep-core` MUST NEVER print to `stdout`/`stderr`, read CLI arguments, emit ANSI/Kitty escapes, or speak JSON-RPC/MCP.
2. **Safety & `unsafe` Policy**:
   - Workspace lints deny `unsafe_code` by default (`unsafe_code = "deny"`).
   - `#[allow(unsafe_code)]` is ONLY permitted inside low-level BLAS FFI (`kernels.rs`) and read-only `safetensors` memory mapping (`safetensors.rs`). Express safety invariants cleanly through types, function names, and explicit bounds checks rather than comments.
3. **No Silent Panics in Library Code**:
   - `vgrep-core` MUST NOT use `.unwrap()` or `.expect()` in production paths (tests excepted). Return typed `VgrepError` via `Result<T>`.
4. **Testability Without Network or Weights**:
   - Every test in `cargo test --workspace` MUST pass offline without downloading the 1.5 GB model, using `vgrep_core::test_doubles::{FakeEmbedder, InMemoryStore}`.
   - Tests requiring real model weights MUST be marked `#[ignore]` and documented with the command to run them.
5. **Respect File Ownership During Parallel Swarm Work**:
   - When executing a task from `docs/tasks.json`, only edit files within your task's `files_owned` scope unless coordinated with the lead/coordinator.
   - Do NOT modify `vgrep-core`'s public traits (`Embedder`, `EmbeddingStore`) unilaterally once locked without updating the RFC and notifying dependent workers.
6. **Zero Comments in Code ("Code is Comment")**:
   - Write zero comments in code: no `//`, `/* */`, or doc comments (`///` / `//!`), including inside `unsafe` blocks (this supersedes any `// SAFETY:` comment convention).
   - Make naming, types, function decomposition, and module structure self-explanatory instead.
7. **No Shortcuts**:
   - Take no shortcuts in implementation, error handling, or verification — no stubbed or facade logic, no skipped error paths, and no weakened lints or bypassed tests.

## 3. Required Verification Commands

Run all three before claiming a task is complete or opening a PR:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

If any check fails, fix the root cause (or strengthen the harness/test) — never weaken lints or skip tests.

## 4. Verification Contract (Default-FAIL)

- Tasks in `docs/tasks.json` start with `"passed": false`.
- A worker MUST NOT mark its own task `"passed": true` without concrete command output proving every item in `acceptance_criteria`.
- In swarm mode, an independent read-only verifier reviews diffs and re-runs the verification commands from a clean context before a task is marked `"passed": true`.

## 5. Git & Commit Hygiene

- Make small, atomic commits scoped to one task or logical change.
- Never commit model weights, SQLite caches, or `target/` artifacts.
- The original C++23 implementation is archived on git branch `legacy-cpp` for reference only — do not merge `legacy-cpp` into `main`.
