use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use vgrep_core::{
    CachedEntry, CandidateFile, DecodedImage, Embedder, EmbeddingStore, Result, SearchEngine,
    SearchOptions, SearchQuery,
};

use crate::backend::{FileWalker, ImageCodec, ModelFetcher, WalkConfig, read_all_bytes};
use crate::cli::{CliArgs, ExecutionMode, ListMode};
use crate::output::{
    JsonQuery, write_index_json, write_search_json, write_text_report, write_tty_summary,
};
use crate::terminal::{TerminalCaps, When};

pub struct CliIo<'a> {
    pub stdin: &'a mut dyn Read,
    pub stdout: &'a mut dyn Write,
    pub stderr: &'a mut dyn Write,
    pub stdin_is_tty: bool,
    pub stdout_is_tty: bool,
    pub stderr_is_tty: bool,
    pub terminal_override: Option<TerminalCaps>,
}

impl fmt::Debug for CliIo<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CliIo")
            .field("stdin_is_tty", &self.stdin_is_tty)
            .field("stdout_is_tty", &self.stdout_is_tty)
            .field("stderr_is_tty", &self.stderr_is_tty)
            .field("terminal_override", &self.terminal_override)
            .finish_non_exhaustive()
    }
}

struct QueryBundle {
    search_query: SearchQuery,
    json_query: JsonQuery,
    stdin_consumed_by_like: bool,
}

struct CandidateCollection {
    candidates: Vec<CandidateFile>,
    stdin_decoded: Option<(String, DecodedImage)>,
    errors: bool,
}

enum ActiveStore<S> {
    Backed(S),
    Ephemeral {
        model_id: Option<String>,
        embedding_dim: usize,
        rows: HashMap<String, CachedEntry>,
    },
}

impl<S: EmbeddingStore> EmbeddingStore for ActiveStore<S> {
    fn ensure_model(&mut self, model_id: &str, embedding_dim: usize) -> Result<()> {
        match self {
            Self::Backed(store) => store.ensure_model(model_id, embedding_dim),
            Self::Ephemeral {
                model_id: current_id,
                embedding_dim: current_dim,
                rows,
            } => {
                if current_id.as_deref() != Some(model_id) || *current_dim != embedding_dim {
                    rows.clear();
                    *current_id = Some(model_id.to_owned());
                    *current_dim = embedding_dim;
                }
                Ok(())
            }
        }
    }

    fn get(&self, canonical_key: &str) -> Result<Option<CachedEntry>> {
        match self {
            Self::Backed(store) => store.get(canonical_key),
            Self::Ephemeral { rows, .. } => Ok(rows.get(canonical_key).cloned()),
        }
    }

    fn put_batch(&mut self, entries: &[(String, CachedEntry)]) -> Result<()> {
        match self {
            Self::Backed(store) => store.put_batch(entries),
            Self::Ephemeral { rows, .. } => {
                for (k, v) in entries {
                    rows.insert(k.clone(), v.clone());
                }
                Ok(())
            }
        }
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn exit_status(quiet: bool, selected: bool, errors: bool) -> ExitCode {
    if quiet && selected {
        return ExitCode::SUCCESS;
    }
    if errors {
        return ExitCode::from(2);
    }
    if selected {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn read_pattern_files(
    pattern_files: &[PathBuf],
    stdin: &mut dyn Read,
) -> std::result::Result<(Vec<String>, bool), String> {
    let mut patterns = Vec::new();
    let mut stdin_consumed = false;

    for path in pattern_files {
        let contents = if path == Path::new("-") {
            if stdin_consumed {
                return Err("standard input cannot be read multiple times".into());
            }
            stdin_consumed = true;
            let bytes = read_all_bytes(stdin).map_err(|e| format!("(standard input): {e}"))?;
            String::from_utf8(bytes).map_err(|e| format!("(standard input): invalid UTF-8: {e}"))?
        } else {
            fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?
        };
        for line in contents.lines() {
            let trimmed = line.trim_end_matches('\r');
            if !trimmed.is_empty() {
                patterns.push(trimmed.to_owned());
            }
        }
    }

    Ok((patterns, stdin_consumed))
}

fn resolve_terminal_caps(args: &CliArgs, io: &CliIo<'_>) -> TerminalCaps {
    let mut caps = if let Some(override_caps) = &io.terminal_override {
        let mut c = override_caps.clone();
        match args.output.color {
            When::Always => c.color = true,
            When::Never => c.color = false,
            When::Auto => {}
        }
        match args.output.images {
            When::Always => c.images = true,
            When::Never => c.images = false,
            When::Auto => {}
        }
        c
    } else {
        TerminalCaps::detect(args.output.color, args.output.images, io.stdout_is_tty)
    };

    if args.diagnostics.json
        || args.output.list_mode != ListMode::None
        || args.count
        || args.diagnostics.quiet
    {
        caps.images = false;
    }
    if args.diagnostics.json {
        caps.color = false;
    }
    caps
}

fn resolve_query(
    args: &CliArgs,
    patterns: Vec<String>,
    stdin_consumed_by_patterns: bool,
    codec: &dyn ImageCodec,
    io: &mut CliIo<'_>,
) -> std::result::Result<QueryBundle, ExitCode> {
    if let Some(like_path) = &args.like {
        let (img, stdin_consumed_by_like) = if like_path == Path::new("-") {
            if stdin_consumed_by_patterns {
                let _ = writeln!(
                    io.stderr,
                    "vgrep: standard input cannot be read for both -f and --like"
                );
                return Err(ExitCode::from(2));
            }
            let bytes = match read_all_bytes(io.stdin) {
                Ok(b) => b,
                Err(err) => {
                    let _ = writeln!(io.stderr, "vgrep: (standard input): {err}");
                    return Err(ExitCode::from(2));
                }
            };
            let decoded = match codec.decode_bytes(&bytes) {
                Ok(img) => img,
                Err(err) => {
                    let _ = writeln!(io.stderr, "vgrep: (standard input): {err}");
                    return Err(ExitCode::from(2));
                }
            };
            (decoded, true)
        } else {
            let decoded = match codec.decode_file(like_path) {
                Ok(img) => img,
                Err(err) => {
                    let _ = writeln!(io.stderr, "vgrep: {}: {err}", like_path.display());
                    return Err(ExitCode::from(2));
                }
            };
            (decoded, false)
        };
        return Ok(QueryBundle {
            search_query: SearchQuery::Image(img),
            json_query: JsonQuery::Image {
                path: like_path.display().to_string(),
            },
            stdin_consumed_by_like,
        });
    }

    if patterns.is_empty() {
        let _ = writeln!(io.stderr, "vgrep: at least one search pattern is required");
        return Err(ExitCode::from(2));
    }

    Ok(QueryBundle {
        search_query: SearchQuery::Text(patterns.clone()),
        json_query: JsonQuery::Text { patterns },
        stdin_consumed_by_like: false,
    })
}

fn collect_candidates(
    args: &CliArgs,
    stdin_consumed_by_patterns: bool,
    stdin_consumed_by_like: bool,
    walker: &dyn FileWalker,
    codec: &dyn ImageCodec,
    io: &mut CliIo<'_>,
) -> std::result::Result<CandidateCollection, ExitCode> {
    let dash_count = args.paths.iter().filter(|p| p.as_os_str() == "-").count();
    if dash_count > 1 {
        let _ = writeln!(
            io.stderr,
            "vgrep: standard input cannot be specified multiple times"
        );
        return Err(ExitCode::from(2));
    }
    if dash_count == 1 {
        if args.mode == ExecutionMode::Index {
            let _ = writeln!(io.stderr, "vgrep: cannot index standard input");
            return Err(ExitCode::from(2));
        }
        if stdin_consumed_by_patterns || stdin_consumed_by_like {
            let _ = writeln!(io.stderr, "vgrep: standard input already consumed");
            return Err(ExitCode::from(2));
        }
    }

    let implicit_stdin = args.paths.is_empty()
        && !args.walk.recursive
        && args.mode != ExecutionMode::Index
        && !stdin_consumed_by_patterns
        && !stdin_consumed_by_like
        && !io.stdin_is_tty;

    let mut errors = false;
    let mut candidates = Vec::new();
    let mut stdin_decoded = None;

    if implicit_stdin || dash_count == 1 {
        let bytes = match read_all_bytes(io.stdin) {
            Ok(b) => b,
            Err(err) => {
                if !args.diagnostics.no_messages {
                    let _ = writeln!(io.stderr, "vgrep: (standard input): {err}");
                }
                return Err(ExitCode::from(2));
            }
        };
        let decoded = match codec.decode_bytes(&bytes) {
            Ok(img) => img,
            Err(err) => {
                if !args.diagnostics.no_messages {
                    let _ = writeln!(io.stderr, "vgrep: (standard input): {err}");
                }
                return Err(ExitCode::from(2));
            }
        };
        let key = format!("stdin:{:016x}", fnv1a_64(&bytes));
        candidates.push(CandidateFile {
            display_path: PathBuf::from("(standard input)"),
            canonical_key: key.clone(),
            size: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            mtime_ns: 0,
        });
        stdin_decoded = Some((key, decoded));
    }

    if !implicit_stdin {
        let walk_paths: Vec<PathBuf> = args
            .paths
            .iter()
            .filter(|p| p.as_os_str() != "-")
            .cloned()
            .collect();
        if !walk_paths.is_empty() || args.paths.is_empty() {
            let walk_config = WalkConfig {
                recursive: args.walk.recursive || args.paths.is_empty(),
                dereference: args.walk.dereference,
                include: args.walk.include.clone(),
                exclude: args.walk.exclude.clone(),
                exclude_dir: args.walk.exclude_dir.clone(),
            };
            let outcome = walker.collect(&walk_paths, &walk_config);
            if !outcome.errors.is_empty() {
                errors = true;
                if !args.diagnostics.no_messages {
                    for err in outcome.errors {
                        let _ = writeln!(io.stderr, "vgrep: {err}");
                    }
                }
            }
            candidates.extend(outcome.candidates);
        }
    }

    Ok(CandidateCollection {
        candidates,
        stdin_decoded,
        errors,
    })
}

fn run_index_mode<E, S>(
    args: &CliArgs,
    engine: &mut SearchEngine<E, S>,
    model_id: &str,
    candidates: &[CandidateFile],
    errors: bool,
    codec: &dyn ImageCodec,
    io: &mut CliIo<'_>,
) -> ExitCode
where
    E: Embedder,
    S: EmbeddingStore,
{
    let (stats, warnings) = match engine.index_candidates(candidates, 16, |candidate| {
        codec.decode_file(Path::new(&candidate.canonical_key))
    }) {
        Ok(res) => res,
        Err(err) => {
            let _ = writeln!(io.stderr, "vgrep: {err}");
            return ExitCode::from(2);
        }
    };
    if !args.diagnostics.no_messages {
        for warning in &warnings {
            let _ = writeln!(io.stderr, "vgrep: {warning}");
        }
    }
    if args.diagnostics.json {
        if !args.diagnostics.quiet {
            if let Err(err) = write_index_json(io.stdout, model_id, stats, &warnings) {
                let _ = writeln!(io.stderr, "vgrep: {err}");
                return ExitCode::from(2);
            }
        }
    } else if !args.diagnostics.no_messages && !args.diagnostics.quiet {
        let _ = writeln!(
            io.stderr,
            "vgrep: {} files, {} newly indexed",
            stats.total_candidates, stats.newly_embedded
        );
    }
    if errors {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    }
}

fn run_search_mode<E, S>(
    args: &CliArgs,
    engine: &mut SearchEngine<E, S>,
    query: QueryBundle,
    collection: &CandidateCollection,
    codec: &dyn ImageCodec,
    io: &mut CliIo<'_>,
) -> ExitCode
where
    E: Embedder,
    S: EmbeddingStore,
{
    let started = std::time::Instant::now();
    let model_info = engine.embedder().model_info().clone();
    let search_options = SearchOptions {
        threshold: args.threshold,
        invert: args.invert,
        max_count: args.max_count,
        sort: args.output.sort,
        batch_size: 16,
    };
    let report = match engine.search(
        &query.search_query,
        &collection.candidates,
        &search_options,
        |candidate| {
            if let Some((key, img)) = &collection.stdin_decoded {
                if &candidate.canonical_key == key {
                    return Ok(img.clone());
                }
            }
            codec.decode_file(Path::new(&candidate.canonical_key))
        },
    ) {
        Ok(r) => r,
        Err(err) => {
            let _ = writeln!(io.stderr, "vgrep: {err}");
            return ExitCode::from(2);
        }
    };

    if !args.diagnostics.no_messages {
        for warning in &report.warnings {
            let _ = writeln!(io.stderr, "vgrep: {warning}");
        }
    }

    let selected = if args.count || args.output.list_mode != ListMode::NonMatches {
        !report.matches.is_empty()
    } else {
        !report.non_matches.is_empty()
    };

    if args.diagnostics.quiet {
        return exit_status(true, selected, collection.errors);
    }

    if args.diagnostics.json {
        let effective_threshold = args.threshold.unwrap_or(model_info.default_threshold);
        if let Err(err) = write_search_json(
            io.stdout,
            &model_info.id,
            query.json_query,
            effective_threshold,
            args.invert,
            &report,
        ) {
            let _ = writeln!(io.stderr, "vgrep: {err}");
            return ExitCode::from(2);
        }
        return exit_status(false, selected, collection.errors);
    }

    let mut caps = resolve_terminal_caps(args, io);
    let stdin_img_ref = collection.stdin_decoded.as_ref().map(|(_, img)| img);
    if let Err(err) = write_text_report(
        io.stdout,
        args,
        &mut caps,
        io.stdout_is_tty,
        &report,
        &collection.candidates,
        stdin_img_ref,
        codec,
    ) {
        let _ = writeln!(io.stderr, "vgrep: {err}");
        return ExitCode::from(2);
    }

    if io.stderr_is_tty
        && !args.diagnostics.no_messages
        && !args.diagnostics.quiet
        && !args.count
        && args.output.list_mode == ListMode::None
    {
        write_tty_summary(
            io.stderr,
            caps.color,
            report.matches.len(),
            report.stats,
            started.elapsed().as_millis(),
        );
    }

    exit_status(false, selected, collection.errors)
}

pub fn run_with<E, S, W, C, F>(
    args: &CliArgs,
    embedder: E,
    store: S,
    walker: &W,
    codec: &C,
    fetcher: &F,
    io: &mut CliIo<'_>,
) -> ExitCode
where
    E: Embedder,
    S: EmbeddingStore,
    W: FileWalker,
    C: ImageCodec,
    F: ModelFetcher,
{
    if args.mode == ExecutionMode::FetchModel {
        let show_progress = !args.diagnostics.no_messages && io.stderr_is_tty;
        return match fetcher.fetch(io.stderr, show_progress) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let _ = writeln!(io.stderr, "vgrep: {err}");
                ExitCode::from(2)
            }
        };
    }

    let mut patterns = args.patterns.clone();
    let stdin_consumed_by_patterns = if args.pattern_files.is_empty() {
        false
    } else {
        match read_pattern_files(&args.pattern_files, io.stdin) {
            Ok((loaded, consumed)) => {
                patterns.extend(loaded);
                consumed
            }
            Err(err) => {
                let _ = writeln!(io.stderr, "vgrep: {err}");
                return ExitCode::from(2);
            }
        }
    };

    let query_bundle = if args.mode == ExecutionMode::Index {
        None
    } else {
        match resolve_query(args, patterns, stdin_consumed_by_patterns, codec, io) {
            Ok(q) => Some(q),
            Err(code) => return code,
        }
    };
    let stdin_consumed_by_like = query_bundle
        .as_ref()
        .is_some_and(|q| q.stdin_consumed_by_like);

    let collection = match collect_candidates(
        args,
        stdin_consumed_by_patterns,
        stdin_consumed_by_like,
        walker,
        codec,
        io,
    ) {
        Ok(c) => c,
        Err(code) => return code,
    };

    let active_store = if args.no_index {
        ActiveStore::Ephemeral {
            model_id: None,
            embedding_dim: 0,
            rows: HashMap::new(),
        }
    } else {
        ActiveStore::Backed(store)
    };

    let mut engine = match SearchEngine::new(embedder, active_store) {
        Ok(e) => e,
        Err(err) => {
            let _ = writeln!(io.stderr, "vgrep: {err}");
            return ExitCode::from(2);
        }
    };
    if let Some(query) = query_bundle {
        run_search_mode(args, &mut engine, query, &collection, codec, io)
    } else {
        let model_id = engine.embedder().model_info().id.clone();
        run_index_mode(
            args,
            &mut engine,
            &model_id,
            &collection.candidates,
            collection.errors,
            codec,
            io,
        )
    }
}
