use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use serde::Serialize;
use vgrep_core::{
    CandidateFile, DecodedImage, OcrEngine, OcrHit, OcrLineMatch, OcrQuery, OcrSearchEngine,
    OcrSearchOptions, OcrSearchReport, OcrStats, OcrStore, VgrepError,
};

use crate::backend::{FileWalker, ImageCodec, ModelFetcher, WalkConfig};
use crate::cli::{CliArgs, ExecutionMode, ListMode};
use crate::runner::CliIo;
use crate::terminal::{TerminalCaps, paint, render_image};

const MAX_TTY_SNIPPET_LINES: usize = 5;

#[derive(Debug, Clone, Serialize)]
struct JsonOcrQuery {
    #[serde(rename = "type")]
    kind: &'static str,
    patterns: Vec<String>,
    ignore_case: bool,
    fixed_strings: bool,
}

#[derive(Debug, Clone, Serialize)]
struct JsonOcrHit {
    path: String,
    score: f32,
    size: u64,
    line_matches: Vec<OcrLineMatch>,
}

impl From<&OcrHit> for JsonOcrHit {
    fn from(hit: &OcrHit) -> Self {
        Self {
            path: hit.path.display().to_string(),
            score: hit.score,
            size: hit.size,
            line_matches: hit.line_matches.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct JsonOcrSearchOutput {
    mode: &'static str,
    model: String,
    query: JsonOcrQuery,
    invert: bool,
    count: usize,
    matches: Vec<JsonOcrHit>,
    non_matches: Vec<JsonOcrHit>,
    stats: OcrStats,
    warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct JsonOcrIndexOutput {
    mode: &'static str,
    model: String,
    stats: OcrStats,
    warnings: Vec<String>,
}

fn emit_error(args: &CliArgs, stderr: &mut dyn Write, message: &str) {
    if !args.diagnostics.no_messages {
        let _ = writeln!(stderr, "vgrep: {message}");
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

fn read_pattern_files(
    files: &[PathBuf],
    stdin: &mut dyn Read,
) -> std::result::Result<(Vec<String>, bool), String> {
    let mut patterns = Vec::new();
    let mut stdin_consumed = false;
    for path in files {
        let content = if path == Path::new("-") {
            if stdin_consumed {
                return Err("standard input cannot be read more than once".into());
            }
            stdin_consumed = true;
            let mut buf = Vec::new();
            stdin
                .read_to_end(&mut buf)
                .map_err(|e| format!("(standard input): {e}"))?;
            String::from_utf8(buf).map_err(|e| format!("(standard input): {e}"))?
        } else {
            fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?
        };
        for line in content.lines() {
            let trimmed = line.strip_suffix('\r').unwrap_or(line);
            if !trimmed.is_empty() {
                patterns.push(trimmed.to_owned());
            }
        }
    }
    Ok((patterns, stdin_consumed))
}

struct CollectedInputs {
    candidates: Vec<CandidateFile>,
    warnings: Vec<String>,
    stdin_decoded: Option<(String, DecodedImage)>,
    had_walk_error: bool,
}

fn collect_inputs(
    args: &CliArgs,
    walker: &dyn FileWalker,
    codec: &dyn ImageCodec,
    stdin_consumed_by_patterns: bool,
    io: &mut CliIo<'_>,
) -> std::result::Result<CollectedInputs, String> {
    let dash_count = args
        .paths
        .iter()
        .filter(|p| p.as_path() == Path::new("-"))
        .count();
    if dash_count > 1 {
        return Err("standard input cannot be read more than once".into());
    }
    if dash_count == 1 && stdin_consumed_by_patterns {
        return Err("standard input cannot be used for both patterns and image input".into());
    }

    let implicit_stdin = args.paths.is_empty()
        && args.mode == ExecutionMode::Search
        && !stdin_consumed_by_patterns
        && !io.stdin_is_tty;

    let mut candidates = Vec::new();
    let mut warnings = Vec::new();
    let mut stdin_decoded = None;
    let mut had_walk_error = false;

    if implicit_stdin || dash_count == 1 {
        let mut bytes = Vec::new();
        io.stdin
            .read_to_end(&mut bytes)
            .map_err(|e| format!("(standard input): {e}"))?;
        if bytes.is_empty() {
            return Err("(standard input): empty input".into());
        }
        let decoded = codec
            .decode_bytes(&bytes)
            .map_err(|e| format!("(standard input): {e}"))?;
        let key = format!("stdin:{:016x}", fnv1a_64(&bytes));
        candidates.push(CandidateFile {
            display_path: PathBuf::from("(standard input)"),
            canonical_key: key.clone(),
            size: bytes.len() as u64,
            mtime_ns: 0,
        });
        stdin_decoded = Some((key, decoded));
    }

    if !implicit_stdin {
        let fs_paths: Vec<PathBuf> = args
            .paths
            .iter()
            .filter(|p| p.as_path() != Path::new("-"))
            .cloned()
            .collect();
        if !fs_paths.is_empty() || dash_count == 0 {
            let mut walk_cfg: WalkConfig = args.walk.clone();
            if fs_paths.is_empty() {
                walk_cfg.recursive = true;
            }
            let outcome = walker.collect(&fs_paths, &walk_cfg);
            had_walk_error = !outcome.errors.is_empty();
            candidates.extend(outcome.candidates);
            warnings.extend(outcome.errors);
        }
    }

    Ok(CollectedInputs {
        candidates,
        warnings,
        stdin_decoded,
        had_walk_error,
    })
}

fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{} KB", (bytes + 512) / 1024)
    } else {
        let tenths = (bytes * 10 + 524_288) / (1024 * 1024);
        format!("{}.{} MB", tenths / 10, tenths % 10)
    }
}

fn write_pretty_ocr_hit(
    out: &mut Vec<u8>,
    color: bool,
    rank: usize,
    rank_width: usize,
    hit: &OcrHit,
) {
    let rank_str = format!("{rank:>rank_width$}.");
    let _ = write!(out, "{} ", paint(color, "90", &rank_str));
    let display = hit.path.display().to_string();
    let _ = write!(out, "{}", paint(color, "1;35", &display));
    let _ = writeln!(out, "  {}", paint(color, "90", &format_size(hit.size)));

    for line_match in hit.line_matches.iter().take(MAX_TTY_SNIPPET_LINES) {
        let num = format!("{:>4}", line_match.line_number);
        let _ = writeln!(
            out,
            "   {}{} {}",
            paint(color, "32", &num),
            paint(color, "36", ":"),
            line_match.text
        );
    }
    if hit.line_matches.len() > MAX_TTY_SNIPPET_LINES {
        let remaining = hit.line_matches.len() - MAX_TTY_SNIPPET_LINES;
        let _ = writeln!(
            out,
            "   {}",
            paint(color, "90", &format!("... (+{remaining} more lines)"))
        );
    }
}

fn write_grep_ocr_hit(out: &mut Vec<u8>, args: &CliArgs, color: bool, hit: &OcrHit) {
    let name = hit.path.display().to_string();
    let sep = if args.output.null { "\0" } else { ":" };

    if hit.line_matches.is_empty() {
        let terminator = if args.output.null { "\0" } else { "\n" };
        let _ = write!(out, "{}{}", paint(color, "35", &name), terminator);
        return;
    }

    for line_match in &hit.line_matches {
        if args.output.with_filename {
            let _ = write!(
                out,
                "{}{}",
                paint(color, "35", &name),
                if args.output.null {
                    sep.to_owned()
                } else {
                    paint(color, "36", sep)
                }
            );
        }
        if args.output.show_score {
            let num = line_match.line_number.to_string();
            let _ = write!(
                out,
                "{}{}",
                paint(color, "32", &num),
                paint(color, "36", ":")
            );
        }
        let _ = writeln!(out, "{}", line_match.text);
    }
}

fn write_ocr_summary(
    stderr: &mut dyn Write,
    color: bool,
    match_count: usize,
    stats: OcrStats,
    elapsed: Duration,
) {
    let match_word = if match_count == 1 { "match" } else { "matches" };
    let ms = elapsed.as_millis();
    let summary = if stats.newly_processed > 0 {
        format!(
            "{match_count} {match_word} · {} cached, {} OCR'd · {ms}ms",
            stats.cache_hits, stats.newly_processed
        )
    } else {
        format!(
            "{match_count} {match_word} · {} cached · {ms}ms",
            stats.cache_hits
        )
    };
    let _ = writeln!(stderr, "{}", paint(color, "90", &summary));
}

#[allow(clippy::too_many_arguments)]
fn write_ocr_text_report(
    stdout: &mut dyn Write,
    args: &CliArgs,
    caps: &mut TerminalCaps,
    pretty_tty: bool,
    report: &OcrSearchReport,
    candidates: &[CandidateFile],
    stdin_image: Option<&DecodedImage>,
    codec: &dyn ImageCodec,
) -> std::result::Result<(), String> {
    if args.diagnostics.quiet {
        return Ok(());
    }
    if args.count {
        writeln!(stdout, "{}", report.matches.len()).map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    let terminator = if args.output.null { "\0" } else { "\n" };
    match args.output.list_mode {
        ListMode::Matches => {
            for hit in &report.matches {
                let name = hit.path.display().to_string();
                write!(stdout, "{}{}", paint(caps.color, "35", &name), terminator)
                    .map_err(|e| e.to_string())?;
            }
            stdout.flush().map_err(|e| e.to_string())?;
            return Ok(());
        }
        ListMode::NonMatches => {
            for hit in &report.non_matches {
                let name = hit.path.display().to_string();
                write!(stdout, "{}{}", paint(caps.color, "35", &name), terminator)
                    .map_err(|e| e.to_string())?;
            }
            stdout.flush().map_err(|e| e.to_string())?;
            return Ok(());
        }
        ListMode::None => {}
    }

    let key_by_display: HashMap<&Path, &str> = if caps.images {
        candidates
            .iter()
            .map(|c| (c.display_path.as_path(), c.canonical_key.as_str()))
            .collect()
    } else {
        HashMap::new()
    };

    let use_pretty = pretty_tty && !args.output.null;
    let rank_width = report.matches.len().to_string().len();

    for (idx, hit) in report.matches.iter().enumerate() {
        let mut out = Vec::new();
        if use_pretty {
            write_pretty_ocr_hit(&mut out, caps.color, idx + 1, rank_width, hit);
        } else {
            write_grep_ocr_hit(&mut out, args, caps.color, hit);
        }
        if caps.images {
            let decoded = if hit.path == Path::new("(standard input)") {
                stdin_image.cloned()
            } else {
                let path = key_by_display
                    .get(hit.path.as_path())
                    .map_or(hit.path.as_path(), Path::new);
                codec.decode_file(path).ok()
            };
            if let Some(img) = decoded {
                if let Ok(rendered) = render_image(caps, &img, args.output.rows, codec) {
                    out.extend_from_slice(&rendered);
                }
                if use_pretty && idx + 1 < report.matches.len() {
                    let _ = writeln!(out);
                }
            }
        }
        stdout.write_all(&out).map_err(|e| e.to_string())?;
    }
    stdout.flush().map_err(|e| e.to_string())
}

fn decode_candidate(
    candidate: &CandidateFile,
    stdin_decoded: Option<&(String, DecodedImage)>,
    codec: &dyn ImageCodec,
) -> vgrep_core::Result<DecodedImage> {
    if let Some((key, img)) = stdin_decoded {
        if candidate.canonical_key == *key {
            return Ok(img.clone());
        }
    }
    codec
        .decode_file(Path::new(&candidate.canonical_key))
        .map_err(|message| VgrepError::Image {
            path: Some(candidate.display_path.clone()),
            message,
        })
}

fn run_ocr_index<E, S>(
    args: &CliArgs,
    engine: &mut OcrSearchEngine<E, S>,
    collection: CollectedInputs,
    codec: &(dyn ImageCodec + Sync),
    io: &mut CliIo<'_>,
) -> ExitCode
where
    E: OcrEngine,
    S: OcrStore,
{
    let stdin_ref = collection.stdin_decoded.as_ref();
    let (stats, mut warnings) =
        match engine.index_candidates(&collection.candidates, 16, args.threads, |cand| {
            decode_candidate(cand, stdin_ref, codec)
        }) {
            Ok(res) => res,
            Err(err) => {
                emit_error(args, io.stderr, &err.to_string());
                return ExitCode::from(2);
            }
        };
    let mut all_warnings = collection.warnings;
    all_warnings.append(&mut warnings);
    if args.diagnostics.json {
        let payload = JsonOcrIndexOutput {
            mode: "ocr",
            model: engine.engine().model_info().id.clone(),
            stats,
            warnings: all_warnings,
        };
        if serde_json::to_writer(&mut *io.stdout, &payload)
            .map_err(io::Error::other)
            .and_then(|()| io.stdout.write_all(b"\n"))
            .and_then(|()| io.stdout.flush())
            .is_err()
        {
            emit_error(args, io.stderr, "failed to write JSON output");
            return ExitCode::from(2);
        }
    } else {
        for w in &all_warnings {
            emit_error(args, io.stderr, w);
        }
        if !args.diagnostics.quiet {
            let _ = writeln!(
                io.stdout,
                "indexed {} images ({} cached, {} newly OCR'd, {} skipped)",
                stats.total_candidates,
                stats.cache_hits,
                stats.newly_processed,
                stats.skipped_unreadable
            );
        }
    }
    if collection.had_walk_error {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_ocr_search_output(
    args: &CliArgs,
    query: OcrQuery,
    report: &OcrSearchReport,
    candidates: &[CandidateFile],
    stdin_img: Option<&DecodedImage>,
    codec: &dyn ImageCodec,
    started: Instant,
    io: &mut CliIo<'_>,
) -> std::result::Result<(), ()> {
    if args.diagnostics.json {
        let payload = JsonOcrSearchOutput {
            mode: "ocr",
            model: report.model_id.clone(),
            query: JsonOcrQuery {
                kind: "ocr",
                patterns: query.patterns,
                ignore_case: query.ignore_case,
                fixed_strings: query.fixed_strings,
            },
            invert: args.invert,
            count: report.matches.len(),
            matches: report.matches.iter().map(JsonOcrHit::from).collect(),
            non_matches: report.non_matches.iter().map(JsonOcrHit::from).collect(),
            stats: report.stats,
            warnings: report.warnings.clone(),
        };
        if serde_json::to_writer(&mut *io.stdout, &payload)
            .map_err(io::Error::other)
            .and_then(|()| io.stdout.write_all(b"\n"))
            .and_then(|()| io.stdout.flush())
            .is_err()
        {
            emit_error(args, io.stderr, "failed to write JSON output");
            return Err(());
        }
        return Ok(());
    }

    for w in &report.warnings {
        emit_error(args, io.stderr, w);
    }
    let mut caps = io.terminal_override.clone().unwrap_or_else(|| {
        TerminalCaps::detect(args.output.color, args.output.images, io.stdout_is_tty)
    });
    if let Err(err) = write_ocr_text_report(
        io.stdout,
        args,
        &mut caps,
        io.stdout_is_tty,
        report,
        candidates,
        stdin_img,
        codec,
    ) {
        emit_error(args, io.stderr, &err);
        return Err(());
    }
    if io.stdout_is_tty
        && io.stderr_is_tty
        && !args.diagnostics.quiet
        && !args.diagnostics.no_messages
        && !args.count
        && args.output.list_mode == ListMode::None
        && !args.output.null
    {
        write_ocr_summary(
            io.stderr,
            caps.color,
            report.matches.len(),
            report.stats,
            started.elapsed(),
        );
    }
    Ok(())
}

pub fn run_ocr_with<E, S>(
    args: &CliArgs,
    ocr_engine: E,
    store: S,
    walker: &dyn FileWalker,
    codec: &(dyn ImageCodec + Sync),
    fetcher: &dyn ModelFetcher,
    io: &mut CliIo<'_>,
) -> ExitCode
where
    E: OcrEngine,
    S: OcrStore,
{
    let started = Instant::now();
    if args.mode == ExecutionMode::FetchModel {
        let show_progress = !args.diagnostics.no_messages && io.stderr_is_tty;
        return match fetcher.fetch(io.stderr, show_progress) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                emit_error(args, io.stderr, &err.to_string());
                ExitCode::from(2)
            }
        };
    }

    let mut patterns = args.patterns.clone();
    let stdin_consumed_by_patterns = if args.pattern_files.is_empty() {
        false
    } else {
        match read_pattern_files(&args.pattern_files, io.stdin) {
            Ok((extra, consumed)) => {
                patterns.extend(extra);
                consumed
            }
            Err(err) => {
                emit_error(args, io.stderr, &err);
                return ExitCode::from(2);
            }
        }
    };

    let collection = match collect_inputs(args, walker, codec, stdin_consumed_by_patterns, io) {
        Ok(c) => c,
        Err(err) => {
            emit_error(args, io.stderr, &err);
            return ExitCode::from(2);
        }
    };

    let mut engine = match OcrSearchEngine::new(ocr_engine, store) {
        Ok(engine) => engine,
        Err(err) => {
            emit_error(args, io.stderr, &err.to_string());
            return ExitCode::from(2);
        }
    };

    if args.mode == ExecutionMode::Index {
        return run_ocr_index(args, &mut engine, collection, codec, io);
    }

    let query = OcrQuery {
        patterns,
        ignore_case: args.ocr.ignore_case,
        fixed_strings: args.ocr.fixed_strings,
    };
    let options = OcrSearchOptions {
        invert: args.invert,
        max_count: args.max_count,
        sort: args.output.sort,
        batch_size: 16,
        threads: args.threads,
    };

    let stdin_ref = collection.stdin_decoded.as_ref();
    let mut report = match engine.search(&query, &collection.candidates, &options, |cand| {
        decode_candidate(cand, stdin_ref, codec)
    }) {
        Ok(report) => report,
        Err(err) => {
            emit_error(args, io.stderr, &err.to_string());
            return ExitCode::from(2);
        }
    };
    let mut merged_warnings = collection.warnings;
    merged_warnings.append(&mut report.warnings);
    report.warnings = merged_warnings;

    let stdin_img = collection.stdin_decoded.as_ref().map(|(_, img)| img);
    if emit_ocr_search_output(
        args,
        query,
        &report,
        &collection.candidates,
        stdin_img,
        codec,
        started,
        io,
    )
    .is_err()
    {
        return ExitCode::from(2);
    }

    let matched = match args.output.list_mode {
        ListMode::NonMatches if !args.count => !report.non_matches.is_empty(),
        _ => !report.matches.is_empty(),
    };
    if collection.had_walk_error {
        ExitCode::from(2)
    } else if matched {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
