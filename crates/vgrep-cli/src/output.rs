use std::collections::HashMap;
use std::io::{self, Write};
use std::path::Path;

use serde::Serialize;
use vgrep_core::{CandidateFile, DecodedImage, IndexStats, SearchHit, SearchReport};

use crate::backend::ImageCodec;
use crate::cli::{CliArgs, ListMode};
use crate::terminal::{TerminalCaps, paint, render_image};

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum JsonQuery {
    Text { patterns: Vec<String> },
    Image { path: String },
}

#[derive(Debug, Clone, Serialize)]
pub struct JsonHit {
    pub path: String,
    pub score: f32,
    pub size: u64,
}

impl From<&SearchHit> for JsonHit {
    fn from(hit: &SearchHit) -> Self {
        Self {
            path: hit.path.display().to_string(),
            score: hit.score,
            size: hit.size,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct JsonStats {
    pub total_candidates: usize,
    pub cache_hits: usize,
    pub newly_embedded: usize,
    pub skipped_unreadable: usize,
}

impl From<IndexStats> for JsonStats {
    fn from(stats: IndexStats) -> Self {
        Self {
            total_candidates: stats.total_candidates,
            cache_hits: stats.cache_hits,
            newly_embedded: stats.newly_embedded,
            skipped_unreadable: stats.skipped_unreadable,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct JsonSearchOutput {
    pub model: String,
    pub query: JsonQuery,
    pub threshold: f32,
    pub invert: bool,
    pub count: usize,
    pub matches: Vec<JsonHit>,
    pub non_matches: Vec<JsonHit>,
    pub stats: JsonStats,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct JsonIndexOutput {
    pub model: String,
    pub query: Option<JsonQuery>,
    pub stats: JsonStats,
    pub warnings: Vec<String>,
}

pub(crate) fn write_index_json(
    stdout: &mut dyn Write,
    model_id: &str,
    stats: IndexStats,
    warnings: &[String],
) -> io::Result<()> {
    let payload = JsonIndexOutput {
        model: model_id.to_owned(),
        query: None,
        stats: JsonStats::from(stats),
        warnings: warnings.to_vec(),
    };
    serde_json::to_writer(&mut *stdout, &payload).map_err(io::Error::other)?;
    stdout.write_all(b"\n")?;
    stdout.flush()
}

pub(crate) fn write_search_json(
    stdout: &mut dyn Write,
    model_id: &str,
    query: JsonQuery,
    threshold: f32,
    invert: bool,
    report: &SearchReport,
) -> io::Result<()> {
    let payload = JsonSearchOutput {
        model: model_id.to_owned(),
        query,
        threshold,
        invert,
        count: report.matches.len(),
        matches: report.matches.iter().map(JsonHit::from).collect(),
        non_matches: report.non_matches.iter().map(JsonHit::from).collect(),
        stats: JsonStats::from(report.stats),
        warnings: report.warnings.clone(),
    };
    serde_json::to_writer(&mut *stdout, &payload).map_err(io::Error::other)?;
    stdout.write_all(b"\n")?;
    stdout.flush()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_text_report(
    stdout: &mut dyn Write,
    args: &CliArgs,
    caps: &mut TerminalCaps,
    pretty_tty: bool,
    report: &SearchReport,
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
            write_pretty_header(&mut out, args, caps.color, idx + 1, rank_width, hit);
        } else {
            write_grep_header(&mut out, args, caps.color, hit);
        }
        if caps.images {
            if hit.path == Path::new("(standard input)") {
                if let Some(img) = stdin_image {
                    if let Ok(rendered) = render_image(caps, img, args.output.rows, codec) {
                        out.extend_from_slice(&rendered);
                    }
                }
            } else {
                let decode_path = key_by_display
                    .get(hit.path.as_path())
                    .map_or(hit.path.as_path(), |k| Path::new(k));
                if let Ok(img) = codec.decode_file(decode_path) {
                    if let Ok(rendered) = render_image(caps, &img, args.output.rows, codec) {
                        out.extend_from_slice(&rendered);
                    }
                }
            }
            if use_pretty {
                out.push(b'\n');
            }
        }
        stdout.write_all(&out).map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}

fn write_grep_header(out: &mut Vec<u8>, args: &CliArgs, color: bool, hit: &SearchHit) {
    if args.output.with_filename {
        let name = hit.path.display().to_string();
        out.extend_from_slice(paint(color, "35", &name).as_bytes());
        if args.output.null {
            out.push(0);
        } else if args.output.show_score {
            out.extend_from_slice(paint(color, "36", ":").as_bytes());
        }
    }
    if args.output.show_score {
        let score = format!("{:.3}", hit.score);
        out.extend_from_slice(paint(color, "32", &score).as_bytes());
    }
    if args.output.with_filename || args.output.show_score {
        out.push(b'\n');
    }
}

fn write_pretty_header(
    out: &mut Vec<u8>,
    args: &CliArgs,
    color: bool,
    rank: usize,
    rank_width: usize,
    hit: &SearchHit,
) {
    if !args.output.with_filename && !args.output.show_score {
        return;
    }
    let rank_label = format!("{rank:>rank_width$}.");
    out.extend_from_slice(paint(color, "90", &rank_label).as_bytes());
    out.push(b' ');

    if args.output.show_score {
        let score_str = format!("{:.3}", hit.score);
        let score_color = score_color_code(hit.score);
        let bar = score_bar(hit.score);
        out.extend_from_slice(paint(color, score_color, &score_str).as_bytes());
        out.push(b' ');
        out.extend_from_slice(paint(color, score_color, &bar).as_bytes());
        if args.output.with_filename {
            out.extend_from_slice(b"  ");
        }
    }

    if args.output.with_filename {
        write_pretty_path(out, color, &hit.path);
        if hit.size > 0 {
            let size_label = format!("  {}", format_bytes(hit.size));
            out.extend_from_slice(paint(color, "90", &size_label).as_bytes());
        }
    }
    out.push(b'\n');
}

fn write_pretty_path(out: &mut Vec<u8>, color: bool, path: &Path) {
    let display = shorten_home(path);
    if let Some(slash) = display.rfind('/') {
        let (dir, name) = display.split_at(slash + 1);
        out.extend_from_slice(paint(color, "90", dir).as_bytes());
        out.extend_from_slice(paint(color, "1;35", name).as_bytes());
    } else {
        out.extend_from_slice(paint(color, "1;35", &display).as_bytes());
    }
}

fn shorten_home(path: &Path) -> String {
    let raw = path.display().to_string();
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() && raw.starts_with(&home) {
            let rest = &raw[home.len()..];
            if rest.is_empty() || rest.starts_with('/') {
                return format!("~{rest}");
            }
        }
    }
    raw
}

fn score_color_code(score: f32) -> &'static str {
    if score >= 0.5 {
        "1;32"
    } else if score >= 0.2 {
        "33"
    } else {
        "90"
    }
}

fn score_bar(score: f32) -> String {
    let clamped = score.clamp(0.0, 1.0);
    let filled = (clamped * 5.0).round() as usize;
    let empty = 5usize.saturating_sub(filled);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

pub(crate) fn write_tty_summary(
    stderr: &mut dyn Write,
    color: bool,
    matches: usize,
    stats: IndexStats,
    elapsed_ms: u128,
) {
    let match_word = if matches == 1 { "match" } else { "matches" };
    let index_part = if stats.newly_embedded > 0 {
        format!(
            "{} cached, {} indexed",
            stats.cache_hits, stats.newly_embedded
        )
    } else {
        format!("{} cached", stats.cache_hits)
    };
    let line = if matches == 0 {
        format!(
            "0 matches ({} scanned · try -t 0 -m 5 for closest hits) · {elapsed_ms}ms",
            stats.total_candidates
        )
    } else {
        format!("{matches} {match_word} · {index_part} · {elapsed_ms}ms")
    };
    let _ = writeln!(stderr, "{}", paint(color, "90", &line));
}
