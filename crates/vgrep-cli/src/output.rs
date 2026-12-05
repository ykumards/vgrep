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

pub(crate) fn write_text_report(
    stdout: &mut dyn Write,
    args: &CliArgs,
    caps: &mut TerminalCaps,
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

    for hit in &report.matches {
        let mut out = Vec::new();
        if args.output.with_filename {
            let name = hit.path.display().to_string();
            out.extend_from_slice(paint(caps.color, "35", &name).as_bytes());
            if args.output.null {
                out.push(0);
            } else if args.output.show_score {
                out.extend_from_slice(paint(caps.color, "36", ":").as_bytes());
            }
        }
        if args.output.show_score {
            let score = format!("{:.3}", hit.score);
            out.extend_from_slice(paint(caps.color, "32", &score).as_bytes());
        }
        if args.output.with_filename || args.output.show_score {
            out.push(b'\n');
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
        }
        stdout.write_all(&out).map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}
