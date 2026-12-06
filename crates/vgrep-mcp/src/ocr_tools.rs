use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vgrep_core::{
    CachedOcrEntry, DecodedImage, OcrEngine, OcrHit, OcrLineMatch, OcrModelInfo, OcrQuery,
    OcrSearchEngine, OcrSearchOptions, OcrStats, OcrStore, SortOrder, VgrepError,
    candidate_from_path,
};

use crate::tools::{CallToolResult, ToolDispatchError};
use crate::workspace::{WalkRequest, WorkspaceOps};

const DEFAULT_MAX_RESULTS: usize = 20;
const DEFAULT_BATCH_SIZE: usize = 16;
const MAX_EXTRACT_BATCH: usize = 32;

pub trait OcrEngineFactory {
    type Engine: OcrEngine;
    type Store: OcrStore;
    fn create(&mut self) -> vgrep_core::Result<OcrSearchEngine<Self::Engine, Self::Store>>;
}

pub struct PrebuiltOcrEngineFactory<E: OcrEngine, S: OcrStore> {
    engine: Option<OcrSearchEngine<E, S>>,
}

impl<E: OcrEngine, S: OcrStore> std::fmt::Debug for PrebuiltOcrEngineFactory<E, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrebuiltOcrEngineFactory")
            .field("ready", &self.engine.is_some())
            .finish()
    }
}

impl<E: OcrEngine, S: OcrStore> PrebuiltOcrEngineFactory<E, S> {
    #[must_use]
    pub fn new(engine: OcrSearchEngine<E, S>) -> Self {
        Self {
            engine: Some(engine),
        }
    }
}

impl<E: OcrEngine, S: OcrStore> OcrEngineFactory for PrebuiltOcrEngineFactory<E, S> {
    type Engine = E;
    type Store = S;

    fn create(&mut self) -> vgrep_core::Result<OcrSearchEngine<Self::Engine, Self::Store>> {
        self.engine
            .take()
            .ok_or_else(|| VgrepError::Store("OCR search engine was already taken".into()))
    }
}

#[derive(Debug, Clone)]
pub struct UnconfiguredOcrEngine {
    info: OcrModelInfo,
}

impl Default for UnconfiguredOcrEngine {
    fn default() -> Self {
        Self {
            info: OcrModelInfo {
                id: "unconfigured-ocr".into(),
            },
        }
    }
}

impl OcrEngine for UnconfiguredOcrEngine {
    fn model_info(&self) -> &OcrModelInfo {
        &self.info
    }

    fn extract_lines(&self, _image: &DecodedImage) -> vgrep_core::Result<Vec<String>> {
        Err(VgrepError::Ocr(
            "vgrep-mcp OCR backend is not configured".into(),
        ))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UnconfiguredOcrStore;

impl OcrStore for UnconfiguredOcrStore {
    fn ensure_model(&mut self, _model_id: &str) -> vgrep_core::Result<()> {
        Err(VgrepError::Ocr(
            "vgrep-mcp OCR store is not configured".into(),
        ))
    }

    fn get(
        &self,
        _key: &str,
        _size: u64,
        _mtime_ns: i64,
    ) -> vgrep_core::Result<Option<CachedOcrEntry>> {
        Err(VgrepError::Ocr(
            "vgrep-mcp OCR store is not configured".into(),
        ))
    }

    fn put_batch(&mut self, _entries: &[(String, CachedOcrEntry)]) -> vgrep_core::Result<()> {
        Err(VgrepError::Ocr(
            "vgrep-mcp OCR store is not configured".into(),
        ))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UnconfiguredOcrFactory;

impl OcrEngineFactory for UnconfiguredOcrFactory {
    type Engine = UnconfiguredOcrEngine;
    type Store = UnconfiguredOcrStore;

    fn create(&mut self) -> vgrep_core::Result<OcrSearchEngine<Self::Engine, Self::Store>> {
        Err(VgrepError::Ocr(
            "vgrep-mcp OCR backend is not configured".into(),
        ))
    }
}

pub(crate) struct OcrSlot<O: OcrEngineFactory> {
    factory: O,
    engine: Option<OcrSearchEngine<O::Engine, O::Store>>,
}

impl<O: OcrEngineFactory> OcrSlot<O> {
    pub(crate) fn new(factory: O) -> Self {
        Self {
            factory,
            engine: None,
        }
    }

    pub(crate) fn get_or_init(
        &mut self,
    ) -> vgrep_core::Result<&mut OcrSearchEngine<O::Engine, O::Store>> {
        if self.engine.is_none() {
            self.engine = Some(self.factory.create()?);
        }
        self.engine
            .as_mut()
            .ok_or_else(|| VgrepError::Store("OCR engine failed to initialize".into()))
    }
}

#[must_use]
pub(crate) fn ocr_search_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Text or regex pattern to match against OCR-extracted lines (required unless queries is given)"
            },
            "queries": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Multiple OCR text/regex patterns combined with OR semantics"
            },
            "path": {
                "type": "string",
                "description": "Directory or image file path to search (defaults to current directory)"
            },
            "recursive": { "type": "boolean", "default": true },
            "follow_symlinks": { "type": "boolean", "default": false },
            "ignore_case": { "type": "boolean", "default": true },
            "fixed_strings": { "type": "boolean", "default": false },
            "invert": { "type": "boolean", "default": false },
            "max_results": { "type": "integer", "minimum": 1, "default": DEFAULT_MAX_RESULTS },
            "sort": { "type": "string", "enum": ["score", "path", "none"], "default": "score" },
            "batch_size": { "type": "integer", "minimum": 1, "default": DEFAULT_BATCH_SIZE },
            "include": { "type": "array", "items": { "type": "string" } },
            "exclude": { "type": "array", "items": { "type": "string" } },
            "exclude_dir": { "type": "array", "items": { "type": "string" } }
        }
    })
}

#[must_use]
pub(crate) fn extract_text_schema() -> Value {
    json!({
        "type": "object",
        "required": ["paths"],
        "properties": {
            "paths": {
                "type": "array",
                "items": { "type": "string" },
                "minItems": 1,
                "maxItems": MAX_EXTRACT_BATCH,
                "description": "Image file paths to extract verbatim OCR text from"
            },
            "use_cache": { "type": "boolean", "default": true }
        }
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OcrSearchArgs {
    query: Option<String>,
    queries: Option<Vec<String>>,
    path: Option<String>,
    recursive: Option<bool>,
    follow_symlinks: Option<bool>,
    ignore_case: Option<bool>,
    fixed_strings: Option<bool>,
    invert: Option<bool>,
    max_results: Option<usize>,
    sort: Option<String>,
    batch_size: Option<usize>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    exclude_dir: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtractTextArgs {
    paths: Vec<String>,
    use_cache: Option<bool>,
}

#[derive(Debug, Serialize)]
struct OcrHitPayload {
    path: String,
    score: f32,
    size: u64,
    line_matches: Vec<OcrLineMatch>,
}

impl From<&OcrHit> for OcrHitPayload {
    fn from(hit: &OcrHit) -> Self {
        Self {
            path: hit.path.display().to_string(),
            score: hit.score,
            size: hit.size,
            line_matches: hit.line_matches.clone(),
        }
    }
}

#[derive(Debug, Serialize)]
struct OcrSearchPayload {
    model: String,
    queries: Vec<String>,
    path: String,
    ignore_case: bool,
    fixed_strings: bool,
    invert: bool,
    matches: Vec<OcrHitPayload>,
    returned: usize,
    stats: OcrStats,
    warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ExtractEntryPayload {
    path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lines: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct ExtractTextPayload {
    model: String,
    results: Vec<ExtractEntryPayload>,
}

fn parse_args<T: for<'de> Deserialize<'de>>(arguments: Value) -> Result<T, ToolDispatchError> {
    let normalized = match arguments {
        Value::Null => Value::Object(serde_json::Map::new()),
        Value::Object(map) => Value::Object(map),
        _ => {
            return Err(ToolDispatchError::InvalidParams(
                "tool arguments must be a JSON object".into(),
            ));
        }
    };
    serde_json::from_value(normalized)
        .map_err(|err| ToolDispatchError::InvalidParams(format!("invalid tool arguments: {err}")))
}

fn collect_patterns(
    query: Option<String>,
    queries: Option<Vec<String>>,
) -> Result<Vec<String>, ToolDispatchError> {
    let mut out = Vec::new();
    if let Some(q) = query {
        if q.trim().is_empty() {
            return Err(ToolDispatchError::InvalidParams(
                "query must not be empty".into(),
            ));
        }
        out.push(q);
    }
    if let Some(list) = queries {
        for item in list {
            if item.trim().is_empty() {
                return Err(ToolDispatchError::InvalidParams(
                    "queries must not contain empty strings".into(),
                ));
            }
            out.push(item);
        }
    }
    if out.is_empty() {
        return Err(ToolDispatchError::InvalidParams(
            "either query or queries must be provided".into(),
        ));
    }
    Ok(out)
}

fn parse_sort(raw: Option<&str>) -> Result<SortOrder, ToolDispatchError> {
    match raw.unwrap_or("score") {
        "score" => Ok(SortOrder::Score),
        "path" => Ok(SortOrder::Path),
        "none" => Ok(SortOrder::None),
        other => Err(ToolDispatchError::InvalidParams(format!(
            "invalid sort value '{other}', expected one of: score, path, none"
        ))),
    }
}

pub(crate) fn handle_ocr_search<O: OcrEngineFactory, W: WorkspaceOps + Sync>(
    arguments: Value,
    ocr_slot: &mut OcrSlot<O>,
    workspace: &W,
) -> Result<CallToolResult, ToolDispatchError> {
    let args: OcrSearchArgs = parse_args(arguments)?;
    let patterns = collect_patterns(args.query, args.queries)?;
    let sort = parse_sort(args.sort.as_deref())?;
    let max_count = match args.max_results {
        Some(0) => {
            return Err(ToolDispatchError::InvalidParams(
                "max_results must be at least 1".into(),
            ));
        }
        Some(n) => Some(n),
        None => Some(DEFAULT_MAX_RESULTS),
    };
    let batch_size = match args.batch_size {
        Some(0) => {
            return Err(ToolDispatchError::InvalidParams(
                "batch_size must be at least 1".into(),
            ));
        }
        Some(n) => n,
        None => DEFAULT_BATCH_SIZE,
    };

    let root = args.path.unwrap_or_else(|| ".".into());
    let walk_req = WalkRequest {
        path: root.clone().into(),
        recursive: args.recursive.unwrap_or(true),
        follow_symlinks: args.follow_symlinks.unwrap_or(false),
        include: args.include.unwrap_or_default(),
        exclude: args.exclude.unwrap_or_default(),
        exclude_dir: args.exclude_dir.unwrap_or_default(),
    };

    let engine = match ocr_slot.get_or_init() {
        Ok(engine) => engine,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };
    let walk = match workspace.discover_candidates(&walk_req) {
        Ok(walk) => walk,
        Err(err) => return Ok(CallToolResult::error(err)),
    };

    let ignore_case = args.ignore_case.unwrap_or(true);
    let fixed_strings = args.fixed_strings.unwrap_or(false);
    let invert = args.invert.unwrap_or(false);
    let query = OcrQuery {
        patterns: patterns.clone(),
        ignore_case,
        fixed_strings,
    };
    let options = OcrSearchOptions {
        invert,
        max_count,
        sort,
        batch_size,
        ..OcrSearchOptions::default()
    };

    let report = match engine.search(&query, &walk.candidates, &options, |candidate| {
        workspace
            .decode_image(&candidate.display_path)
            .map_err(|message| VgrepError::Image {
                path: Some(candidate.display_path.clone()),
                message,
            })
    }) {
        Ok(report) => report,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };

    let mut warnings = walk.warnings;
    warnings.extend(report.warnings);

    let matches: Vec<OcrHitPayload> = report.matches.iter().map(OcrHitPayload::from).collect();
    let payload = OcrSearchPayload {
        model: report.model_id,
        queries: patterns,
        path: root,
        ignore_case,
        fixed_strings,
        invert,
        returned: matches.len(),
        matches,
        stats: report.stats,
        warnings,
    };

    let text = serde_json::to_string(&payload)
        .map_err(|err| ToolDispatchError::Internal(err.to_string()))?;
    Ok(CallToolResult::text(text))
}

pub(crate) fn handle_extract_text<O: OcrEngineFactory, W: WorkspaceOps>(
    arguments: Value,
    ocr_slot: &mut OcrSlot<O>,
    workspace: &W,
) -> Result<CallToolResult, ToolDispatchError> {
    let args: ExtractTextArgs = parse_args(arguments)?;
    if args.paths.is_empty() {
        return Err(ToolDispatchError::InvalidParams(
            "paths must contain at least one image path".into(),
        ));
    }
    if args.paths.len() > MAX_EXTRACT_BATCH {
        return Err(ToolDispatchError::InvalidParams(format!(
            "paths cannot exceed {MAX_EXTRACT_BATCH} images per call"
        )));
    }
    for path in &args.paths {
        if path.trim().is_empty() {
            return Err(ToolDispatchError::InvalidParams(
                "paths must not contain empty strings".into(),
            ));
        }
    }

    let engine = match ocr_slot.get_or_init() {
        Ok(engine) => engine,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };

    let use_cache = args.use_cache.unwrap_or(true);
    let mut results = Vec::with_capacity(args.paths.len());
    let mut is_error = false;

    for raw_path in &args.paths {
        let path = Path::new(raw_path);
        match candidate_from_path(path).and_then(|cand| {
            engine.extract_file(&cand, use_cache, |c| {
                workspace
                    .decode_image(&c.display_path)
                    .map_err(|message| VgrepError::Image {
                        path: Some(c.display_path.clone()),
                        message,
                    })
            })
        }) {
            Ok(extracted) => {
                let line_count = extracted.lines.len();
                results.push(ExtractEntryPayload {
                    path: raw_path.clone(),
                    text: Some(extracted.text),
                    lines: Some(extracted.lines),
                    line_count: Some(line_count),
                    cached: Some(extracted.cached),
                    error: None,
                });
            }
            Err(err) => {
                is_error = true;
                results.push(ExtractEntryPayload {
                    path: raw_path.clone(),
                    text: None,
                    lines: None,
                    line_count: None,
                    cached: None,
                    error: Some(err.to_string()),
                });
            }
        }
    }

    let payload = ExtractTextPayload {
        model: engine.engine().model_info().id.clone(),
        results,
    };
    let text = serde_json::to_string(&payload)
        .map_err(|err| ToolDispatchError::Internal(err.to_string()))?;
    Ok(CallToolResult {
        content: vec![crate::tools::ContentBlock::Text { text }],
        is_error,
    })
}
