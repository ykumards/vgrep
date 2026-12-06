use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vgrep_core::{
    DecodedImage, Embedder, EmbeddingStore, IndexStats, ModelInfo, SearchEngine, SearchOptions,
    SearchQuery, SortOrder, VgrepError,
};

use crate::workspace::{
    PreviewFormat, PreviewOptions, WalkRequest, WorkspaceOps, canonical_key_for,
};

const DEFAULT_MAX_RESULTS: usize = 20;
const DEFAULT_BATCH_SIZE: usize = 16;
const MAX_PREVIEW_BATCH: usize = 32;

pub trait EngineFactory {
    type Embedder: Embedder;
    type Store: EmbeddingStore;
    fn create(&mut self) -> vgrep_core::Result<SearchEngine<Self::Embedder, Self::Store>>;
}

pub struct PrebuiltEngineFactory<E, S> {
    engine: Option<SearchEngine<E, S>>,
}

impl<E, S> std::fmt::Debug for PrebuiltEngineFactory<E, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrebuiltEngineFactory")
            .field("ready", &self.engine.is_some())
            .finish()
    }
}

impl<E, S> PrebuiltEngineFactory<E, S> {
    #[must_use]
    pub fn new(engine: SearchEngine<E, S>) -> Self {
        Self {
            engine: Some(engine),
        }
    }
}

impl<E: Embedder, S: EmbeddingStore> EngineFactory for PrebuiltEngineFactory<E, S> {
    type Embedder = E;
    type Store = S;

    fn create(&mut self) -> vgrep_core::Result<SearchEngine<Self::Embedder, Self::Store>> {
        self.engine
            .take()
            .ok_or_else(|| VgrepError::Store("search engine was already taken".into()))
    }
}

#[derive(Debug, Clone)]
pub struct UnconfiguredEmbedder {
    info: ModelInfo,
}

impl Default for UnconfiguredEmbedder {
    fn default() -> Self {
        Self {
            info: ModelInfo {
                id: "unconfigured".into(),
                embedding_dim: 0,
                image_size: 0,
                default_threshold: 0.0,
            },
        }
    }
}

impl Embedder for UnconfiguredEmbedder {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn embed_text(&self, _text: &str) -> vgrep_core::Result<Vec<f32>> {
        Err(VgrepError::Model(
            "vgrep-mcp model backend is not configured yet".into(),
        ))
    }

    fn embed_images(&self, _images: &[DecodedImage]) -> vgrep_core::Result<Vec<Vec<f32>>> {
        Err(VgrepError::Model(
            "vgrep-mcp model backend is not configured yet".into(),
        ))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UnconfiguredStore;

impl EmbeddingStore for UnconfiguredStore {
    fn ensure_model(&mut self, _model_id: &str, _embedding_dim: usize) -> vgrep_core::Result<()> {
        Err(VgrepError::Model(
            "vgrep-mcp embedding store is not configured yet".into(),
        ))
    }

    fn get(&self, _canonical_key: &str) -> vgrep_core::Result<Option<vgrep_core::CachedEntry>> {
        Err(VgrepError::Model(
            "vgrep-mcp embedding store is not configured yet".into(),
        ))
    }

    fn put_batch(
        &mut self,
        _entries: &[(String, vgrep_core::CachedEntry)],
    ) -> vgrep_core::Result<()> {
        Err(VgrepError::Model(
            "vgrep-mcp embedding store is not configured yet".into(),
        ))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UnconfiguredEngineFactory;

impl EngineFactory for UnconfiguredEngineFactory {
    type Embedder = UnconfiguredEmbedder;
    type Store = UnconfiguredStore;

    fn create(&mut self) -> vgrep_core::Result<SearchEngine<Self::Embedder, Self::Store>> {
        Err(VgrepError::Model(
            "vgrep-mcp model backend is not configured yet (pending SigLIP 2 and SQLite wiring)"
                .into(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Image {
        data: String,
        #[serde(rename = "mimeType")]
        mime_type: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallToolResult {
    pub content: Vec<ContentBlock>,
    #[serde(rename = "isError")]
    pub is_error: bool,
}

impl CallToolResult {
    #[must_use]
    pub fn text(text: String) -> Self {
        Self {
            content: vec![ContentBlock::Text { text }],
            is_error: false,
        }
    }

    #[must_use]
    pub fn error(message: String) -> Self {
        Self {
            content: vec![ContentBlock::Text { text: message }],
            is_error: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolDispatchError {
    InvalidParams(String),
    Internal(String),
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ToolDefinition {
    pub name: &'static str,
    pub description: &'static str,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

#[must_use]
pub fn tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "search_images",
            description: "Search images in a directory or file by natural-language text description",
            input_schema: search_images_schema(),
        },
        ToolDefinition {
            name: "find_similar_images",
            description: "Find images visually similar to a reference image file",
            input_schema: find_similar_images_schema(),
        },
        ToolDefinition {
            name: "index_directory",
            description: "Pre-index images in a directory into the embedding cache without querying",
            input_schema: index_directory_schema(),
        },
        ToolDefinition {
            name: "preview_images",
            description: "Render resized base64 PNG or JPEG image previews as native MCP image blocks",
            input_schema: preview_images_schema(),
        },
        ToolDefinition {
            name: "ocr_search",
            description: "Extract and search exact text or regexes inside images using pure-Rust OCR",
            input_schema: crate::ocr_tools::ocr_search_schema(),
        },
        ToolDefinition {
            name: "extract_text",
            description: "Extract verbatim OCR text lines from one or more known image paths",
            input_schema: crate::ocr_tools::extract_text_schema(),
        },
    ]
}

fn search_images_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language visual or OCR search description (required unless queries is given)"
            },
            "queries": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Multiple search patterns combined with OR max-score semantics"
            },
            "path": {
                "type": "string",
                "description": "Directory or image file path to search (defaults to current directory)"
            },
            "recursive": { "type": "boolean", "default": true },
            "follow_symlinks": { "type": "boolean", "default": false },
            "threshold": { "type": "number" },
            "max_results": { "type": "integer", "minimum": 1, "default": DEFAULT_MAX_RESULTS },
            "sort": { "type": "string", "enum": ["score", "path", "none"], "default": "score" },
            "invert": { "type": "boolean", "default": false },
            "batch_size": { "type": "integer", "minimum": 1, "default": DEFAULT_BATCH_SIZE },
            "include": { "type": "array", "items": { "type": "string" } },
            "exclude": { "type": "array", "items": { "type": "string" } },
            "exclude_dir": { "type": "array", "items": { "type": "string" } }
        }
    })
}

fn find_similar_images_schema() -> Value {
    json!({
        "type": "object",
        "required": ["image_path"],
        "properties": {
            "image_path": {
                "type": "string",
                "description": "Path to the reference query image"
            },
            "path": {
                "type": "string",
                "description": "Directory or file path to search (defaults to current directory)"
            },
            "recursive": { "type": "boolean", "default": true },
            "follow_symlinks": { "type": "boolean", "default": false },
            "threshold": { "type": "number" },
            "max_results": { "type": "integer", "minimum": 1, "default": DEFAULT_MAX_RESULTS },
            "sort": { "type": "string", "enum": ["score", "path", "none"], "default": "score" },
            "include_self": { "type": "boolean", "default": false },
            "batch_size": { "type": "integer", "minimum": 1, "default": DEFAULT_BATCH_SIZE },
            "include": { "type": "array", "items": { "type": "string" } },
            "exclude": { "type": "array", "items": { "type": "string" } },
            "exclude_dir": { "type": "array", "items": { "type": "string" } }
        }
    })
}

fn index_directory_schema() -> Value {
    json!({
        "type": "object",
        "required": ["path"],
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory or image file path to index"
            },
            "recursive": { "type": "boolean", "default": true },
            "follow_symlinks": { "type": "boolean", "default": false },
            "batch_size": { "type": "integer", "minimum": 1, "default": DEFAULT_BATCH_SIZE },
            "include": { "type": "array", "items": { "type": "string" } },
            "exclude": { "type": "array", "items": { "type": "string" } },
            "exclude_dir": { "type": "array", "items": { "type": "string" } }
        }
    })
}

fn preview_images_schema() -> Value {
    json!({
        "type": "object",
        "required": ["paths"],
        "properties": {
            "paths": {
                "type": "array",
                "items": { "type": "string" },
                "minItems": 1,
                "maxItems": MAX_PREVIEW_BATCH,
                "description": "Image file paths to resize and return as base64 image blocks"
            },
            "max_dimension": {
                "type": "integer",
                "minimum": 32,
                "maximum": 2048,
                "default": 512
            },
            "format": {
                "type": "string",
                "enum": ["jpeg", "jpg", "png"],
                "default": "jpeg"
            },
            "quality": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 85
            }
        }
    })
}

#[derive(Debug, Deserialize)]
struct SearchImagesArgs {
    query: Option<String>,
    queries: Option<Vec<String>>,
    path: Option<String>,
    recursive: Option<bool>,
    follow_symlinks: Option<bool>,
    threshold: Option<f32>,
    max_results: Option<usize>,
    sort: Option<String>,
    invert: Option<bool>,
    batch_size: Option<usize>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    exclude_dir: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct FindSimilarImagesArgs {
    image_path: String,
    path: Option<String>,
    recursive: Option<bool>,
    follow_symlinks: Option<bool>,
    threshold: Option<f32>,
    max_results: Option<usize>,
    sort: Option<String>,
    include_self: Option<bool>,
    batch_size: Option<usize>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    exclude_dir: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct IndexDirectoryArgs {
    path: String,
    recursive: Option<bool>,
    follow_symlinks: Option<bool>,
    batch_size: Option<usize>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    exclude_dir: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct PreviewImagesArgs {
    paths: Vec<String>,
    max_dimension: Option<u32>,
    format: Option<String>,
    quality: Option<u8>,
}

#[derive(Debug, Serialize)]
struct HitPayload {
    path: String,
    score: f32,
    size: u64,
}

#[derive(Debug, Serialize)]
struct StatsPayload {
    total_candidates: usize,
    cache_hits: usize,
    newly_embedded: usize,
    skipped_unreadable: usize,
}

impl From<IndexStats> for StatsPayload {
    fn from(stats: IndexStats) -> Self {
        Self {
            total_candidates: stats.total_candidates,
            cache_hits: stats.cache_hits,
            newly_embedded: stats.newly_embedded,
            skipped_unreadable: stats.skipped_unreadable,
        }
    }
}

#[derive(Debug, Serialize)]
struct SearchResponsePayload {
    queries: Vec<String>,
    path: String,
    threshold: f32,
    invert: bool,
    matches: Vec<HitPayload>,
    returned: usize,
    stats: StatsPayload,
    warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct SimilarResponsePayload {
    image_path: String,
    path: String,
    threshold: f32,
    include_self: bool,
    matches: Vec<HitPayload>,
    returned: usize,
    stats: StatsPayload,
    warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct IndexResponsePayload {
    path: String,
    stats: StatsPayload,
    warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct PreviewMetadataPayload {
    path: String,
    mime_type: &'static str,
    width: u32,
    height: u32,
    original_width: u32,
    original_height: u32,
    bytes: usize,
}

pub(crate) struct EngineSlot<F: EngineFactory> {
    factory: F,
    engine: Option<SearchEngine<F::Embedder, F::Store>>,
}

impl<F: EngineFactory> EngineSlot<F> {
    pub(crate) fn new(factory: F) -> Self {
        Self {
            factory,
            engine: None,
        }
    }

    fn get_or_init(&mut self) -> vgrep_core::Result<&mut SearchEngine<F::Embedder, F::Store>> {
        if self.engine.is_none() {
            self.engine = Some(self.factory.create()?);
        }
        self.engine
            .as_mut()
            .ok_or_else(|| VgrepError::Store("search engine failed to initialize".into()))
    }
}

pub(crate) fn dispatch_tool<
    F: EngineFactory,
    W: WorkspaceOps + Sync,
    O: crate::ocr_tools::OcrEngineFactory,
>(
    name: &str,
    arguments: Value,
    engine_slot: &mut EngineSlot<F>,
    ocr_slot: &mut crate::ocr_tools::OcrSlot<O>,
    workspace: &W,
) -> Result<CallToolResult, ToolDispatchError> {
    match name {
        "search_images" => handle_search_images(arguments, engine_slot, workspace),
        "find_similar_images" => handle_find_similar_images(arguments, engine_slot, workspace),
        "index_directory" => handle_index_directory(arguments, engine_slot, workspace),
        "preview_images" => handle_preview_images(arguments, workspace),
        "ocr_search" => crate::ocr_tools::handle_ocr_search(arguments, ocr_slot, workspace),
        "extract_text" => crate::ocr_tools::handle_extract_text(arguments, ocr_slot, workspace),
        _ => Err(ToolDispatchError::InvalidParams(format!(
            "unknown tool: {name}"
        ))),
    }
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

fn parse_sort_order(raw: Option<&str>) -> Result<SortOrder, ToolDispatchError> {
    match raw.unwrap_or("score") {
        "score" => Ok(SortOrder::Score),
        "path" => Ok(SortOrder::Path),
        "none" => Ok(SortOrder::None),
        other => Err(ToolDispatchError::InvalidParams(format!(
            "invalid sort value '{other}', expected one of: score, path, none"
        ))),
    }
}

fn parse_positive_usize(
    value: Option<usize>,
    default: Option<usize>,
    name: &str,
) -> Result<Option<usize>, ToolDispatchError> {
    match value {
        Some(0) => Err(ToolDispatchError::InvalidParams(format!(
            "{name} must be at least 1"
        ))),
        Some(v) => Ok(Some(v)),
        None => Ok(default),
    }
}

fn validate_threshold(threshold: Option<f32>) -> Result<Option<f32>, ToolDispatchError> {
    if let Some(t) = threshold {
        if !t.is_finite() {
            return Err(ToolDispatchError::InvalidParams(
                "threshold must be a finite number".into(),
            ));
        }
    }
    Ok(threshold)
}

fn handle_search_images<F: EngineFactory, W: WorkspaceOps>(
    arguments: Value,
    engine_slot: &mut EngineSlot<F>,
    workspace: &W,
) -> Result<CallToolResult, ToolDispatchError> {
    let args: SearchImagesArgs = parse_args(arguments)?;
    let patterns = collect_query_patterns(args.query, args.queries)?;
    let sort = parse_sort_order(args.sort.as_deref())?;
    let threshold = validate_threshold(args.threshold)?;
    let max_count =
        parse_positive_usize(args.max_results, Some(DEFAULT_MAX_RESULTS), "max_results")?;
    let batch_size = parse_positive_usize(args.batch_size, Some(DEFAULT_BATCH_SIZE), "batch_size")?
        .unwrap_or(DEFAULT_BATCH_SIZE);

    let root = args.path.unwrap_or_else(|| ".".into());
    let walk_req = WalkRequest {
        path: root.clone().into(),
        recursive: args.recursive.unwrap_or(true),
        follow_symlinks: args.follow_symlinks.unwrap_or(false),
        include: args.include.unwrap_or_default(),
        exclude: args.exclude.unwrap_or_default(),
        exclude_dir: args.exclude_dir.unwrap_or_default(),
    };

    let engine = match engine_slot.get_or_init() {
        Ok(engine) => engine,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };

    let walk = match workspace.discover_candidates(&walk_req) {
        Ok(walk) => walk,
        Err(err) => return Ok(CallToolResult::error(err)),
    };

    let options = SearchOptions {
        threshold,
        invert: args.invert.unwrap_or(false),
        max_count,
        sort,
        batch_size,
    };

    let effective_threshold =
        threshold.unwrap_or_else(|| engine.embedder().model_info().default_threshold);
    let report = match engine.search(
        &SearchQuery::Text(patterns.clone()),
        &walk.candidates,
        &options,
        |candidate| workspace.decode_image(&candidate.display_path),
    ) {
        Ok(report) => report,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };

    let mut warnings = walk.warnings;
    warnings.extend(report.warnings);

    let matches: Vec<HitPayload> = report
        .matches
        .into_iter()
        .map(|hit| HitPayload {
            path: hit.path.to_string_lossy().into_owned(),
            score: hit.score,
            size: hit.size,
        })
        .collect();

    let payload = SearchResponsePayload {
        queries: patterns,
        path: root,
        threshold: effective_threshold,
        invert: options.invert,
        returned: matches.len(),
        matches,
        stats: report.stats.into(),
        warnings,
    };

    serialize_tool_json(&payload)
}

fn collect_query_patterns(
    query: Option<String>,
    queries: Option<Vec<String>>,
) -> Result<Vec<String>, ToolDispatchError> {
    let mut patterns = Vec::new();
    if let Some(q) = query {
        if q.trim().is_empty() {
            return Err(ToolDispatchError::InvalidParams(
                "query must not be empty".into(),
            ));
        }
        patterns.push(q);
    }
    if let Some(list) = queries {
        for item in list {
            if item.trim().is_empty() {
                return Err(ToolDispatchError::InvalidParams(
                    "queries entries must not be empty".into(),
                ));
            }
            patterns.push(item);
        }
    }
    if patterns.is_empty() {
        return Err(ToolDispatchError::InvalidParams(
            "at least one non-empty query or queries entry is required".into(),
        ));
    }
    Ok(patterns)
}

fn handle_find_similar_images<F: EngineFactory, W: WorkspaceOps>(
    arguments: Value,
    engine_slot: &mut EngineSlot<F>,
    workspace: &W,
) -> Result<CallToolResult, ToolDispatchError> {
    let args: FindSimilarImagesArgs = parse_args(arguments)?;
    if args.image_path.trim().is_empty() {
        return Err(ToolDispatchError::InvalidParams(
            "image_path must not be empty".into(),
        ));
    }
    let sort = parse_sort_order(args.sort.as_deref())?;
    let threshold = validate_threshold(args.threshold)?;
    let max_count =
        parse_positive_usize(args.max_results, Some(DEFAULT_MAX_RESULTS), "max_results")?;
    let batch_size = parse_positive_usize(args.batch_size, Some(DEFAULT_BATCH_SIZE), "batch_size")?
        .unwrap_or(DEFAULT_BATCH_SIZE);
    let include_self = args.include_self.unwrap_or(false);

    let root = args.path.unwrap_or_else(|| ".".into());
    let walk_req = WalkRequest {
        path: root.clone().into(),
        recursive: args.recursive.unwrap_or(true),
        follow_symlinks: args.follow_symlinks.unwrap_or(false),
        include: args.include.unwrap_or_default(),
        exclude: args.exclude.unwrap_or_default(),
        exclude_dir: args.exclude_dir.unwrap_or_default(),
    };

    let engine = match engine_slot.get_or_init() {
        Ok(engine) => engine,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };

    let query_path = Path::new(&args.image_path);
    let query_image = match workspace.decode_image(query_path) {
        Ok(img) => img,
        Err(err) => return Ok(CallToolResult::error(err)),
    };

    let mut walk = match workspace.discover_candidates(&walk_req) {
        Ok(walk) => walk,
        Err(err) => return Ok(CallToolResult::error(err)),
    };

    if !include_self {
        let query_key = canonical_key_for(query_path);
        walk.candidates
            .retain(|c| c.canonical_key != query_key && c.display_path != query_path);
    }

    let options = SearchOptions {
        threshold,
        invert: false,
        max_count,
        sort,
        batch_size,
    };

    let effective_threshold =
        threshold.unwrap_or_else(|| engine.embedder().model_info().default_threshold);
    let report = match engine.search(
        &SearchQuery::Image(query_image),
        &walk.candidates,
        &options,
        |candidate| workspace.decode_image(&candidate.display_path),
    ) {
        Ok(report) => report,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };

    let mut warnings = walk.warnings;
    warnings.extend(report.warnings);

    let matches: Vec<HitPayload> = report
        .matches
        .into_iter()
        .map(|hit| HitPayload {
            path: hit.path.to_string_lossy().into_owned(),
            score: hit.score,
            size: hit.size,
        })
        .collect();

    let payload = SimilarResponsePayload {
        image_path: args.image_path,
        path: root,
        threshold: effective_threshold,
        include_self,
        returned: matches.len(),
        matches,
        stats: report.stats.into(),
        warnings,
    };

    serialize_tool_json(&payload)
}

fn handle_index_directory<F: EngineFactory, W: WorkspaceOps>(
    arguments: Value,
    engine_slot: &mut EngineSlot<F>,
    workspace: &W,
) -> Result<CallToolResult, ToolDispatchError> {
    let args: IndexDirectoryArgs = parse_args(arguments)?;
    if args.path.trim().is_empty() {
        return Err(ToolDispatchError::InvalidParams(
            "path must not be empty".into(),
        ));
    }
    let batch_size = parse_positive_usize(args.batch_size, Some(DEFAULT_BATCH_SIZE), "batch_size")?
        .unwrap_or(DEFAULT_BATCH_SIZE);

    let walk_req = WalkRequest {
        path: args.path.clone().into(),
        recursive: args.recursive.unwrap_or(true),
        follow_symlinks: args.follow_symlinks.unwrap_or(false),
        include: args.include.unwrap_or_default(),
        exclude: args.exclude.unwrap_or_default(),
        exclude_dir: args.exclude_dir.unwrap_or_default(),
    };

    let engine = match engine_slot.get_or_init() {
        Ok(engine) => engine,
        Err(err) => return Ok(CallToolResult::error(err.to_string())),
    };

    let walk = match workspace.discover_candidates(&walk_req) {
        Ok(walk) => walk,
        Err(err) => return Ok(CallToolResult::error(err)),
    };

    let (stats, index_warnings) =
        match engine.index_candidates(&walk.candidates, batch_size, |candidate| {
            workspace.decode_image(&candidate.display_path)
        }) {
            Ok(res) => res,
            Err(err) => return Ok(CallToolResult::error(err.to_string())),
        };

    let mut warnings = walk.warnings;
    warnings.extend(index_warnings);

    let payload = IndexResponsePayload {
        path: args.path,
        stats: stats.into(),
        warnings,
    };

    serialize_tool_json(&payload)
}

fn handle_preview_images<W: WorkspaceOps>(
    arguments: Value,
    workspace: &W,
) -> Result<CallToolResult, ToolDispatchError> {
    let args: PreviewImagesArgs = parse_args(arguments)?;
    if args.paths.is_empty() {
        return Err(ToolDispatchError::InvalidParams(
            "paths must contain at least one image path".into(),
        ));
    }
    if args.paths.len() > MAX_PREVIEW_BATCH {
        return Err(ToolDispatchError::InvalidParams(format!(
            "paths cannot exceed {MAX_PREVIEW_BATCH} images per call"
        )));
    }
    for path in &args.paths {
        if path.trim().is_empty() {
            return Err(ToolDispatchError::InvalidParams(
                "paths must not contain empty strings".into(),
            ));
        }
    }

    let format = match args.format.as_deref() {
        Some(raw) => PreviewFormat::parse(raw).ok_or_else(|| {
            ToolDispatchError::InvalidParams(format!(
                "invalid preview format '{raw}', expected one of: jpeg, jpg, png"
            ))
        })?,
        None => PreviewFormat::Jpeg,
    };

    let quality = match args.quality {
        Some(0 | 101..) => {
            return Err(ToolDispatchError::InvalidParams(
                "quality must be between 1 and 100".into(),
            ));
        }
        Some(q) => q,
        None => 85,
    };

    let max_dimension = match args.max_dimension {
        Some(dim) if !(32..=2048).contains(&dim) => {
            return Err(ToolDispatchError::InvalidParams(
                "max_dimension must be between 32 and 2048".into(),
            ));
        }
        Some(dim) => dim,
        None => 512,
    };

    let options = PreviewOptions {
        max_dimension,
        format,
        quality,
    };

    let mut content = Vec::with_capacity(args.paths.len() * 2);
    let mut is_error = false;

    for raw_path in &args.paths {
        let path = Path::new(raw_path);
        match workspace.render_preview(path, &options) {
            Ok(preview) => {
                let meta = PreviewMetadataPayload {
                    path: raw_path.clone(),
                    mime_type: preview.mime_type,
                    width: preview.width,
                    height: preview.height,
                    original_width: preview.original_width,
                    original_height: preview.original_height,
                    bytes: preview.byte_len,
                };
                let meta_text = serde_json::to_string(&meta)
                    .map_err(|err| ToolDispatchError::Internal(err.to_string()))?;
                content.push(ContentBlock::Text { text: meta_text });
                content.push(ContentBlock::Image {
                    data: preview.base64_data,
                    mime_type: preview.mime_type.to_owned(),
                });
            }
            Err(err) => {
                is_error = true;
                content.push(ContentBlock::Text {
                    text: format!("error previewing {raw_path}: {err}"),
                });
            }
        }
    }

    Ok(CallToolResult { content, is_error })
}

fn serialize_tool_json<T: Serialize>(payload: &T) -> Result<CallToolResult, ToolDispatchError> {
    let text = serde_json::to_string(payload)
        .map_err(|err| ToolDispatchError::Internal(err.to_string()))?;
    Ok(CallToolResult::text(text))
}
