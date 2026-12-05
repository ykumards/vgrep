use std::path::PathBuf;

/// Static metadata identifying an embedding model and its scoring defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    /// Stable identifier persisted in the index (e.g., `google/siglip2-base-patch16-224@<rev> preprocess=1`).
    pub id: String,
    /// Output embedding vector length.
    pub embedding_dim: usize,
    /// Square input image side expected by fixed-resolution vision towers (e.g., 224).
    pub image_size: u32,
    /// Default similarity threshold for matching when the caller does not override it.
    pub default_threshold: f32,
}

/// Decoded 8-bit RGB image buffer (row-major, 3 bytes per pixel).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl DecodedImage {
    /// Creates a new RGB image buffer if `rgb.len() == width * height * 3`.
    #[must_use]
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Option<Self> {
        let expected = usize::try_from(width)
            .ok()?
            .checked_mul(usize::try_from(height).ok()?)?
            .checked_mul(3)?;
        if rgb.len() != expected || width == 0 || height == 0 {
            return None;
        }
        Some(Self { width, height, rgb })
    }
}

/// A candidate file discovered by the walker before indexing/scoring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateFile {
    /// Path displayed to the user (relative or as given).
    pub display_path: PathBuf,
    /// Canonical absolute path used as the stable cache key.
    pub canonical_key: String,
    /// File size in bytes.
    pub size: u64,
    /// Last modification time in Unix nanoseconds.
    pub mtime_ns: i64,
}

/// What the caller is searching for.
#[derive(Debug, Clone, PartialEq)]
pub enum SearchQuery {
    /// One or more text descriptions; an image's score is its max match across all patterns.
    Text(Vec<String>),
    /// Image-to-image similarity search (`--like` / `find_similar_images`).
    Image(DecodedImage),
}

/// Ordering applied to matched results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SortOrder {
    /// Best matches first (or lowest score first when `invert` is true).
    #[default]
    Score,
    /// Lexicographical order by `display_path`.
    Path,
    /// Preserve input discovery order.
    None,
}

/// Controls filtering, sorting, and truncation of search results.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchOptions {
    /// Minimum score to count as a match (`None` uses `ModelInfo::default_threshold`).
    pub threshold: Option<f32>,
    /// Select images that do *not* meet the threshold (`-v`).
    pub invert: bool,
    /// Maximum number of matches to return (`None` = unlimited).
    pub max_count: Option<usize>,
    /// Result ordering.
    pub sort: SortOrder,
    /// Vision batch size when embedding uncached images.
    pub batch_size: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            threshold: None,
            invert: false,
            max_count: None,
            sort: SortOrder::Score,
            batch_size: 16,
        }
    }
}

/// A single scored image match.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub path: PathBuf,
    pub score: f32,
    pub size: u64,
}

/// Statistics about cache reuse during an index or search pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub total_candidates: usize,
    pub cache_hits: usize,
    pub newly_embedded: usize,
    pub skipped_unreadable: usize,
}

/// Output of a completed search run.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchReport {
    /// Selected images (matching, or non-matching when `invert` is true), sorted and truncated.
    pub matches: Vec<SearchHit>,
    /// Complementary set of readable images not selected (used for `-L`).
    pub non_matches: Vec<SearchHit>,
    /// Indexing and cache statistics.
    pub stats: IndexStats,
    /// Non-fatal per-file warnings (e.g., corrupt images).
    pub warnings: Vec<String>,
}
