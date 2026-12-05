use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub embedding_dim: usize,
    pub image_size: u32,
    pub default_threshold: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl DecodedImage {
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateFile {
    pub display_path: PathBuf,
    pub canonical_key: String,
    pub size: u64,
    pub mtime_ns: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SearchQuery {
    Text(Vec<String>),
    Image(DecodedImage),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SortOrder {
    #[default]
    Score,
    Path,
    None,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchOptions {
    pub threshold: Option<f32>,
    pub invert: bool,
    pub max_count: Option<usize>,
    pub sort: SortOrder,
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

#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub path: PathBuf,
    pub score: f32,
    pub size: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub total_candidates: usize,
    pub cache_hits: usize,
    pub newly_embedded: usize,
    pub skipped_unreadable: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchReport {
    pub matches: Vec<SearchHit>,
    pub non_matches: Vec<SearchHit>,
    pub stats: IndexStats,
    pub warnings: Vec<String>,
}
