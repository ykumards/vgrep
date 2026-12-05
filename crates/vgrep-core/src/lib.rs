pub mod embedder;
pub mod engine;
pub mod error;
pub mod fetch;
pub mod image_io;
pub mod index;
mod kernels;
mod safetensors;
pub mod siglip2;
pub mod sqlite_store;
pub mod tokenizer;
pub mod types;
pub mod walk;

#[cfg(any(test, feature = "test-doubles"))]
pub mod test_doubles {
    pub use crate::embedder::FakeEmbedder;
    pub use crate::index::InMemoryStore;
}

pub use embedder::{Embedder, cosine_similarity, l2_normalize, sigmoid_score};
pub use engine::SearchEngine;
pub use error::{Result, VgrepError};
pub use fetch::{ModelPaths, ensure_model_files, model_ready, vgrep_home};
pub use image_io::{
    SIGLIP2_IMAGE_SIZE, decode_image_bytes, decode_image_file, preprocess_siglip2, resize_rgb,
    resize_thumbnail,
};
pub use index::{CachedEntry, EmbeddingStore};
pub use siglip2::{Siglip2Embedder, preprocess_decoded_image};
pub use sqlite_store::{SqliteStore, default_cache_path};
pub use tokenizer::Tokenizer;
pub use types::{
    CandidateFile, DecodedImage, IndexStats, ModelInfo, SearchHit, SearchOptions, SearchQuery,
    SearchReport, SortOrder,
};
pub use walk::{
    WalkOptions, WalkReport, candidate_from_path, canonical_key, is_image_path, walk_candidates,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const PREPROCESS_VERSION: u32 = 1;
