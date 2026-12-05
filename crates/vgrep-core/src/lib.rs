//! Core semantic image search library for `vgrep`.
//!
//! This crate owns the domain contracts ([`Embedder`], [`EmbeddingStore`],
//! [`SearchEngine`]) and must remain independent of CLI flags, terminal
//! graphics, and MCP transport framing.

pub mod embedder;
pub mod engine;
pub mod error;
pub mod image_io;
pub mod index;
pub mod sqlite_store;
pub mod types;
pub mod walk;

#[cfg(any(test, feature = "test-doubles"))]
pub mod test_doubles {
    //! Deterministic, offline test doubles for unit and integration tests.
    pub use crate::embedder::FakeEmbedder;
    pub use crate::index::InMemoryStore;
}

pub use embedder::{Embedder, cosine_similarity, l2_normalize, sigmoid_score};
pub use engine::SearchEngine;
pub use error::{Result, VgrepError};
pub use image_io::{
    SIGLIP2_IMAGE_SIZE, decode_image_bytes, decode_image_file, preprocess_siglip2, resize_rgb,
    resize_thumbnail,
};
pub use index::{CachedEntry, EmbeddingStore};
pub use sqlite_store::{SqliteStore, default_cache_path};
pub use types::{
    CandidateFile, DecodedImage, IndexStats, ModelInfo, SearchHit, SearchOptions, SearchQuery,
    SearchReport, SortOrder,
};
pub use walk::{
    WalkOptions, WalkReport, candidate_from_path, canonical_key, is_image_path, walk_candidates,
};

/// Crate version shared by CLI and MCP frontends.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Bump whenever image preprocessing changes so cached embeddings invalidate cleanly.
pub const PREPROCESS_VERSION: u32 = 1;
