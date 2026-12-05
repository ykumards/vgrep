//! Core semantic image search library for `vgrep`.
//!
//! This crate owns the domain contracts ([`Embedder`], [`EmbeddingStore`],
//! [`SearchEngine`]) and must remain independent of CLI flags, terminal
//! graphics, and MCP transport framing.

pub mod embedder;
pub mod engine;
pub mod error;
pub mod index;
pub mod types;

#[cfg(any(test, feature = "test-doubles"))]
pub mod test_doubles {
    //! Deterministic, offline test doubles for unit and integration tests.
    pub use crate::embedder::FakeEmbedder;
    pub use crate::index::InMemoryStore;
}

pub use embedder::{Embedder, cosine_similarity, l2_normalize, sigmoid_score};
pub use engine::SearchEngine;
pub use error::{Result, VgrepError};
pub use index::{CachedEntry, EmbeddingStore};
pub use types::{
    CandidateFile, DecodedImage, IndexStats, ModelInfo, SearchHit, SearchOptions, SearchQuery,
    SearchReport, SortOrder,
};

/// Crate version shared by CLI and MCP frontends.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Bump whenever image preprocessing changes so cached embeddings invalidate cleanly.
pub const PREPROCESS_VERSION: u32 = 1;
