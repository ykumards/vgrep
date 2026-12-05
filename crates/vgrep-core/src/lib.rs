pub mod embedder;
pub mod engine;
pub mod error;
pub mod fetch;
pub mod index;
mod kernels;
mod safetensors;
pub mod siglip2;
pub mod tokenizer;
pub mod types;

#[cfg(any(test, feature = "test-doubles"))]
pub mod test_doubles {
    pub use crate::embedder::FakeEmbedder;
    pub use crate::index::InMemoryStore;
}

pub use embedder::{Embedder, cosine_similarity, l2_normalize, sigmoid_score};
pub use engine::SearchEngine;
pub use error::{Result, VgrepError};
pub use fetch::{ModelPaths, ensure_model_files, model_ready, vgrep_home};
pub use index::{CachedEntry, EmbeddingStore};
pub use siglip2::{Siglip2Embedder, preprocess_decoded_image};
pub use tokenizer::Tokenizer;
pub use types::{
    CandidateFile, DecodedImage, IndexStats, ModelInfo, SearchHit, SearchOptions, SearchQuery,
    SearchReport, SortOrder,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const PREPROCESS_VERSION: u32 = 1;
