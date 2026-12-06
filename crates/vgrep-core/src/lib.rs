pub mod clip;
pub mod embedder;
pub mod engine;
pub mod error;
pub mod fetch;
pub mod image_io;
pub mod index;
mod kernels;
pub mod ocr;
pub mod ocr_store;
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
    pub use crate::ocr::{FakeOcrEngine, InMemoryOcrStore, encode_fake_ocr_rgb};
}

pub use clip::{ClipEmbedder, ClipTokenizer};
pub use embedder::{Embedder, cosine_similarity, l2_normalize, sigmoid_score};
pub use engine::SearchEngine;
pub use error::{Result, VgrepError};
pub use fetch::{
    ModelPaths, ModelPreset, OcrModelPaths, ensure_model_files, ensure_model_files_for,
    ensure_ocr_model_files, model_ready, model_ready_for, ocr_model_dir, ocr_model_ready,
    vgrep_home,
};
pub use image_io::{
    SIGLIP2_IMAGE_SIZE, decode_image_bytes, decode_image_file, preprocess_siglip2, resize_rgb,
    resize_thumbnail,
};
pub use index::{CachedEntry, EmbeddingStore};
pub use ocr::{
    CachedOcrEntry, ExtractedText, OCR_PREPROCESS_VERSION, OcrEngine, OcrHit, OcrLineMatch,
    OcrModelInfo, OcrQuery, OcrSearchEngine, OcrSearchOptions, OcrSearchReport, OcrStats, OcrStore,
    OcrsEngine, compile_patterns,
};
pub use ocr_store::{SqliteOcrStore, default_ocr_cache_path};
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

#[derive(Debug)]
pub enum AnyEmbedder {
    Siglip2(Box<Siglip2Embedder>),
    Clip(Box<ClipEmbedder>),
}

impl AnyEmbedder {
    pub fn load(preset: ModelPreset, paths: &ModelPaths) -> Result<Self> {
        match preset {
            ModelPreset::Siglip2 => Ok(Self::Siglip2(Box::new(Siglip2Embedder::load(paths)?))),
            ModelPreset::TinyClip => Ok(Self::Clip(Box::new(ClipEmbedder::load(paths)?))),
        }
    }
}

impl Embedder for AnyEmbedder {
    fn model_info(&self) -> &ModelInfo {
        match self {
            Self::Siglip2(inner) => inner.model_info(),
            Self::Clip(inner) => inner.model_info(),
        }
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        match self {
            Self::Siglip2(inner) => inner.embed_text(text),
            Self::Clip(inner) => inner.embed_text(text),
        }
    }

    fn embed_query(&self, text: &str) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Siglip2(inner) => inner.embed_query(text),
            Self::Clip(inner) => inner.embed_query(text),
        }
    }

    fn embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Siglip2(inner) => inner.embed_images(images),
            Self::Clip(inner) => inner.embed_images(images),
        }
    }

    fn score(&self, query: &[f32], image: &[f32]) -> f32 {
        match self {
            Self::Siglip2(inner) => inner.score(query, image),
            Self::Clip(inner) => inner.score(query, image),
        }
    }

    fn score_image_to_image(&self, query_image: &[f32], candidate_image: &[f32]) -> f32 {
        match self {
            Self::Siglip2(inner) => inner.score_image_to_image(query_image, candidate_image),
            Self::Clip(inner) => inner.score_image_to_image(query_image, candidate_image),
        }
    }
}
