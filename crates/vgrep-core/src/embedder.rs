use crate::error::{Result, VgrepError};
use crate::types::{DecodedImage, ModelInfo};

/// Contract implemented by every multimodal embedding backend
/// (e.g., `SigLIP` 2 Pure Rust + BLAS, an HTTP VLM server, or `FakeEmbedder`).
pub trait Embedder: Send + Sync {
    /// Static model metadata used for cache invalidation and scoring defaults.
    fn model_info(&self) -> &ModelInfo;

    /// Embeds a single text query into an L2-normalized vector of length `embedding_dim`.
    fn embed_text(&self, text: &str) -> Result<Vec<f32>>;

    /// Embeds a batch of decoded RGB images into L2-normalized vectors of length `embedding_dim`.
    fn embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>>;

    /// Scores a query embedding against an image embedding.
    ///
    /// Defaults to raw cosine similarity (dot product of L2-normalized vectors).
    /// Calibrated models like `SigLIP` 2 override this with [`sigmoid_score`].
    fn score(&self, query: &[f32], image: &[f32]) -> f32 {
        cosine_similarity(query, image)
    }

    /// Scores two image embeddings (used for `--like` / `find_similar_images`).
    fn score_image_to_image(&self, query_image: &[f32], candidate_image: &[f32]) -> f32 {
        cosine_similarity(query_image, candidate_image)
    }
}

/// Computes the dot product of two equal-length vectors (cosine similarity when unit-normalized).
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Calibrated `SigLIP` / `SigLIP` 2 similarity: `sigmoid(scale * dot + bias)`.
#[must_use]
pub fn sigmoid_score(a: &[f32], b: &[f32], logit_scale: f32, logit_bias: f32) -> f32 {
    let logit = logit_scale * cosine_similarity(a, b) + logit_bias;
    1.0 / (1.0 + (-logit).exp())
}

/// Normalizes a vector in place to unit L2 length. Returns an error on a zero/non-finite vector.
pub fn l2_normalize(vec: &mut [f32]) -> Result<()> {
    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if !norm_sq.is_finite() || norm_sq <= 0.0 {
        return Err(VgrepError::Model(
            "cannot L2-normalize zero or non-finite embedding".into(),
        ));
    }
    let inv = norm_sq.sqrt().recip();
    for v in vec {
        *v *= inv;
    }
    Ok(())
}

/// Deterministic offline [`Embedder`] for unit and integration tests.
///
/// Maps image mean RGB colors into a 4D normalized vector `[r, g, b, luma]`, and
/// maps text containing color keywords (`red`, `green`, `blue`, `white`, `bright`)
/// into matching directions so ranking, thresholds, and `--like` can be tested
/// reliably without model weights.
#[cfg(any(test, feature = "test-doubles"))]
#[derive(Debug, Clone)]
pub struct FakeEmbedder {
    info: ModelInfo,
}

#[cfg(any(test, feature = "test-doubles"))]
impl Default for FakeEmbedder {
    fn default() -> Self {
        Self::new("fake-embedder-v1")
    }
}

#[cfg(any(test, feature = "test-doubles"))]
impl FakeEmbedder {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            info: ModelInfo {
                id: id.into(),
                embedding_dim: 4,
                image_size: 16,
                default_threshold: 0.70,
            },
        }
    }
}

#[cfg(any(test, feature = "test-doubles"))]
impl Embedder for FakeEmbedder {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let lower = text.to_ascii_lowercase();
        let mut v = [0.05_f32; 4];
        if lower.contains("red") {
            v[0] += 1.0;
        }
        if lower.contains("green") {
            v[1] += 1.0;
        }
        if lower.contains("blue") {
            v[2] += 1.0;
        }
        if lower.contains("white") || lower.contains("bright") {
            v[0] += 0.6;
            v[1] += 0.6;
            v[2] += 0.6;
            v[3] += 1.0;
        }
        let mut out = v.to_vec();
        l2_normalize(&mut out)?;
        Ok(out)
    }

    fn embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>> {
        images
            .iter()
            .map(|img| {
                let pixels = (img.rgb.len() / 3).max(1) as f32;
                let mut sums = [0.0_f32; 3];
                for chunk in img.rgb.chunks_exact(3) {
                    sums[0] += f32::from(chunk[0]) / 255.0;
                    sums[1] += f32::from(chunk[1]) / 255.0;
                    sums[2] += f32::from(chunk[2]) / 255.0;
                }
                let r = sums[0] / pixels;
                let g = sums[1] / pixels;
                let b = sums[2] / pixels;
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                let mut out = vec![r + 0.01, g + 0.01, b + 0.01, luma * 0.25 + 0.01];
                l2_normalize(&mut out)?;
                Ok(out)
            })
            .collect()
    }
}
