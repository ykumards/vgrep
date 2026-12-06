use crate::error::{Result, VgrepError};
use crate::types::{DecodedImage, ModelInfo};

pub trait Embedder: Send + Sync {
    fn model_info(&self) -> &ModelInfo;

    fn embed_text(&self, text: &str) -> Result<Vec<f32>>;

    fn embed_query(&self, text: &str) -> Result<Vec<Vec<f32>>> {
        Ok(vec![self.embed_text(text)?])
    }

    fn embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>>;

    fn score(&self, query: &[f32], image: &[f32]) -> f32 {
        cosine_similarity(query, image)
    }

    fn score_image_to_image(&self, query_image: &[f32], candidate_image: &[f32]) -> f32 {
        cosine_similarity(query_image, candidate_image)
    }
}

#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[must_use]
pub fn sigmoid_score(a: &[f32], b: &[f32], logit_scale: f32, logit_bias: f32) -> f32 {
    let logit = logit_scale * cosine_similarity(a, b) + logit_bias;
    1.0 / (1.0 + (-logit).exp())
}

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
