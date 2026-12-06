use std::path::Path;

use crate::PREPROCESS_VERSION;
use crate::embedder::{Embedder, cosine_similarity, l2_normalize, sigmoid_score};
use crate::error::{Result, VgrepError};
use crate::fetch::{MODEL_REPO, MODEL_SHORT_REV, ModelPaths};
use crate::kernels::{
    AttentionInputs, AttentionScratch, add_in_place, gelu_pytorch_tanh_in_place, layer_norm,
    linear, multihead_attention,
};
use crate::safetensors::SafeTensors;
use crate::tokenizer::Tokenizer;
use crate::types::{DecodedImage, ModelInfo};

const DEFAULT_SIGLIP2_THRESHOLD: f32 = 0.02;

#[derive(Debug, Clone, Copy)]
struct Siglip2Config {
    image_size: usize,
    patch_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_vision_layers: usize,
    num_text_layers: usize,
    max_position_embeddings: usize,
    vocab_size: usize,
    layer_norm_eps: f64,
}

impl Siglip2Config {
    const fn base_patch16_224() -> Self {
        Self {
            image_size: 224,
            patch_size: 16,
            hidden_size: 768,
            intermediate_size: 3072,
            num_heads: 12,
            num_vision_layers: 12,
            num_text_layers: 12,
            max_position_embeddings: 64,
            vocab_size: 256_000,
            layer_norm_eps: 1e-6,
        }
    }

    fn grid_size(self) -> usize {
        self.image_size / self.patch_size
    }

    fn num_patches(self) -> usize {
        let g = self.grid_size();
        g * g
    }

    fn head_dim(self) -> usize {
        self.hidden_size / self.num_heads
    }
}

struct EncoderWorkspace {
    norm_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    proj_buf: Vec<f32>,
    mlp_buf: Vec<f32>,
    scratch: AttentionScratch,
}

impl EncoderWorkspace {
    fn new(total_tokens: usize, hidden: usize, intermediate: usize) -> Self {
        Self {
            norm_buf: vec![0.0_f32; total_tokens * hidden],
            q_buf: vec![0.0_f32; total_tokens * hidden],
            k_buf: vec![0.0_f32; total_tokens * hidden],
            v_buf: vec![0.0_f32; total_tokens * hidden],
            attn_buf: vec![0.0_f32; total_tokens * hidden],
            proj_buf: vec![0.0_f32; total_tokens * hidden],
            mlp_buf: vec![0.0_f32; total_tokens * intermediate],
            scratch: AttentionScratch::default(),
        }
    }
}

#[derive(Debug)]
pub struct Siglip2Embedder {
    info: ModelInfo,
    config: Siglip2Config,
    weights: SafeTensors,
    tokenizer: Tokenizer,
    logit_scale_exp: f32,
    logit_bias: f32,
}

impl Siglip2Embedder {
    pub fn load(paths: &ModelPaths) -> Result<Self> {
        let weights = SafeTensors::open(&paths.weights)?;
        let tokenizer = Tokenizer::load(&paths.tokenizer)?;
        Self::from_parts(weights, tokenizer, Siglip2Config::base_patch16_224())
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let paths = ModelPaths::from_dir(dir.to_path_buf());
        Self::load(&paths)
    }

    fn from_parts(
        weights: SafeTensors,
        tokenizer: Tokenizer,
        config: Siglip2Config,
    ) -> Result<Self> {
        if tokenizer.max_length() != config.max_position_embeddings {
            return Err(VgrepError::Model(format!(
                "tokenizer max_length {} != config max_position_embeddings {}",
                tokenizer.max_length(),
                config.max_position_embeddings
            )));
        }
        if config.image_size == 0
            || config.patch_size == 0
            || !config.image_size.is_multiple_of(config.patch_size)
            || config.num_heads == 0
            || !config.hidden_size.is_multiple_of(config.num_heads)
        {
            return Err(VgrepError::Model(
                "invalid SigLIP 2 model dimensions".into(),
            ));
        }

        let scale_tensor = weights.tensor_f32("logit_scale", &[1])?;
        let bias_tensor = weights.tensor_f32("logit_bias", &[1])?;
        let logit_scale_exp = scale_tensor[0].exp();
        let logit_bias = bias_tensor[0];

        let info = ModelInfo {
            id: format!("{MODEL_REPO}@{MODEL_SHORT_REV} preprocess={PREPROCESS_VERSION}"),
            embedding_dim: config.hidden_size,
            image_size: u32::try_from(config.image_size)
                .map_err(|_| VgrepError::Model("image_size overflows u32".into()))?,
            default_threshold: DEFAULT_SIGLIP2_THRESHOLD,
        };

        Ok(Self {
            info,
            config,
            weights,
            tokenizer,
            logit_scale_exp,
            logit_bias,
        })
    }

    #[must_use]
    pub fn logit_scale_exp(&self) -> f32 {
        self.logit_scale_exp
    }

    #[must_use]
    pub fn logit_bias(&self) -> f32 {
        self.logit_bias
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer.encode(text)
    }

    fn extract_patches(&self, pixels_chw: &[f32], batch: usize) -> Vec<f32> {
        let side = self.config.image_size;
        let patch = self.config.patch_size;
        let grid = self.config.grid_size();
        let num_patches = self.config.num_patches();
        let patch_dim = 3 * patch * patch;
        let img_floats = 3 * side * side;
        let mut patches = vec![0.0_f32; batch * num_patches * patch_dim];

        for b in 0..batch {
            let img = &pixels_chw[b * img_floats..(b + 1) * img_floats];
            let dst_img =
                &mut patches[b * num_patches * patch_dim..(b + 1) * num_patches * patch_dim];
            for py in 0..grid {
                for px in 0..grid {
                    let p_idx = py * grid + px;
                    let dst_patch = &mut dst_img[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                    for c in 0..3 {
                        let ch_offset = c * side * side;
                        let dst_c = c * patch * patch;
                        for ky in 0..patch {
                            let src_row = ch_offset + (py * patch + ky) * side + px * patch;
                            let dst_row = dst_c + ky * patch;
                            dst_patch[dst_row..dst_row + patch]
                                .copy_from_slice(&img[src_row..src_row + patch]);
                        }
                    }
                }
            }
        }
        patches
    }

    fn run_encoder_layer(
        &self,
        prefix: &str,
        seq_len: usize,
        batch: usize,
        x: &mut [f32],
        ws: &mut EncoderWorkspace,
    ) -> Result<()> {
        self.run_encoder_self_attn(prefix, seq_len, batch, x, ws)?;
        self.run_encoder_mlp(prefix, seq_len, batch, x, ws)
    }

    fn linear_from_tensor(
        &self,
        tensor_prefix: &str,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let weight = self
            .weights
            .tensor_f32(&format!("{tensor_prefix}.weight"), &[out_dim, in_dim])?;
        let bias = self
            .weights
            .tensor_f32(&format!("{tensor_prefix}.bias"), &[out_dim])?;
        linear(input, rows, in_dim, &weight, out_dim, Some(&bias), out)
    }

    fn run_encoder_self_attn(
        &self,
        prefix: &str,
        seq_len: usize,
        batch: usize,
        x: &mut [f32],
        ws: &mut EncoderWorkspace,
    ) -> Result<()> {
        let hidden = self.config.hidden_size;
        let num_heads = self.config.num_heads;
        let head_dim = self.config.head_dim();
        let eps = self.config.layer_norm_eps;
        let total_tokens = batch * seq_len;

        let ln1_w = self
            .weights
            .tensor_f32(&format!("{prefix}.layer_norm1.weight"), &[hidden])?;
        let ln1_b = self
            .weights
            .tensor_f32(&format!("{prefix}.layer_norm1.bias"), &[hidden])?;
        layer_norm(
            x,
            total_tokens,
            hidden,
            &ln1_w,
            &ln1_b,
            eps,
            &mut ws.norm_buf,
        )?;

        self.linear_from_tensor(
            &format!("{prefix}.self_attn.q_proj"),
            total_tokens,
            hidden,
            hidden,
            &ws.norm_buf,
            &mut ws.q_buf,
        )?;
        self.linear_from_tensor(
            &format!("{prefix}.self_attn.k_proj"),
            total_tokens,
            hidden,
            hidden,
            &ws.norm_buf,
            &mut ws.k_buf,
        )?;
        self.linear_from_tensor(
            &format!("{prefix}.self_attn.v_proj"),
            total_tokens,
            hidden,
            hidden,
            &ws.norm_buf,
            &mut ws.v_buf,
        )?;

        let item_elems = seq_len * hidden;
        for b in 0..batch {
            let s = b * item_elems;
            let e = s + item_elems;
            multihead_attention(
                &AttentionInputs {
                    query: &ws.q_buf[s..e],
                    key: &ws.k_buf[s..e],
                    value: &ws.v_buf[s..e],
                    q_len: seq_len,
                    kv_len: seq_len,
                    num_heads,
                    head_dim,
                    additive_mask: None,
                },
                &mut ws.attn_buf[s..e],
                &mut ws.scratch,
            )?;
        }

        self.linear_from_tensor(
            &format!("{prefix}.self_attn.out_proj"),
            total_tokens,
            hidden,
            hidden,
            &ws.attn_buf,
            &mut ws.proj_buf,
        )?;
        add_in_place(x, &ws.proj_buf)
    }

    fn run_encoder_mlp(
        &self,
        prefix: &str,
        seq_len: usize,
        batch: usize,
        x: &mut [f32],
        ws: &mut EncoderWorkspace,
    ) -> Result<()> {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let eps = self.config.layer_norm_eps;
        let total_tokens = batch * seq_len;

        let ln2_w = self
            .weights
            .tensor_f32(&format!("{prefix}.layer_norm2.weight"), &[hidden])?;
        let ln2_b = self
            .weights
            .tensor_f32(&format!("{prefix}.layer_norm2.bias"), &[hidden])?;
        layer_norm(
            x,
            total_tokens,
            hidden,
            &ln2_w,
            &ln2_b,
            eps,
            &mut ws.norm_buf,
        )?;

        let fc1_w = self
            .weights
            .tensor_f32(&format!("{prefix}.mlp.fc1.weight"), &[intermediate, hidden])?;
        let fc1_b = self
            .weights
            .tensor_f32(&format!("{prefix}.mlp.fc1.bias"), &[intermediate])?;
        let fc2_w = self
            .weights
            .tensor_f32(&format!("{prefix}.mlp.fc2.weight"), &[hidden, intermediate])?;
        let fc2_b = self
            .weights
            .tensor_f32(&format!("{prefix}.mlp.fc2.bias"), &[hidden])?;

        linear(
            &ws.norm_buf,
            total_tokens,
            hidden,
            &fc1_w,
            intermediate,
            Some(&fc1_b),
            &mut ws.mlp_buf,
        )?;
        gelu_pytorch_tanh_in_place(&mut ws.mlp_buf);
        linear(
            &ws.mlp_buf,
            total_tokens,
            intermediate,
            &fc2_w,
            hidden,
            Some(&fc2_b),
            &mut ws.proj_buf,
        )?;
        add_in_place(x, &ws.proj_buf)
    }

    fn run_vision_map_head(
        &self,
        batch: usize,
        ws: &mut EncoderWorkspace,
    ) -> Result<Vec<Vec<f32>>> {
        let hidden = self.config.hidden_size;
        let mut head_x = self.run_map_attention(batch, ws)?;
        self.run_map_mlp(batch, &mut head_x)?;

        let mut results = Vec::with_capacity(batch);
        for row in head_x.chunks_exact(hidden) {
            let mut emb = row.to_vec();
            l2_normalize(&mut emb)?;
            results.push(emb);
        }
        Ok(results)
    }

    fn run_map_attention(&self, batch: usize, ws: &mut EncoderWorkspace) -> Result<Vec<f32>> {
        let hidden = self.config.hidden_size;
        let num_patches = self.config.num_patches();
        let total_tokens = batch * num_patches;
        let num_heads = self.config.num_heads;
        let head_dim = self.config.head_dim();

        let probe = self
            .weights
            .tensor_f32("vision_model.head.probe", &[1, 1, hidden])?;
        let in_proj_w = self.weights.tensor_f32(
            "vision_model.head.attention.in_proj_weight",
            &[3 * hidden, hidden],
        )?;
        let in_proj_b = self
            .weights
            .tensor_f32("vision_model.head.attention.in_proj_bias", &[3 * hidden])?;

        let mat_elems = hidden * hidden;
        let w_q = &in_proj_w[0..mat_elems];
        let w_k = &in_proj_w[mat_elems..2 * mat_elems];
        let w_v = &in_proj_w[2 * mat_elems..3 * mat_elems];
        let b_q = &in_proj_b[0..hidden];
        let b_k = &in_proj_b[hidden..2 * hidden];
        let b_v = &in_proj_b[2 * hidden..3 * hidden];

        let mut q_probe = vec![0.0_f32; hidden];
        linear(&probe, 1, hidden, w_q, hidden, Some(b_q), &mut q_probe)?;
        linear(
            &ws.norm_buf,
            total_tokens,
            hidden,
            w_k,
            hidden,
            Some(b_k),
            &mut ws.k_buf,
        )?;
        linear(
            &ws.norm_buf,
            total_tokens,
            hidden,
            w_v,
            hidden,
            Some(b_v),
            &mut ws.v_buf,
        )?;

        let mut head_attn = vec![0.0_f32; batch * hidden];
        let img_tok_elems = num_patches * hidden;
        for b in 0..batch {
            let s = b * img_tok_elems;
            let e = s + img_tok_elems;
            multihead_attention(
                &AttentionInputs {
                    query: &q_probe,
                    key: &ws.k_buf[s..e],
                    value: &ws.v_buf[s..e],
                    q_len: 1,
                    kv_len: num_patches,
                    num_heads,
                    head_dim,
                    additive_mask: None,
                },
                &mut head_attn[b * hidden..(b + 1) * hidden],
                &mut ws.scratch,
            )?;
        }

        let head_out_w = self.weights.tensor_f32(
            "vision_model.head.attention.out_proj.weight",
            &[hidden, hidden],
        )?;
        let head_out_b = self
            .weights
            .tensor_f32("vision_model.head.attention.out_proj.bias", &[hidden])?;
        let mut head_x = vec![0.0_f32; batch * hidden];
        linear(
            &head_attn,
            batch,
            hidden,
            &head_out_w,
            hidden,
            Some(&head_out_b),
            &mut head_x,
        )?;
        Ok(head_x)
    }

    fn run_map_mlp(&self, batch: usize, head_x: &mut [f32]) -> Result<()> {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let eps = self.config.layer_norm_eps;

        let head_ln_w = self
            .weights
            .tensor_f32("vision_model.head.layernorm.weight", &[hidden])?;
        let head_ln_b = self
            .weights
            .tensor_f32("vision_model.head.layernorm.bias", &[hidden])?;
        let mut head_norm = vec![0.0_f32; batch * hidden];
        layer_norm(
            head_x,
            batch,
            hidden,
            &head_ln_w,
            &head_ln_b,
            eps,
            &mut head_norm,
        )?;

        let head_fc1_w = self
            .weights
            .tensor_f32("vision_model.head.mlp.fc1.weight", &[intermediate, hidden])?;
        let head_fc1_b = self
            .weights
            .tensor_f32("vision_model.head.mlp.fc1.bias", &[intermediate])?;
        let head_fc2_w = self
            .weights
            .tensor_f32("vision_model.head.mlp.fc2.weight", &[hidden, intermediate])?;
        let head_fc2_b = self
            .weights
            .tensor_f32("vision_model.head.mlp.fc2.bias", &[hidden])?;

        let mut head_mlp = vec![0.0_f32; batch * intermediate];
        linear(
            &head_norm,
            batch,
            hidden,
            &head_fc1_w,
            intermediate,
            Some(&head_fc1_b),
            &mut head_mlp,
        )?;
        gelu_pytorch_tanh_in_place(&mut head_mlp);
        let mut head_mlp_out = vec![0.0_f32; batch * hidden];
        linear(
            &head_mlp,
            batch,
            intermediate,
            &head_fc2_w,
            hidden,
            Some(&head_fc2_b),
            &mut head_mlp_out,
        )?;
        add_in_place(head_x, &head_mlp_out)
    }

    pub fn embed_preprocessed_pixels(
        &self,
        pixels_chw: &[f32],
        batch: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let side = self.config.image_size;
        let img_floats = 3 * side * side;
        if pixels_chw.len() != batch * img_floats {
            return Err(VgrepError::Model(format!(
                "pixels_chw length {} != batch*3*{}*{} ({})",
                pixels_chw.len(),
                side,
                side,
                batch * img_floats
            )));
        }
        if batch == 0 {
            return Ok(Vec::new());
        }

        let patch = self.config.patch_size;
        let num_patches = self.config.num_patches();
        let patch_dim = 3 * patch * patch;
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let eps = self.config.layer_norm_eps;
        let total_tokens = batch * num_patches;

        let patches = self.extract_patches(pixels_chw, batch);
        let patch_w = self.weights.tensor_f32(
            "vision_model.embeddings.patch_embedding.weight",
            &[hidden, 3, patch, patch],
        )?;
        let patch_b = self
            .weights
            .tensor_f32("vision_model.embeddings.patch_embedding.bias", &[hidden])?;
        let pos_emb = self.weights.tensor_f32(
            "vision_model.embeddings.position_embedding.weight",
            &[num_patches, hidden],
        )?;

        let mut x = vec![0.0_f32; total_tokens * hidden];
        linear(
            &patches,
            total_tokens,
            patch_dim,
            &patch_w,
            hidden,
            Some(&patch_b),
            &mut x,
        )?;
        for b in 0..batch {
            let start = b * num_patches * hidden;
            add_in_place(&mut x[start..start + num_patches * hidden], &pos_emb)?;
        }

        let mut ws = EncoderWorkspace::new(total_tokens, hidden, intermediate);
        for layer in 0..self.config.num_vision_layers {
            let prefix = format!("vision_model.encoder.layers.{layer}");
            self.run_encoder_layer(&prefix, num_patches, batch, &mut x, &mut ws)?;
        }

        let post_ln_w = self
            .weights
            .tensor_f32("vision_model.post_layernorm.weight", &[hidden])?;
        let post_ln_b = self
            .weights
            .tensor_f32("vision_model.post_layernorm.bias", &[hidden])?;
        layer_norm(
            &x,
            total_tokens,
            hidden,
            &post_ln_w,
            &post_ln_b,
            eps,
            &mut ws.norm_buf,
        )?;

        self.run_vision_map_head(batch, &mut ws)
    }

    pub fn embed_token_ids(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let seq_len = self.config.max_position_embeddings;
        if token_ids.len() != seq_len {
            return Err(VgrepError::Model(format!(
                "token_ids len {} != expected seq_len {seq_len}",
                token_ids.len()
            )));
        }

        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let eps = self.config.layer_norm_eps;
        let vocab_size = self.config.vocab_size;

        let pos_emb = self.weights.tensor_f32(
            "text_model.embeddings.position_embedding.weight",
            &[seq_len, hidden],
        )?;

        let mut x = vec![0.0_f32; seq_len * hidden];
        for (pos, &tok_id) in token_ids.iter().enumerate() {
            let row = self.weights.tensor_f32_row(
                "text_model.embeddings.token_embedding.weight",
                tok_id as usize,
                &[vocab_size, hidden],
            )?;
            let dst = &mut x[pos * hidden..(pos + 1) * hidden];
            let p_slice = &pos_emb[pos * hidden..(pos + 1) * hidden];
            for i in 0..hidden {
                dst[i] = row[i] + p_slice[i];
            }
        }

        let mut ws = EncoderWorkspace::new(seq_len, hidden, intermediate);
        for layer in 0..self.config.num_text_layers {
            let prefix = format!("text_model.encoder.layers.{layer}");
            self.run_encoder_layer(&prefix, seq_len, 1, &mut x, &mut ws)?;
        }

        let final_ln_w = self
            .weights
            .tensor_f32("text_model.final_layer_norm.weight", &[hidden])?;
        let final_ln_b = self
            .weights
            .tensor_f32("text_model.final_layer_norm.bias", &[hidden])?;
        layer_norm(
            &x,
            seq_len,
            hidden,
            &final_ln_w,
            &final_ln_b,
            eps,
            &mut ws.norm_buf,
        )?;

        let last_hidden = &ws.norm_buf[(seq_len - 1) * hidden..seq_len * hidden];
        let head_w = self
            .weights
            .tensor_f32("text_model.head.weight", &[hidden, hidden])?;
        let head_b = self.weights.tensor_f32("text_model.head.bias", &[hidden])?;

        let mut pooled = vec![0.0_f32; hidden];
        linear(
            last_hidden,
            1,
            hidden,
            &head_w,
            hidden,
            Some(&head_b),
            &mut pooled,
        )?;
        l2_normalize(&mut pooled)?;
        Ok(pooled)
    }
}

impl Embedder for Siglip2Embedder {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let token_ids = self.tokenizer.encode(text)?;
        self.embed_token_ids(&token_ids)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<Vec<f32>>> {
        let prompts = expand_siglip2_query_prompts(text);
        prompts.iter().map(|p| self.embed_text(p)).collect()
    }

    fn embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let side = self.config.image_size;
        let img_floats = 3 * side * side;
        if images.len() == 1 {
            let chw = preprocess_decoded_image(&images[0], side)?;
            return self.embed_preprocessed_pixels(&chw, 1);
        }

        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(images.len());
        let chunk_images = images.len().div_ceil(workers);
        let mut batch_pixels = vec![0.0_f32; images.len() * img_floats];

        let results: Vec<Result<()>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for (img_chunk, out_chunk) in images
                .chunks(chunk_images)
                .zip(batch_pixels.chunks_mut(chunk_images * img_floats))
            {
                handles.push(scope.spawn(move || -> Result<()> {
                    for (img, dst) in img_chunk.iter().zip(out_chunk.chunks_exact_mut(img_floats)) {
                        let chw = preprocess_decoded_image(img, side)?;
                        dst.copy_from_slice(&chw);
                    }
                    Ok(())
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| VgrepError::Model("image preprocess worker panicked".into()))?
                })
                .collect()
        });

        for res in results {
            res?;
        }
        self.embed_preprocessed_pixels(&batch_pixels, images.len())
    }

    fn score(&self, query: &[f32], image: &[f32]) -> f32 {
        sigmoid_score(query, image, self.logit_scale_exp, self.logit_bias)
    }

    fn score_image_to_image(&self, query_image: &[f32], candidate_image: &[f32]) -> f32 {
        cosine_similarity(query_image, candidate_image)
    }
}

fn expand_siglip2_query_prompts(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return vec![String::new()];
    }
    let lower = trimmed.to_lowercase();
    let word_count = lower.split_whitespace().count();
    let already_templated = lower.starts_with("a photo of ")
        || lower.starts_with("this is a photo of ")
        || lower.starts_with("an image of ")
        || lower.starts_with("a picture of ")
        || lower.starts_with("a screenshot of ");

    if word_count <= 3 && !already_templated {
        vec![
            lower.clone(),
            format!("this is a photo of {lower}."),
            format!("a photo of {lower}"),
        ]
    } else {
        vec![lower]
    }
}

pub fn preprocess_decoded_image(img: &DecodedImage, target_side: usize) -> Result<Vec<f32>> {
    if img.width == 0 || img.height == 0 || target_side == 0 {
        return Err(VgrepError::Image {
            path: None,
            message: "image dimensions must be positive".into(),
        });
    }
    let src_w = img.width as usize;
    let src_h = img.height as usize;
    let expected_len = src_w
        .checked_mul(src_h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| VgrepError::Image {
            path: None,
            message: "image dimensions overflow".into(),
        })?;
    if img.rgb.len() != expected_len {
        return Err(VgrepError::Image {
            path: None,
            message: format!(
                "rgb buffer len {} != expected {expected_len}",
                img.rgb.len()
            ),
        });
    }

    let resized_rgb = if src_w == target_side && src_h == target_side {
        img.rgb.iter().map(|&v| f32::from(v)).collect::<Vec<f32>>()
    } else {
        resize_bilinear_pil(&img.rgb, src_w, src_h, target_side, target_side)
    };

    let plane_size = target_side * target_side;
    let mut chw = vec![0.0_f32; 3 * plane_size];
    let inv_127_5 = 1.0_f32 / 127.5_f32;
    for (idx, rgb) in resized_rgb.chunks_exact(3).enumerate() {
        chw[idx] = rgb[0] * inv_127_5 - 1.0;
        chw[plane_size + idx] = rgb[1] * inv_127_5 - 1.0;
        chw[2 * plane_size + idx] = rgb[2] * inv_127_5 - 1.0;
    }
    Ok(chw)
}

#[derive(Debug)]
struct BilinearContrib {
    start: usize,
    weights: Vec<f32>,
}

fn build_bilinear_contribs(src_len: usize, dst_len: usize) -> Vec<BilinearContrib> {
    let scale = src_len as f64 / dst_len as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;

    let mut contribs = Vec::with_capacity(dst_len);
    for dst_idx in 0..dst_len {
        let center = (dst_idx as f64 + 0.5) * scale;
        let xmin_f = (center - support + 0.5).floor();
        let xmax_f = (center + support + 0.5).floor();
        let start = (xmin_f.max(0.0) as usize).min(src_len - 1);
        let end = (xmax_f.max(0.0) as usize).min(src_len);

        let mut weights = Vec::with_capacity(end.saturating_sub(start).max(1));
        let mut sum = 0.0_f64;
        for src_idx in start..end {
            let dist = ((src_idx as f64 + 0.5) - center) / filter_scale;
            let w = (1.0 - dist.abs()).max(0.0);
            weights.push(w);
            sum += w;
        }
        if weights.is_empty() || sum <= 0.0 {
            contribs.push(BilinearContrib {
                start: (center.floor().max(0.0) as usize).min(src_len - 1),
                weights: vec![1.0],
            });
        } else {
            let inv_sum = sum.recip();
            let norm_weights = weights.into_iter().map(|w| (w * inv_sum) as f32).collect();
            contribs.push(BilinearContrib {
                start,
                weights: norm_weights,
            });
        }
    }
    contribs
}

fn resize_bilinear_pil(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let h_contribs = build_bilinear_contribs(src_w, dst_w);
    let v_contribs = build_bilinear_contribs(src_h, dst_h);

    let mut horiz = vec![0.0_f32; src_h * dst_w * 3];
    for y in 0..src_h {
        let src_row = &src[y * src_w * 3..(y + 1) * src_w * 3];
        let dst_row = &mut horiz[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (x, contrib) in h_contribs.iter().enumerate() {
            let mut acc = [0.0_f32; 3];
            for (k, &w) in contrib.weights.iter().enumerate() {
                let s = (contrib.start + k) * 3;
                acc[0] += f32::from(src_row[s]) * w;
                acc[1] += f32::from(src_row[s + 1]) * w;
                acc[2] += f32::from(src_row[s + 2]) * w;
            }
            let d = x * 3;
            dst_row[d] = acc[0].round().clamp(0.0, 255.0);
            dst_row[d + 1] = acc[1].round().clamp(0.0, 255.0);
            dst_row[d + 2] = acc[2].round().clamp(0.0, 255.0);
        }
    }

    let mut out = vec![0.0_f32; dst_h * dst_w * 3];
    let row_stride = dst_w * 3;
    for (y, contrib) in v_contribs.iter().enumerate() {
        let dst_row = &mut out[y * row_stride..(y + 1) * row_stride];
        for (k, &w) in contrib.weights.iter().enumerate() {
            let src_row =
                &horiz[(contrib.start + k) * row_stride..(contrib.start + k + 1) * row_stride];
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d += s * w;
            }
        }
        for d in dst_row.iter_mut() {
            *d = d.round().clamp(0.0, 255.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::{ensure_model_files, model_ready, vgrep_home};

    fn micro_config() -> Siglip2Config {
        Siglip2Config {
            image_size: 8,
            patch_size: 4,
            hidden_size: 4,
            intermediate_size: 8,
            num_heads: 2,
            num_vision_layers: 1,
            num_text_layers: 1,
            max_position_embeddings: 4,
            vocab_size: 8,
            layer_norm_eps: 1e-6,
        }
    }

    fn micro_tokenizer() -> Tokenizer {
        let json = r#"{
            "added_tokens": [
                {"id": 0, "content": "<pad>"},
                {"id": 1, "content": "<eos>"},
                {"id": 2, "content": "<unk>"}
            ],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "padding": {"strategy": {"Fixed": 4}, "pad_id": 0},
            "post_processor": {"special_tokens": {"<eos>": {"ids": [1]}}},
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": false,
                "fuse_unk": true,
                "vocab": {"<pad>": 0, "<eos>": 1, "<unk>": 2, "▁": 3, "a": 4, "b": 5, "c": 6, "d": 7},
                "merges": []
            }
        }"#;
        Tokenizer::from_json_str(json).unwrap()
    }

    fn push_tensor(
        meta: &mut Vec<String>,
        payload: &mut Vec<u8>,
        name: &str,
        shape: &[usize],
        seed: u32,
    ) {
        let count: usize = shape.iter().product();
        let begin = payload.len();
        for i in 0..count {
            let v = (((i as u32).wrapping_mul(1_664_525).wrapping_add(seed) % 200) as f32 - 100.0)
                * 0.01;
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let shape_str = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        meta.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{shape_str}],"data_offsets":[{begin},{end}]}}"#
        ));
    }

    fn push_encoder_layer_tensors(
        meta: &mut Vec<String>,
        payload: &mut Vec<u8>,
        pre: &str,
        h: usize,
        inter: usize,
        base_seed: u32,
    ) {
        let items: [(&str, &[usize], u32); 16] = [
            ("layer_norm1.weight", &[h], 0),
            ("layer_norm1.bias", &[h], 1),
            ("self_attn.q_proj.weight", &[h, h], 2),
            ("self_attn.q_proj.bias", &[h], 3),
            ("self_attn.k_proj.weight", &[h, h], 4),
            ("self_attn.k_proj.bias", &[h], 5),
            ("self_attn.v_proj.weight", &[h, h], 6),
            ("self_attn.v_proj.bias", &[h], 7),
            ("self_attn.out_proj.weight", &[h, h], 8),
            ("self_attn.out_proj.bias", &[h], 9),
            ("layer_norm2.weight", &[h], 10),
            ("layer_norm2.bias", &[h], 11),
            ("mlp.fc1.weight", &[inter, h], 12),
            ("mlp.fc1.bias", &[inter], 13),
            ("mlp.fc2.weight", &[h, inter], 14),
            ("mlp.fc2.bias", &[h], 15),
        ];
        for (suffix, shape, offset) in items {
            push_tensor(
                meta,
                payload,
                &format!("{pre}.{suffix}"),
                shape,
                base_seed + offset,
            );
        }
    }

    fn push_vision_tensors(meta: &mut Vec<String>, payload: &mut Vec<u8>, cfg: Siglip2Config) {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let p = cfg.patch_size;
        let num_patches = cfg.num_patches();
        push_tensor(
            meta,
            payload,
            "vision_model.embeddings.patch_embedding.weight",
            &[h, 3, p, p],
            10,
        );
        push_tensor(
            meta,
            payload,
            "vision_model.embeddings.patch_embedding.bias",
            &[h],
            11,
        );
        push_tensor(
            meta,
            payload,
            "vision_model.embeddings.position_embedding.weight",
            &[num_patches, h],
            12,
        );
        for l in 0..cfg.num_vision_layers {
            push_encoder_layer_tensors(
                meta,
                payload,
                &format!("vision_model.encoder.layers.{l}"),
                h,
                inter,
                20,
            );
        }
        let head_items: [(&str, &[usize], u32); 13] = [
            ("vision_model.post_layernorm.weight", &[h], 40),
            ("vision_model.post_layernorm.bias", &[h], 41),
            ("vision_model.head.probe", &[1, 1, h], 42),
            (
                "vision_model.head.attention.in_proj_weight",
                &[3 * h, h],
                43,
            ),
            ("vision_model.head.attention.in_proj_bias", &[3 * h], 44),
            ("vision_model.head.attention.out_proj.weight", &[h, h], 45),
            ("vision_model.head.attention.out_proj.bias", &[h], 46),
            ("vision_model.head.layernorm.weight", &[h], 47),
            ("vision_model.head.layernorm.bias", &[h], 48),
            ("vision_model.head.mlp.fc1.weight", &[inter, h], 49),
            ("vision_model.head.mlp.fc1.bias", &[inter], 50),
            ("vision_model.head.mlp.fc2.weight", &[h, inter], 51),
            ("vision_model.head.mlp.fc2.bias", &[h], 52),
        ];
        for (name, shape, seed) in head_items {
            push_tensor(meta, payload, name, shape, seed);
        }
    }

    fn push_text_tensors(meta: &mut Vec<String>, payload: &mut Vec<u8>, cfg: Siglip2Config) {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        push_tensor(
            meta,
            payload,
            "text_model.embeddings.token_embedding.weight",
            &[cfg.vocab_size, h],
            60,
        );
        push_tensor(
            meta,
            payload,
            "text_model.embeddings.position_embedding.weight",
            &[cfg.max_position_embeddings, h],
            61,
        );
        for l in 0..cfg.num_text_layers {
            push_encoder_layer_tensors(
                meta,
                payload,
                &format!("text_model.encoder.layers.{l}"),
                h,
                inter,
                70,
            );
        }
        let head_items: [(&str, &[usize], u32); 4] = [
            ("text_model.final_layer_norm.weight", &[h], 90),
            ("text_model.final_layer_norm.bias", &[h], 91),
            ("text_model.head.weight", &[h, h], 92),
            ("text_model.head.bias", &[h], 93),
        ];
        for (name, shape, seed) in head_items {
            push_tensor(meta, payload, name, shape, seed);
        }
    }

    fn build_micro_safetensors(cfg: Siglip2Config) -> SafeTensors {
        let mut meta = Vec::new();
        let mut payload = Vec::new();

        push_tensor(&mut meta, &mut payload, "logit_scale", &[1], 1);
        push_tensor(&mut meta, &mut payload, "logit_bias", &[1], 2);
        push_vision_tensors(&mut meta, &mut payload, cfg);
        push_text_tensors(&mut meta, &mut payload, cfg);

        let header = format!("{{{}}}", meta.join(","));
        let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&payload);
        SafeTensors::from_bytes(bytes).unwrap()
    }

    #[test]
    fn micro_checkpoint_runs_text_vision_and_calibrated_score_offline() {
        let cfg = micro_config();
        let weights = build_micro_safetensors(cfg);
        let tokenizer = micro_tokenizer();
        let embedder = Siglip2Embedder::from_parts(weights, tokenizer, cfg).unwrap();

        let text_emb = embedder.embed_text("a b").unwrap();
        assert_eq!(text_emb.len(), 4);
        let text_norm: f32 = text_emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((text_norm - 1.0).abs() < 1e-5);

        let img_a = DecodedImage::new(12, 6, vec![200; 12 * 6 * 3]).unwrap();
        let img_b = DecodedImage::new(8, 8, vec![40; 8 * 8 * 3]).unwrap();
        let img_embs = embedder.embed_images(&[img_a, img_b]).unwrap();
        assert_eq!(img_embs.len(), 2);
        for emb in &img_embs {
            let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }

        let prob = embedder.score(&text_emb, &img_embs[0]);
        assert!(prob > 0.0 && prob < 1.0);
        let sim = embedder.score_image_to_image(&img_embs[0], &img_embs[0]);
        assert!((sim - 1.0).abs() < 1e-5);
    }

    #[test]
    #[ignore = "requires downloaded SigLIP 2 weights in VGREP_HOME"]
    fn real_siglip2_model_loads_and_scores_cached_weights() {
        let paths = ensure_model_files(None).unwrap_or_else(|_| {
            let dir = vgrep_home().unwrap().join(crate::fetch::MODEL_SUBDIR);
            assert!(
                model_ready(&dir),
                "cached model not found in {}",
                dir.display()
            );
            ModelPaths::from_dir(dir)
        });
        let embedder = Siglip2Embedder::load(&paths).unwrap();
        assert_eq!(embedder.model_info().embedding_dim, 768);
        assert_eq!(embedder.model_info().image_size, 224);

        let text_emb = embedder.embed_text("a solid red square").unwrap();
        assert_eq!(text_emb.len(), 768);

        let red = DecodedImage::new(64, 64, [255_u8, 0, 0].repeat(64 * 64)).unwrap();
        let blue = DecodedImage::new(64, 64, [0_u8, 0, 255].repeat(64 * 64)).unwrap();
        let img_embs = embedder.embed_images(&[red, blue]).unwrap();
        assert_eq!(img_embs.len(), 2);

        let s_red = embedder.score(&text_emb, &img_embs[0]);
        let s_blue = embedder.score(&text_emb, &img_embs[1]);
        assert!(
            s_red > s_blue,
            "expected red score {s_red} > blue score {s_blue}"
        );
    }

    #[test]
    fn expands_short_queries_with_lowercase_photo_templates() {
        assert_eq!(
            expand_siglip2_query_prompts("  Cat "),
            vec![
                "cat".to_owned(),
                "this is a photo of cat.".to_owned(),
                "a photo of cat".to_owned()
            ]
        );
        assert_eq!(
            expand_siglip2_query_prompts("A Photo Of a dog"),
            vec!["a photo of a dog".to_owned()]
        );
        assert_eq!(
            expand_siglip2_query_prompts("A Dog Running On The Beach"),
            vec!["a dog running on the beach".to_owned()]
        );
        assert_eq!(expand_siglip2_query_prompts("   "), vec![String::new()]);
    }
}
