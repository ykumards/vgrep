use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::Deserialize;

use crate::PREPROCESS_VERSION;
use crate::embedder::{Embedder, cosine_similarity, l2_normalize};
use crate::error::{Result, VgrepError};
use crate::fetch::{ModelPaths, TINYCLIP_REPO, TINYCLIP_SHORT_REV};
use crate::image_io::resize_rgb;
use crate::kernels::{
    AttentionInputs, AttentionScratch, add_in_place, gelu_erf_in_place, layer_norm, linear,
    multihead_attention,
};
use crate::safetensors::SafeTensors;
use crate::types::{DecodedImage, ModelInfo};

const DEFAULT_CLIP_THRESHOLD: f32 = 0.25;
const CLIP_HEAD_DIM: usize = 64;
const CLIP_LAYER_NORM_EPS: f64 = 1e-5;
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

#[derive(Deserialize)]
struct RawClipTokenizer {
    model: RawClipModel,
    #[serde(default)]
    added_tokens: Vec<RawClipAddedToken>,
}

#[derive(Deserialize)]
struct RawClipModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<RawClipMerge>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawClipMerge {
    Pair(String, String),
    Line(String),
}

#[derive(Deserialize)]
struct RawClipAddedToken {
    id: u32,
    content: String,
}

pub struct ClipTokenizer {
    vocab: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    sot_id: u32,
    eot_id: u32,
}

impl fmt::Debug for ClipTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClipTokenizer")
            .field("vocab_len", &self.vocab.len())
            .field("merges_len", &self.bpe_ranks.len())
            .field("sot_id", &self.sot_id)
            .field("eot_id", &self.eot_id)
            .finish_non_exhaustive()
    }
}

impl ClipTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| VgrepError::io(path, e))?;
        let reader = BufReader::new(file);
        let raw: RawClipTokenizer = serde_json::from_reader(reader)
            .map_err(|e| VgrepError::Model(format!("failed to parse {}: {e}", path.display())))?;
        Self::from_raw(raw)
    }

    #[cfg(test)]
    pub(crate) fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawClipTokenizer = serde_json::from_str(json)
            .map_err(|e| VgrepError::Model(format!("invalid CLIP tokenizer JSON: {e}")))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawClipTokenizer) -> Result<Self> {
        let mut vocab = raw.model.vocab;
        let mut sot_id = vocab.get("<|startoftext|>").copied();
        let mut eot_id = vocab.get("<|endoftext|>").copied();
        for tok in raw.added_tokens {
            if tok.content == "<|startoftext|>" {
                sot_id = Some(tok.id);
            } else if tok.content == "<|endoftext|>" {
                eot_id = Some(tok.id);
            }
            vocab.entry(tok.content).or_insert(tok.id);
        }
        let sot_id = sot_id.unwrap_or(49406);
        let eot_id = eot_id.unwrap_or(49407);

        let mut bpe_ranks = HashMap::with_capacity(raw.model.merges.len());
        for (rank, merge) in raw.model.merges.into_iter().enumerate() {
            let (left, right) = match merge {
                RawClipMerge::Pair(l, r) => (l, r),
                RawClipMerge::Line(line) => {
                    let Some((l, r)) = line.split_once(' ') else {
                        return Err(VgrepError::Model(format!(
                            "invalid CLIP merge entry: {line}"
                        )));
                    };
                    (l.to_owned(), r.to_owned())
                }
            };
            bpe_ranks.entry((left, right)).or_insert(rank);
        }

        Ok(Self {
            vocab,
            bpe_ranks,
            byte_encoder: build_gpt2_byte_encoder(),
            sot_id,
            eot_id,
        })
    }

    #[must_use]
    pub fn encode(&self, text: &str, max_length: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(max_length.min(77));
        ids.push(self.sot_id);
        let limit = max_length.saturating_sub(1);

        let cleaned = collapse_whitespace_lowercase(text);
        for word in split_clip_words(&cleaned) {
            let mut encoded = String::with_capacity(word.len() + 4);
            for &b in word.as_bytes() {
                encoded.push(self.byte_encoder[usize::from(b)]);
            }
            for piece in self.bpe(&encoded) {
                if ids.len() >= limit {
                    break;
                }
                if let Some(&id) = self.vocab.get(&piece) {
                    ids.push(id);
                }
            }
            if ids.len() >= limit {
                break;
            }
        }
        ids.truncate(limit);
        ids.push(self.eot_id);
        ids
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = Vec::with_capacity(chars.len());
        for (idx, ch) in chars.iter().enumerate() {
            if idx + 1 == chars.len() {
                word.push(format!("{ch}</w>"));
            } else {
                word.push(ch.to_string());
            }
        }

        while word.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for pair in word.windows(2) {
                if let Some(&rank) = self.bpe_ranks.get(&(pair[0].clone(), pair[1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((pair[0].clone(), pair[1].clone()));
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    next.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    next.push(word[i].clone());
                    i += 1;
                }
            }
            word = next;
        }
        word
    }
}

fn build_gpt2_byte_encoder() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut mapped = [false; 256];
    for b in 33_u8..=126 {
        table[usize::from(b)] = char::from(b);
        mapped[usize::from(b)] = true;
    }
    for b in 161_u8..=172 {
        table[usize::from(b)] = char::from(b);
        mapped[usize::from(b)] = true;
    }
    for b in 174_u8..=255 {
        table[usize::from(b)] = char::from(b);
        mapped[usize::from(b)] = true;
    }
    let mut next_cp = 256_u32;
    for b in 0..256 {
        if !mapped[b] {
            if let Some(ch) = char::from_u32(next_cp) {
                table[b] = ch;
            }
            next_cp += 1;
        }
    }
    table
}

fn collapse_whitespace_lowercase(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn split_clip_words(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let rest = &text[pos..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            pos += ch.len_utf8();
            continue;
        }
        if let Some(contraction) = match_contraction(rest) {
            out.push(contraction);
            pos += contraction.len();
            continue;
        }
        if ch.is_alphabetic() {
            let mut end = ch.len_utf8();
            for next in rest[end..].chars() {
                if next.is_alphabetic() {
                    end += next.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&rest[..end]);
            pos += end;
            continue;
        }
        if ch.is_numeric() {
            let len = ch.len_utf8();
            out.push(&rest[..len]);
            pos += len;
            continue;
        }
        let mut end = ch.len_utf8();
        for next in rest[end..].chars() {
            if !next.is_whitespace() && !next.is_alphabetic() && !next.is_numeric() {
                end += next.len_utf8();
            } else {
                break;
            }
        }
        out.push(&rest[..end]);
        pos += end;
    }
    out
}

fn match_contraction(rest: &str) -> Option<&str> {
    for suffix in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
        if rest.starts_with(suffix) {
            return Some(&rest[..suffix.len()]);
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct TowerShape {
    width: usize,
    heads: usize,
    mlp: usize,
    layers: usize,
}

struct TowerBuffers {
    normed: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    mixed: Vec<f32>,
    hidden: Vec<f32>,
    attn_scratch: AttentionScratch,
}

impl TowerBuffers {
    fn new(rows: usize, tower: TowerShape) -> Self {
        let size = rows * tower.width;
        Self {
            normed: vec![0.0_f32; size],
            query: vec![0.0_f32; size],
            key: vec![0.0_f32; size],
            value: vec![0.0_f32; size],
            mixed: vec![0.0_f32; size],
            hidden: vec![0.0_f32; rows * tower.mlp],
            attn_scratch: AttentionScratch::default(),
        }
    }
}

pub struct ClipEmbedder {
    info: ModelInfo,
    weights: SafeTensors,
    tokenizer: ClipTokenizer,
    vision: TowerShape,
    text: TowerShape,
    patch_size: usize,
    grid_size: usize,
    image_size: usize,
    vocab_size: usize,
    context_len: usize,
    projection_dim: usize,
}

impl fmt::Debug for ClipEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClipEmbedder")
            .field("info", &self.info)
            .field("vision", &self.vision)
            .field("text", &self.text)
            .finish_non_exhaustive()
    }
}

impl ClipEmbedder {
    pub fn load(paths: &ModelPaths) -> Result<Self> {
        let weights = SafeTensors::open(&paths.weights)?;
        let tokenizer = ClipTokenizer::load(&paths.tokenizer)?;
        Self::from_parts(weights, tokenizer)
    }

    fn from_parts(weights: SafeTensors, tokenizer: ClipTokenizer) -> Result<Self> {
        let patch_shape = weights.shape("vision_model.embeddings.patch_embedding.weight")?;
        if patch_shape.len() != 4 || patch_shape[1] != 3 || patch_shape[2] != patch_shape[3] {
            return Err(VgrepError::Model("unsupported CLIP patch embedding".into()));
        }
        let vision_width = patch_shape[0];
        let patch_size = patch_shape[2];
        let pos_shape = weights.shape("vision_model.embeddings.position_embedding.weight")?;
        if pos_shape.len() != 2 || pos_shape[0] < 2 {
            return Err(VgrepError::Model(
                "invalid CLIP vision position embedding".into(),
            ));
        }
        let patches = pos_shape[0] - 1;
        let grid_size = (patches as f64).sqrt().round() as usize;
        if grid_size * grid_size != patches {
            return Err(VgrepError::Model(
                "CLIP vision position embedding is not a square grid".into(),
            ));
        }
        let image_size = grid_size * patch_size;

        let tok_shape = weights.shape("text_model.embeddings.token_embedding.weight")?;
        if tok_shape.len() != 2 {
            return Err(VgrepError::Model("invalid CLIP token embedding".into()));
        }
        let vocab_size = tok_shape[0];
        let text_width = tok_shape[1];
        let ctx_shape = weights.shape("text_model.embeddings.position_embedding.weight")?;
        if ctx_shape.len() != 2 {
            return Err(VgrepError::Model(
                "invalid CLIP text position embedding".into(),
            ));
        }
        let context_len = ctx_shape[0];
        let proj_shape = weights.shape("visual_projection.weight")?;
        if proj_shape.len() != 2 {
            return Err(VgrepError::Model("invalid CLIP visual projection".into()));
        }
        let projection_dim = proj_shape[0];

        let vision = inspect_tower(&weights, "vision_model.", vision_width)?;
        let text = inspect_tower(&weights, "text_model.", text_width)?;

        let info = ModelInfo {
            id: format!("{TINYCLIP_REPO}@{TINYCLIP_SHORT_REV} preprocess={PREPROCESS_VERSION}"),
            embedding_dim: projection_dim,
            image_size: u32::try_from(image_size)
                .map_err(|_| VgrepError::Model("image_size overflows u32".into()))?,
            default_threshold: DEFAULT_CLIP_THRESHOLD,
        };

        Ok(Self {
            info,
            weights,
            tokenizer,
            vision,
            text,
            patch_size,
            grid_size,
            image_size,
            vocab_size,
            context_len,
            projection_dim,
        })
    }

    fn run_tower(
        &self,
        prefix: &str,
        tower: TowerShape,
        state: &mut [f32],
        sequences: usize,
        tokens: usize,
        causal: bool,
    ) -> Result<()> {
        let rows = sequences * tokens;
        let mut buffers = TowerBuffers::new(rows, tower);
        let causal_mask = if causal {
            let mut mask = vec![0.0_f32; tokens * tokens];
            for row in 0..tokens {
                for col in (row + 1)..tokens {
                    mask[row * tokens + col] = -1e9_f32;
                }
            }
            Some(mask)
        } else {
            None
        };

        for layer_idx in 0..tower.layers {
            let layer_prefix = format!("{prefix}encoder.layers.{layer_idx}.");
            self.run_tower_layer(
                &layer_prefix,
                tower,
                state,
                sequences,
                tokens,
                causal_mask.as_deref(),
                &mut buffers,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_tower_layer(
        &self,
        layer_prefix: &str,
        tower: TowerShape,
        state: &mut [f32],
        sequences: usize,
        tokens: usize,
        mask: Option<&[f32]>,
        buf: &mut TowerBuffers,
    ) -> Result<()> {
        let width = tower.width;
        let rows = sequences * tokens;

        let n1_w = self
            .weights
            .tensor_f32(&format!("{layer_prefix}layer_norm1.weight"), &[width])?;
        let n1_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}layer_norm1.bias"), &[width])?;
        layer_norm(
            state,
            rows,
            width,
            &n1_w,
            &n1_b,
            CLIP_LAYER_NORM_EPS,
            &mut buf.normed,
        )?;

        self.project_qkv(layer_prefix, rows, width, buf)?;

        for seq in 0..sequences {
            let offset = seq * tokens * width;
            let seq_len = tokens * width;
            multihead_attention(
                &AttentionInputs {
                    query: &buf.query[offset..offset + seq_len],
                    key: &buf.key[offset..offset + seq_len],
                    value: &buf.value[offset..offset + seq_len],
                    q_len: tokens,
                    kv_len: tokens,
                    num_heads: tower.heads,
                    head_dim: CLIP_HEAD_DIM,
                    additive_mask: mask,
                },
                &mut buf.mixed[offset..offset + seq_len],
                &mut buf.attn_scratch,
            )?;
        }

        let out_w = self.weights.tensor_f32(
            &format!("{layer_prefix}self_attn.out_proj.weight"),
            &[width, width],
        )?;
        let out_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}self_attn.out_proj.bias"), &[width])?;
        linear(
            &buf.mixed,
            rows,
            width,
            &out_w,
            width,
            Some(&out_b),
            &mut buf.normed,
        )?;
        add_in_place(state, &buf.normed)?;
        self.run_layer_mlp(layer_prefix, tower, state, rows, buf)
    }

    fn project_qkv(
        &self,
        layer_prefix: &str,
        rows: usize,
        width: usize,
        buf: &mut TowerBuffers,
    ) -> Result<()> {
        let q_w = self.weights.tensor_f32(
            &format!("{layer_prefix}self_attn.q_proj.weight"),
            &[width, width],
        )?;
        let q_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}self_attn.q_proj.bias"), &[width])?;
        let k_w = self.weights.tensor_f32(
            &format!("{layer_prefix}self_attn.k_proj.weight"),
            &[width, width],
        )?;
        let k_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}self_attn.k_proj.bias"), &[width])?;
        let v_w = self.weights.tensor_f32(
            &format!("{layer_prefix}self_attn.v_proj.weight"),
            &[width, width],
        )?;
        let v_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}self_attn.v_proj.bias"), &[width])?;

        linear(
            &buf.normed,
            rows,
            width,
            &q_w,
            width,
            Some(&q_b),
            &mut buf.query,
        )?;
        linear(
            &buf.normed,
            rows,
            width,
            &k_w,
            width,
            Some(&k_b),
            &mut buf.key,
        )?;
        linear(
            &buf.normed,
            rows,
            width,
            &v_w,
            width,
            Some(&v_b),
            &mut buf.value,
        )
    }

    fn run_layer_mlp(
        &self,
        layer_prefix: &str,
        tower: TowerShape,
        state: &mut [f32],
        rows: usize,
        buf: &mut TowerBuffers,
    ) -> Result<()> {
        let width = tower.width;
        let n2_w = self
            .weights
            .tensor_f32(&format!("{layer_prefix}layer_norm2.weight"), &[width])?;
        let n2_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}layer_norm2.bias"), &[width])?;
        layer_norm(
            state,
            rows,
            width,
            &n2_w,
            &n2_b,
            CLIP_LAYER_NORM_EPS,
            &mut buf.normed,
        )?;

        let fc1_w = self.weights.tensor_f32(
            &format!("{layer_prefix}mlp.fc1.weight"),
            &[tower.mlp, width],
        )?;
        let fc1_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}mlp.fc1.bias"), &[tower.mlp])?;
        linear(
            &buf.normed,
            rows,
            width,
            &fc1_w,
            tower.mlp,
            Some(&fc1_b),
            &mut buf.hidden,
        )?;
        gelu_erf_in_place(&mut buf.hidden);

        let fc2_w = self.weights.tensor_f32(
            &format!("{layer_prefix}mlp.fc2.weight"),
            &[width, tower.mlp],
        )?;
        let fc2_b = self
            .weights
            .tensor_f32(&format!("{layer_prefix}mlp.fc2.bias"), &[width])?;
        linear(
            &buf.hidden,
            rows,
            tower.mlp,
            &fc2_w,
            width,
            Some(&fc2_b),
            &mut buf.normed,
        )?;
        add_in_place(state, &buf.normed)
    }

    fn gather_patch_columns(&self, pixels: &[f32], batch: usize) -> Vec<f32> {
        let grid = self.grid_size;
        let patch = self.patch_size;
        let side = self.image_size;
        let patches = grid * grid;
        let depth = 3 * patch * patch;
        let mut columns = vec![0.0_f32; batch * patches * depth];
        for img_idx in 0..batch {
            for gy in 0..grid {
                for gx in 0..grid {
                    let dst_base = (img_idx * patches + gy * grid + gx) * depth;
                    for ch in 0..3 {
                        for py in 0..patch {
                            let src_base =
                                ((img_idx * 3 + ch) * side + gy * patch + py) * side + gx * patch;
                            let dst_off = dst_base + (ch * patch + py) * patch;
                            columns[dst_off..dst_off + patch]
                                .copy_from_slice(&pixels[src_base..src_base + patch]);
                        }
                    }
                }
            }
        }
        columns
    }

    fn build_vision_tokens(&self, embedded: &[f32], batch: usize) -> Result<Vec<f32>> {
        let width = self.vision.width;
        let patches = self.grid_size * self.grid_size;
        let tokens = patches + 1;
        let class_emb = self
            .weights
            .tensor_f32("vision_model.embeddings.class_embedding", &[width])?;
        let pos_emb = self.weights.tensor_f32(
            "vision_model.embeddings.position_embedding.weight",
            &[tokens, width],
        )?;
        let mut state = vec![0.0_f32; batch * tokens * width];
        for img_idx in 0..batch {
            let seq = &mut state[img_idx * tokens * width..(img_idx + 1) * tokens * width];
            for i in 0..width {
                seq[i] = class_emb[i] + pos_emb[i];
            }
            for tok in 1..tokens {
                let src = &embedded[(img_idx * patches + tok - 1) * width..][..width];
                let dst = &mut seq[tok * width..(tok + 1) * width];
                let pos = &pos_emb[tok * width..(tok + 1) * width];
                for i in 0..width {
                    dst[i] = src[i] + pos[i];
                }
            }
        }
        Ok(state)
    }

    fn encode_batch_pixels(&self, pixels: &[f32], batch: usize) -> Result<Vec<Vec<f32>>> {
        let width = self.vision.width;
        let patch = self.patch_size;
        let patches = self.grid_size * self.grid_size;
        let tokens = patches + 1;
        let depth = 3 * patch * patch;
        let columns = self.gather_patch_columns(pixels, batch);

        let patch_w = self.weights.tensor_f32(
            "vision_model.embeddings.patch_embedding.weight",
            &[width, 3, patch, patch],
        )?;
        let mut embedded = vec![0.0_f32; batch * patches * width];
        linear(
            &columns,
            batch * patches,
            depth,
            &patch_w,
            width,
            None,
            &mut embedded,
        )?;

        let state = self.build_vision_tokens(&embedded, batch)?;

        let pre_w = self
            .weights
            .tensor_f32("vision_model.pre_layrnorm.weight", &[width])?;
        let pre_b = self
            .weights
            .tensor_f32("vision_model.pre_layrnorm.bias", &[width])?;
        let mut pre_out = vec![0.0_f32; batch * tokens * width];
        layer_norm(
            &state,
            batch * tokens,
            width,
            &pre_w,
            &pre_b,
            CLIP_LAYER_NORM_EPS,
            &mut pre_out,
        )?;
        self.run_tower(
            "vision_model.",
            self.vision,
            &mut pre_out,
            batch,
            tokens,
            false,
        )?;

        let post_w = self
            .weights
            .tensor_f32("vision_model.post_layernorm.weight", &[width])?;
        let post_b = self
            .weights
            .tensor_f32("vision_model.post_layernorm.bias", &[width])?;
        let mut pooled = vec![0.0_f32; batch * width];
        for img_idx in 0..batch {
            let cls = &pre_out[img_idx * tokens * width..img_idx * tokens * width + width];
            layer_norm(
                cls,
                1,
                width,
                &post_w,
                &post_b,
                CLIP_LAYER_NORM_EPS,
                &mut pooled[img_idx * width..(img_idx + 1) * width],
            )?;
        }

        let proj_w = self
            .weights
            .tensor_f32("visual_projection.weight", &[self.projection_dim, width])?;
        let mut projected = vec![0.0_f32; batch * self.projection_dim];
        linear(
            &pooled,
            batch,
            width,
            &proj_w,
            self.projection_dim,
            None,
            &mut projected,
        )?;

        let mut results = Vec::with_capacity(batch);
        for chunk in projected.chunks_exact(self.projection_dim) {
            let mut vec = chunk.to_vec();
            l2_normalize(&mut vec)?;
            results.push(vec);
        }
        Ok(results)
    }

    fn encode_token_ids(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let count = tokens.len();
        if count < 2 || count > self.context_len {
            return Err(VgrepError::Model(format!(
                "CLIP token sequence length {count} out of range 2..={}",
                self.context_len
            )));
        }
        let width = self.text.width;
        let pos_emb = self.weights.tensor_f32(
            "text_model.embeddings.position_embedding.weight",
            &[self.context_len, width],
        )?;
        let mut state = vec![0.0_f32; count * width];
        for (pos, &tok_id) in tokens.iter().enumerate() {
            let tok_idx = usize::try_from(tok_id)
                .map_err(|_| VgrepError::Model("CLIP token id overflow".into()))?;
            if tok_idx >= self.vocab_size {
                return Err(VgrepError::Model(format!(
                    "CLIP token id {tok_idx} >= vocab_size {}",
                    self.vocab_size
                )));
            }
            let tok_row = self.weights.tensor_f32_row(
                "text_model.embeddings.token_embedding.weight",
                tok_idx,
                &[self.vocab_size, width],
            )?;
            let dst = &mut state[pos * width..(pos + 1) * width];
            let p_row = &pos_emb[pos * width..(pos + 1) * width];
            for i in 0..width {
                dst[i] = tok_row[i] + p_row[i];
            }
        }

        self.run_tower("text_model.", self.text, &mut state, 1, count, true)?;

        let fn_w = self
            .weights
            .tensor_f32("text_model.final_layer_norm.weight", &[width])?;
        let fn_b = self
            .weights
            .tensor_f32("text_model.final_layer_norm.bias", &[width])?;
        let mut pooled = vec![0.0_f32; width];
        let eot_row = &state[(count - 1) * width..count * width];
        layer_norm(
            eot_row,
            1,
            width,
            &fn_w,
            &fn_b,
            CLIP_LAYER_NORM_EPS,
            &mut pooled,
        )?;

        let proj_w = self
            .weights
            .tensor_f32("text_projection.weight", &[self.projection_dim, width])?;
        let mut out = vec![0.0_f32; self.projection_dim];
        linear(
            &pooled,
            1,
            width,
            &proj_w,
            self.projection_dim,
            None,
            &mut out,
        )?;
        l2_normalize(&mut out)?;
        Ok(out)
    }
}

impl Embedder for ClipEmbedder {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.tokenizer.encode(text, self.context_len);
        self.encode_token_ids(&ids)
    }

    fn embed_query(&self, text: &str) -> Result<Vec<Vec<f32>>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(vec![self.embed_text("")?]);
        }
        let lower = trimmed.to_lowercase();
        let word_count = lower.split_whitespace().count();
        let already_templated = lower.starts_with("a photo of ")
            || lower.starts_with("an image of ")
            || lower.starts_with("a picture of ");
        if word_count <= 3 && !already_templated {
            Ok(vec![
                self.embed_text(&lower)?,
                self.embed_text(&format!("a photo of {lower}"))?,
            ])
        } else {
            Ok(vec![self.embed_text(&lower)?])
        }
    }

    fn embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let side = self.image_size;
        let img_floats = 3 * side * side;
        if images.len() == 1 {
            let chw = preprocess_clip_image(&images[0], side)?;
            return self.encode_batch_pixels(&chw, 1);
        }

        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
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
                        let chw = preprocess_clip_image(img, side)?;
                        dst.copy_from_slice(&chw);
                    }
                    Ok(())
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| VgrepError::Model("CLIP preprocess worker panicked".into()))?
                })
                .collect()
        });
        for res in results {
            res?;
        }
        self.encode_batch_pixels(&batch_pixels, images.len())
    }

    fn score(&self, query: &[f32], image: &[f32]) -> f32 {
        cosine_similarity(query, image)
    }
}

fn inspect_tower(weights: &SafeTensors, prefix: &str, width: usize) -> Result<TowerShape> {
    if width == 0 || !width.is_multiple_of(CLIP_HEAD_DIM) {
        return Err(VgrepError::Model(format!(
            "unsupported CLIP width {width} in {prefix}"
        )));
    }
    let fc1_shape = weights.shape(&format!("{prefix}encoder.layers.0.mlp.fc1.weight"))?;
    if fc1_shape.len() != 2 {
        return Err(VgrepError::Model(format!(
            "invalid CLIP fc1 weight in {prefix}"
        )));
    }
    let mlp = fc1_shape[0];
    let mut layers = 0;
    while weights.contains(&format!(
        "{prefix}encoder.layers.{layers}.layer_norm1.weight"
    )) {
        layers += 1;
    }
    if layers == 0 {
        return Err(VgrepError::Model(format!(
            "no transformer layers found in {prefix}"
        )));
    }
    Ok(TowerShape {
        width,
        heads: width / CLIP_HEAD_DIM,
        mlp,
        layers,
    })
}

fn preprocess_clip_image(image: &DecodedImage, side: usize) -> Result<Vec<f32>> {
    let target = u32::try_from(side)
        .map_err(|_| VgrepError::InvalidInput("CLIP image size overflows u32".into()))?;
    let shortest = u64::from(image.width.min(image.height)).max(1);
    let longest = u64::from(image.width.max(image.height));
    let scaled = ((u64::from(target) * longest) / shortest).min(u64::from(target) * 8);
    let scaled_u32 = u32::try_from(scaled.max(u64::from(target)))
        .map_err(|_| VgrepError::InvalidInput("CLIP resize overflow".into()))?;
    let (new_w, new_h) = if image.width >= image.height {
        (scaled_u32, target)
    } else {
        (target, scaled_u32)
    };
    let fitted = if image.width == new_w && image.height == new_h {
        image.clone()
    } else {
        resize_rgb(image, new_w, new_h)?
    };
    let width = fitted.width as usize;
    let height = fitted.height as usize;
    let top = (height - side) / 2;
    let left = (width - side) / 2;
    let plane_len = side * side;
    let mut out = vec![0.0_f32; 3 * plane_len];
    for ch in 0..3 {
        let scale = 1.0_f32 / (255.0_f32 * CLIP_STD[ch]);
        let shift = CLIP_MEAN[ch] / CLIP_STD[ch];
        let plane = &mut out[ch * plane_len..(ch + 1) * plane_len];
        for y in 0..side {
            let row_start = ((top + y) * width + left) * 3;
            for x in 0..side {
                plane[y * side + x] = f32::from(fitted.rgb[row_start + x * 3 + ch]) * scale - shift;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_tokenizer_splits_lowercases_and_applies_bpe() {
        let json = r#"{
            "added_tokens": [
                {"id": 49406, "content": "<|startoftext|>"},
                {"id": 49407, "content": "<|endoftext|>"}
            ],
            "model": {
                "vocab": {
                    "c": 1,
                    "a": 2,
                    "t</w>": 3,
                    "ca": 4,
                    "cat</w>": 5,
                    "'s</w>": 6
                },
                "merges": [
                    ["c", "a"],
                    ["ca", "t</w>"],
                    ["'", "s</w>"]
                ]
            }
        }"#;
        let tok = ClipTokenizer::from_json_str(json).unwrap();
        assert_eq!(tok.encode("  Cat's  ", 77), vec![49406, 5, 6, 49407]);
        assert_eq!(tok.encode("cat cat cat", 4), vec![49406, 5, 5, 49407]);
    }
}
