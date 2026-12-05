use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::error::{Result, VgrepError};

const DEFAULT_MAX_LENGTH: usize = 64;

#[derive(Deserialize)]
struct RawTokenizer {
    model: RawModel,
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNormalizer>,
    padding: Option<RawPadding>,
    post_processor: Option<RawPostProcessor>,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(rename = "type")]
    model_type: String,
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    fuse_unk: bool,
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<RawMerge>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Pair(String, String),
    Line(String),
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct RawNormalizer {
    #[serde(rename = "type")]
    norm_type: String,
    pattern: Option<RawPattern>,
    content: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawPattern {
    String {
        #[serde(rename = "String")]
        value: String,
    },
    Other(IgnoredAny),
}

#[derive(Deserialize)]
struct RawPadding {
    strategy: Option<RawPaddingStrategy>,
    pad_id: Option<u32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawPaddingStrategy {
    Fixed {
        #[serde(rename = "Fixed")]
        fixed: usize,
    },
    Other(IgnoredAny),
}

#[derive(Deserialize)]
struct RawPostProcessor {
    special_tokens: Option<HashMap<String, RawSpecialToken>>,
}

#[derive(Deserialize)]
struct RawSpecialToken {
    ids: Vec<u32>,
}

struct AddedTokenEntry {
    bytes: Vec<u8>,
    id: u32,
}

struct AddedTokenMatcher {
    buckets: [Vec<AddedTokenEntry>; 256],
}

impl AddedTokenMatcher {
    fn new(tokens: Vec<RawAddedToken>) -> Self {
        let mut buckets: [Vec<AddedTokenEntry>; 256] = std::array::from_fn(|_| Vec::new());
        for tok in tokens {
            let bytes = tok.content.into_bytes();
            if let Some(&first) = bytes.first() {
                buckets[usize::from(first)].push(AddedTokenEntry { bytes, id: tok.id });
            }
        }
        for bucket in &mut buckets {
            bucket.sort_by(|a, b| b.bytes.len().cmp(&a.bytes.len()));
        }
        Self { buckets }
    }

    fn match_at(&self, haystack: &[u8], pos: usize) -> Option<(usize, u32)> {
        let first = *haystack.get(pos)?;
        let rest = &haystack[pos..];
        for entry in &self.buckets[usize::from(first)] {
            if rest.starts_with(&entry.bytes) {
                return Some((entry.bytes.len(), entry.id));
            }
        }
        None
    }
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    char_to_id: HashMap<char, u32>,
    byte_ids: [Option<u32>; 256],
    merges: HashMap<(u32, u32), (u32, u32)>,
    added: AddedTokenMatcher,
    replace_space_with: Option<(String, String)>,
    byte_fallback: bool,
    fuse_unk: bool,
    unk_id: u32,
    eos_id: u32,
    pad_id: u32,
    max_length: usize,
}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_len", &self.vocab.len())
            .field("merges_len", &self.merges.len())
            .field("unk_id", &self.unk_id)
            .field("eos_id", &self.eos_id)
            .field("pad_id", &self.pad_id)
            .field("max_length", &self.max_length)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| VgrepError::io(path, e))?;
        let reader = BufReader::new(file);
        let raw: RawTokenizer = serde_json::from_reader(reader)
            .map_err(|e| VgrepError::Model(format!("failed to parse {}: {e}", path.display())))?;
        Self::from_raw(raw)
    }

    #[cfg(test)]
    pub(crate) fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawTokenizer = serde_json::from_str(json)
            .map_err(|e| VgrepError::Model(format!("invalid tokenizer JSON: {e}")))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawTokenizer) -> Result<Self> {
        if raw.model.model_type != "BPE" {
            return Err(VgrepError::Model(format!(
                "unsupported tokenizer model type: {}",
                raw.model.model_type
            )));
        }

        let unk_token = raw.model.unk_token.as_deref().unwrap_or("<unk>");
        let unk_id =
            raw.model.vocab.get(unk_token).copied().ok_or_else(|| {
                VgrepError::Model(format!("missing unk token {unk_token} in vocab"))
            })?;

        let eos_id = raw
            .post_processor
            .as_ref()
            .and_then(|pp| pp.special_tokens.as_ref())
            .and_then(|st| st.get("<eos>"))
            .and_then(|tok| tok.ids.first().copied())
            .or_else(|| raw.model.vocab.get("<eos>").copied())
            .unwrap_or(1);

        let pad_id = raw
            .padding
            .as_ref()
            .and_then(|p| p.pad_id)
            .or_else(|| raw.model.vocab.get("<pad>").copied())
            .unwrap_or(0);

        let max_length = raw
            .padding
            .as_ref()
            .and_then(|p| p.strategy.as_ref())
            .and_then(|s| match s {
                RawPaddingStrategy::Fixed { fixed } => Some(*fixed),
                RawPaddingStrategy::Other(_) => None,
            })
            .unwrap_or(DEFAULT_MAX_LENGTH);

        if max_length == 0 {
            return Err(VgrepError::Model("tokenizer max_length must be > 0".into()));
        }

        let replace_space_with = raw.normalizer.as_ref().and_then(|norm| {
            if norm.norm_type == "Replace" {
                if let (Some(RawPattern::String { value: pat }), Some(content)) =
                    (&norm.pattern, &norm.content)
                {
                    return Some((pat.clone(), content.clone()));
                }
            }
            None
        });

        let (char_to_id, byte_ids) = build_lookup_tables(&raw.model.vocab);
        let merges = build_merges(&raw.model.vocab, raw.model.merges)?;
        let added = AddedTokenMatcher::new(raw.added_tokens);

        Ok(Self {
            vocab: raw.model.vocab,
            char_to_id,
            byte_ids,
            merges,
            added,
            replace_space_with,
            byte_fallback: raw.model.byte_fallback,
            fuse_unk: raw.model.fuse_unk,
            unk_id,
            eos_id,
            pad_id,
            max_length,
        })
    }

    #[must_use]
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let bytes = text.as_bytes();
        let mut ids = Vec::with_capacity(self.max_length);
        let mut pos = 0;
        let mut plain_start = 0;
        let content_limit = self.max_length - 1;

        while pos < bytes.len() {
            if let Some((matched_len, added_id)) = self.added.match_at(bytes, pos) {
                if plain_start < pos {
                    self.encode_plain_segment(&text[plain_start..pos], &mut ids);
                }
                ids.push(added_id);
                pos += matched_len;
                plain_start = pos;
                if ids.len() >= content_limit {
                    break;
                }
            } else {
                let ch_len = text[pos..].chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }

        if plain_start < bytes.len() && ids.len() < content_limit {
            self.encode_plain_segment(&text[plain_start..], &mut ids);
        }

        ids.truncate(content_limit);
        ids.push(self.eos_id);
        ids.resize(self.max_length, self.pad_id);
        Ok(ids)
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        let normalized;
        let text = match &self.replace_space_with {
            Some((pat, rep)) => {
                normalized = segment.replace(pat, rep);
                normalized.as_str()
            }
            None => segment,
        };

        let mut tokens = Vec::with_capacity(text.len());
        let mut utf8_buf = [0_u8; 4];
        for ch in text.chars() {
            if let Some(&id) = self.char_to_id.get(&ch) {
                tokens.push(id);
            } else if self.byte_fallback {
                for &b in ch.encode_utf8(&mut utf8_buf).as_bytes() {
                    let id = self.byte_ids[usize::from(b)].unwrap_or(self.unk_id);
                    if self.fuse_unk && id == self.unk_id && tokens.last() == Some(&self.unk_id) {
                        continue;
                    }
                    tokens.push(id);
                }
            } else if !(self.fuse_unk && tokens.last() == Some(&self.unk_id)) {
                tokens.push(self.unk_id);
            }
        }

        while tokens.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = None;
            for window in tokens.windows(2) {
                if let Some(&(rank, merged_id)) = self.merges.get(&(window[0], window[1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((window[0], window[1], merged_id));
                    }
                }
            }
            let Some((left_id, right_id, merged_id)) = best_pair else {
                break;
            };

            let mut write_idx = 0;
            let mut read_idx = 0;
            while read_idx < tokens.len() {
                if read_idx + 1 < tokens.len()
                    && tokens[read_idx] == left_id
                    && tokens[read_idx + 1] == right_id
                {
                    tokens[write_idx] = merged_id;
                    write_idx += 1;
                    read_idx += 2;
                } else {
                    tokens[write_idx] = tokens[read_idx];
                    write_idx += 1;
                    read_idx += 1;
                }
            }
            tokens.truncate(write_idx);
        }

        out.extend(tokens);
    }
}

fn build_lookup_tables(vocab: &HashMap<String, u32>) -> (HashMap<char, u32>, [Option<u32>; 256]) {
    let mut char_to_id = HashMap::new();
    for (token, &id) in vocab {
        let mut chars = token.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            char_to_id.insert(ch, id);
        }
    }

    let mut byte_ids = [None; 256];
    for byte_val in 0..=u8::MAX {
        let key = format!("<0x{byte_val:02X}>");
        byte_ids[usize::from(byte_val)] = vocab.get(&key).copied();
    }
    (char_to_id, byte_ids)
}

fn build_merges(
    vocab: &HashMap<String, u32>,
    raw_merges: Vec<RawMerge>,
) -> Result<HashMap<(u32, u32), (u32, u32)>> {
    let mut merges = HashMap::with_capacity(raw_merges.len());
    for (rank_idx, merge) in raw_merges.into_iter().enumerate() {
        let rank = u32::try_from(rank_idx)
            .map_err(|_| VgrepError::Model("merge rank overflows u32".into()))?;
        let (left, right) = match merge {
            RawMerge::Pair(l, r) => (l, r),
            RawMerge::Line(line) => {
                let Some((l, r)) = line.split_once(' ') else {
                    return Err(VgrepError::Model(format!("invalid merge entry: {line}")));
                };
                (l.to_owned(), r.to_owned())
            }
        };
        let Some(&left_id) = vocab.get(&left) else {
            continue;
        };
        let Some(&right_id) = vocab.get(&right) else {
            continue;
        };
        let mut combined = String::with_capacity(left.len() + right.len());
        combined.push_str(&left);
        combined.push_str(&right);
        let Some(&merged_id) = vocab.get(&combined) else {
            continue;
        };
        merges
            .entry((left_id, right_id))
            .or_insert((rank, merged_id));
    }
    Ok(merges)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tokenizer_json() -> &'static str {
        r#"{
            "added_tokens": [
                {"id": 0, "content": "<pad>"},
                {"id": 1, "content": "<eos>"},
                {"id": 2, "content": "<unk>"}
            ],
            "normalizer": {
                "type": "Replace",
                "pattern": {"String": " "},
                "content": "▁"
            },
            "padding": {
                "strategy": {"Fixed": 8},
                "pad_id": 0
            },
            "post_processor": {
                "special_tokens": {
                    "<eos>": {"ids": [1]}
                }
            },
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": true,
                "fuse_unk": true,
                "vocab": {
                    "<pad>": 0,
                    "<eos>": 1,
                    "<unk>": 2,
                    "▁": 3,
                    "a": 4,
                    "b": 5,
                    "c": 6,
                    "ab": 7,
                    "▁ab": 8,
                    "<0xF0>": 9,
                    "<0x9F>": 10,
                    "<0x90>": 11,
                    "<0xB6>": 12
                },
                "merges": [
                    ["a", "b"],
                    ["▁", "ab"]
                ]
            }
        }"#
    }

    #[test]
    fn encodes_bpe_merges_added_tokens_byte_fallback_and_padding() {
        let tok = Tokenizer::from_json_str(sample_tokenizer_json()).unwrap();
        assert_eq!(tok.encode("").unwrap(), vec![1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(tok.encode("ab").unwrap(), vec![7, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(tok.encode(" ab c").unwrap(), vec![8, 3, 6, 1, 0, 0, 0, 0]);
        assert_eq!(tok.encode("<pad>ab").unwrap(), vec![0, 7, 1, 0, 0, 0, 0, 0]);
        assert_eq!(tok.encode("🐶").unwrap(), vec![9, 10, 11, 12, 1, 0, 0, 0]);
        assert_eq!(
            tok.encode("c c c c c c c c").unwrap(),
            vec![6, 3, 6, 3, 6, 3, 6, 1]
        );
    }
}
