use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::error::{Result, VgrepError};

const DEFAULT_MAX_LENGTH: usize = 64;
const CACHE_MAGIC: &[u8; 8] = b"VGTK0001";
const CACHE_FILENAME: &str = "tokenizer.vgrep-cache";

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
    fn from_entries(entries: Vec<(Vec<u8>, u32)>) -> Self {
        let mut buckets: [Vec<AddedTokenEntry>; 256] = std::array::from_fn(|_| Vec::new());
        for (bytes, id) in entries {
            if let Some(&first) = bytes.first() {
                buckets[usize::from(first)].push(AddedTokenEntry { bytes, id });
            }
        }
        for bucket in &mut buckets {
            bucket.sort_by(|a, b| b.bytes.len().cmp(&a.bytes.len()));
        }
        Self { buckets }
    }

    fn new(tokens: Vec<RawAddedToken>) -> Self {
        Self::from_entries(
            tokens
                .into_iter()
                .map(|tok| (tok.content.into_bytes(), tok.id))
                .collect(),
        )
    }

    fn iter_entries(&self) -> impl Iterator<Item = (&[u8], u32)> {
        self.buckets.iter().flat_map(|bucket| {
            bucket
                .iter()
                .map(|entry| (entry.bytes.as_slice(), entry.id))
        })
    }

    fn count(&self) -> usize {
        self.buckets.iter().map(Vec::len).sum()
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
    vocab_len: usize,
    char_to_id: Vec<(u32, u32)>,
    byte_ids: [Option<u32>; 256],
    merges: Vec<(u64, u32, u32)>,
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
            .field("vocab_len", &self.vocab_len)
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
        let source_sig = file_signature(path)?;
        let cache_path = cache_path_for(path);
        if let Some(cached) = try_load_cache(&cache_path, source_sig) {
            return Ok(cached);
        }

        let file = File::open(path).map_err(|e| VgrepError::io(path, e))?;
        let reader = BufReader::new(file);
        let raw: RawTokenizer = serde_json::from_reader(reader)
            .map_err(|e| VgrepError::Model(format!("failed to parse {}: {e}", path.display())))?;
        let tokenizer = Self::from_raw(raw)?;
        let _ = write_cache(&cache_path, source_sig, &tokenizer);
        Ok(tokenizer)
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

        let vocab_len = raw.model.vocab.len();
        let (char_to_id, byte_ids) = build_lookup_tables(&raw.model.vocab);
        let merges = build_merges(&raw.model.vocab, raw.model.merges)?;
        let added = AddedTokenMatcher::new(raw.added_tokens);

        Ok(Self {
            vocab_len,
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

    fn lookup_char(&self, ch: char) -> Option<u32> {
        let key = u32::from(ch);
        self.char_to_id
            .binary_search_by_key(&key, |&(c, _)| c)
            .ok()
            .map(|idx| self.char_to_id[idx].1)
    }

    fn lookup_merge(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = pack_pair(left, right);
        self.merges
            .binary_search_by_key(&key, |&(pair, _, _)| pair)
            .ok()
            .map(|idx| (self.merges[idx].1, self.merges[idx].2))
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
            if let Some(id) = self.lookup_char(ch) {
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
                if let Some((rank, merged_id)) = self.lookup_merge(window[0], window[1]) {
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

fn pack_pair(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

fn build_lookup_tables(vocab: &HashMap<String, u32>) -> (Vec<(u32, u32)>, [Option<u32>; 256]) {
    let mut char_to_id = Vec::new();
    for (token, &id) in vocab {
        let mut chars = token.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            char_to_id.push((u32::from(ch), id));
        }
    }
    char_to_id.sort_unstable_by_key(|&(ch, _)| ch);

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
) -> Result<Vec<(u64, u32, u32)>> {
    let mut merges = Vec::with_capacity(raw_merges.len());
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
        merges.push((pack_pair(left_id, right_id), rank, merged_id));
    }
    merges.sort_unstable_by_key(|&(pair, rank, _)| (pair, rank));
    merges.dedup_by_key(|entry| entry.0);
    Ok(merges)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileSignature {
    size: u64,
    mtime_ns: i64,
}

fn file_signature(path: &Path) -> Result<FileSignature> {
    let meta = fs::metadata(path).map_err(|e| VgrepError::io(path, e))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_nanos()).ok())
        .unwrap_or(0);
    Ok(FileSignature {
        size: meta.len(),
        mtime_ns,
    })
}

fn cache_path_for(tokenizer_path: &Path) -> PathBuf {
    tokenizer_path.parent().map_or_else(
        || PathBuf::from(CACHE_FILENAME),
        |dir| dir.join(CACHE_FILENAME),
    )
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Option<u32> {
        let bytes: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    }

    fn read_u64(&mut self) -> Option<u64> {
        let bytes: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(bytes))
    }

    fn read_i64(&mut self) -> Option<i64> {
        let bytes: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(i64::from_le_bytes(bytes))
    }

    fn read_string(&mut self) -> Option<String> {
        let len = usize::try_from(self.read_u32()?).ok()?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }

    fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }
}

fn try_load_cache(cache_path: &Path, expected: FileSignature) -> Option<Tokenizer> {
    let bytes = fs::read(cache_path).ok()?;
    let mut cur = ByteCursor::new(&bytes);
    if cur.take(CACHE_MAGIC.len())? != CACHE_MAGIC {
        return None;
    }
    let sig_size = cur.read_u64()?;
    let sig_mtime = cur.read_i64()?;
    if sig_size != expected.size || sig_mtime != expected.mtime_ns {
        return None;
    }

    let vocab_len = usize::try_from(cur.read_u64()?).ok()?;
    let unk_id = cur.read_u32()?;
    let eos_id = cur.read_u32()?;
    let pad_id = cur.read_u32()?;
    let max_length = usize::try_from(cur.read_u32()?).ok()?;
    if max_length == 0 {
        return None;
    }
    let flags = cur.read_u8()?;
    let byte_fallback = (flags & 1) != 0;
    let fuse_unk = (flags & 2) != 0;
    let has_replace = (flags & 4) != 0;

    let replace_space_with = if has_replace {
        Some((cur.read_string()?, cur.read_string()?))
    } else {
        None
    };

    let mut byte_ids = [None; 256];
    for slot in &mut byte_ids {
        let raw = cur.read_u32()?;
        *slot = (raw != u32::MAX).then_some(raw);
    }

    let added_count = usize::try_from(cur.read_u32()?).ok()?;
    let mut added_entries = Vec::with_capacity(added_count);
    for _ in 0..added_count {
        let id = cur.read_u32()?;
        let len = usize::try_from(cur.read_u32()?).ok()?;
        let token_bytes = cur.take(len)?.to_vec();
        added_entries.push((token_bytes, id));
    }

    let char_count = usize::try_from(cur.read_u32()?).ok()?;
    let mut char_to_id = Vec::with_capacity(char_count);
    for _ in 0..char_count {
        char_to_id.push((cur.read_u32()?, cur.read_u32()?));
    }

    let merge_count = usize::try_from(cur.read_u32()?).ok()?;
    let mut merges = Vec::with_capacity(merge_count);
    for _ in 0..merge_count {
        merges.push((cur.read_u64()?, cur.read_u32()?, cur.read_u32()?));
    }

    if !cur.is_eof() {
        return None;
    }

    Some(Tokenizer {
        vocab_len,
        char_to_id,
        byte_ids,
        merges,
        added: AddedTokenMatcher::from_entries(added_entries),
        replace_space_with,
        byte_fallback,
        fuse_unk,
        unk_id,
        eos_id,
        pad_id,
        max_length,
    })
}

fn write_cache(cache_path: &Path, sig: FileSignature, tok: &Tokenizer) -> Result<()> {
    let estimated = 64 + 1024 + tok.char_to_id.len() * 8 + tok.merges.len() * 16;
    let mut buf = Vec::with_capacity(estimated);
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&sig.size.to_le_bytes());
    buf.extend_from_slice(&sig.mtime_ns.to_le_bytes());
    buf.extend_from_slice(&(tok.vocab_len as u64).to_le_bytes());
    buf.extend_from_slice(&tok.unk_id.to_le_bytes());
    buf.extend_from_slice(&tok.eos_id.to_le_bytes());
    buf.extend_from_slice(&tok.pad_id.to_le_bytes());
    let max_len = u32::try_from(tok.max_length)
        .map_err(|_| VgrepError::Model("max_length overflows u32".into()))?;
    buf.extend_from_slice(&max_len.to_le_bytes());

    let mut flags = 0_u8;
    if tok.byte_fallback {
        flags |= 1;
    }
    if tok.fuse_unk {
        flags |= 2;
    }
    if tok.replace_space_with.is_some() {
        flags |= 4;
    }
    buf.push(flags);

    if let Some((pat, rep)) = &tok.replace_space_with {
        push_bytes(&mut buf, pat.as_bytes())?;
        push_bytes(&mut buf, rep.as_bytes())?;
    }

    for slot in tok.byte_ids {
        buf.extend_from_slice(&slot.unwrap_or(u32::MAX).to_le_bytes());
    }

    let added_count = u32::try_from(tok.added.count())
        .map_err(|_| VgrepError::Model("added token count overflows u32".into()))?;
    buf.extend_from_slice(&added_count.to_le_bytes());
    for (bytes, id) in tok.added.iter_entries() {
        buf.extend_from_slice(&id.to_le_bytes());
        push_bytes(&mut buf, bytes)?;
    }

    let char_count = u32::try_from(tok.char_to_id.len())
        .map_err(|_| VgrepError::Model("char table overflows u32".into()))?;
    buf.extend_from_slice(&char_count.to_le_bytes());
    for &(ch, id) in &tok.char_to_id {
        buf.extend_from_slice(&ch.to_le_bytes());
        buf.extend_from_slice(&id.to_le_bytes());
    }

    let merge_count = u32::try_from(tok.merges.len())
        .map_err(|_| VgrepError::Model("merge table overflows u32".into()))?;
    buf.extend_from_slice(&merge_count.to_le_bytes());
    for &(pair, rank, merged_id) in &tok.merges {
        buf.extend_from_slice(&pair.to_le_bytes());
        buf.extend_from_slice(&rank.to_le_bytes());
        buf.extend_from_slice(&merged_id.to_le_bytes());
    }

    let tmp_path = cache_path.with_extension(format!("vgrep-cache.tmp.{}", std::process::id()));
    fs::write(&tmp_path, &buf).map_err(|e| VgrepError::io(&tmp_path, e))?;
    if let Err(err) = fs::rename(&tmp_path, cache_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(VgrepError::io(cache_path, err));
    }
    Ok(())
}

fn push_bytes(buf: &mut Vec<u8>, data: &[u8]) -> Result<()> {
    let len =
        u32::try_from(data.len()).map_err(|_| VgrepError::Model("string overflows u32".into()))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(data);
    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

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

    #[test]
    fn binary_cache_round_trips_and_recovers_from_corruption() {
        let tmp = TempDir::new().unwrap();
        let json_path = tmp.path().join("tokenizer.json");
        let cache_path = tmp.path().join(CACHE_FILENAME);
        fs::write(&json_path, sample_tokenizer_json()).unwrap();

        let first = Tokenizer::load(&json_path).unwrap();
        assert!(cache_path.exists());

        let second = Tokenizer::load(&json_path).unwrap();
        for sample in ["", "ab", " ab c", "<pad>ab", "🐶"] {
            assert_eq!(
                first.encode(sample).unwrap(),
                second.encode(sample).unwrap()
            );
        }

        fs::write(&cache_path, b"corrupt").unwrap();
        let recovered = Tokenizer::load(&json_path).unwrap();
        assert_eq!(
            first.encode(" ab c").unwrap(),
            recovered.encode(" ab c").unwrap()
        );
    }
}
