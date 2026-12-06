use std::cmp::Ordering;
#[cfg(any(test, feature = "test-doubles"))]
use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;

use ocrs::{ImageSource, OcrEngine as RawOcrsEngine, OcrEngineParams};
use regex::{Regex, RegexBuilder};
use rten::Model;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VgrepError};
use crate::fetch::{OCRS_REPO, OCRS_SHORT_REV, OcrModelPaths};
use crate::types::{CandidateFile, DecodedImage, SortOrder};

pub const OCR_PREPROCESS_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrModelInfo {
    pub id: String,
}

pub trait OcrEngine: Send + Sync {
    fn model_info(&self) -> &OcrModelInfo;
    fn extract_lines(&self, image: &DecodedImage) -> Result<Vec<String>>;
}

pub struct OcrsEngine {
    info: OcrModelInfo,
    inner: RawOcrsEngine,
}

impl fmt::Debug for OcrsEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OcrsEngine")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl OcrsEngine {
    pub fn load(paths: &OcrModelPaths) -> Result<Self> {
        let detection = Model::load_file(&paths.detection).map_err(|e| {
            VgrepError::Ocr(format!(
                "failed to load OCR detection model {}: {e}",
                paths.detection.display()
            ))
        })?;
        let recognition = Model::load_file(&paths.recognition).map_err(|e| {
            VgrepError::Ocr(format!(
                "failed to load OCR recognition model {}: {e}",
                paths.recognition.display()
            ))
        })?;
        let inner = RawOcrsEngine::new(OcrEngineParams {
            detection_model: Some(detection),
            recognition_model: Some(recognition),
            ..Default::default()
        })
        .map_err(|e| VgrepError::Ocr(format!("failed to initialize OCR engine: {e}")))?;

        let info = OcrModelInfo {
            id: format!("{OCRS_REPO}@{OCRS_SHORT_REV} ocr={OCR_PREPROCESS_VERSION}"),
        };
        Ok(Self { info, inner })
    }
}

impl OcrEngine for OcrsEngine {
    fn model_info(&self) -> &OcrModelInfo {
        &self.info
    }

    fn extract_lines(&self, image: &DecodedImage) -> Result<Vec<String>> {
        let inverted;
        let rgb_slice: &[u8] = if is_dark_background(&image.rgb) {
            inverted = image.rgb.iter().map(|&b| 255 - b).collect::<Vec<u8>>();
            &inverted
        } else {
            &image.rgb
        };
        let img_source = ImageSource::from_bytes(rgb_slice, (image.width, image.height))
            .map_err(|e| VgrepError::Ocr(format!("invalid image buffer for OCR: {e}")))?;
        let ocr_input = self
            .inner
            .prepare_input(img_source)
            .map_err(|e| VgrepError::Ocr(format!("failed to prepare OCR input: {e}")))?;
        let word_rects = self
            .inner
            .detect_words(&ocr_input)
            .map_err(|e| VgrepError::Ocr(format!("OCR word detection failed: {e}")))?;
        let line_rects = self.inner.find_text_lines(&ocr_input, &word_rects);
        let line_texts = self
            .inner
            .recognize_text(&ocr_input, &line_rects)
            .map_err(|e| VgrepError::Ocr(format!("OCR text recognition failed: {e}")))?;

        let mut lines = Vec::new();
        for line in line_texts.into_iter().flatten() {
            let text = line.to_string();
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                lines.push(trimmed.to_owned());
            }
        }
        Ok(lines)
    }
}

fn is_dark_background(rgb: &[u8]) -> bool {
    if rgb.is_empty() {
        return false;
    }
    let step = (rgb.len() / 3 / 4096).max(1) * 3;
    let mut sum: u64 = 0;
    let mut count: u64 = 0;
    let mut i = 0;
    while i + 2 < rgb.len() {
        sum += u64::from(rgb[i]) + u64::from(rgb[i + 1]) + u64::from(rgb[i + 2]);
        count += 3;
        i += step;
    }
    count > 0 && (sum / count) < 110
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedOcrEntry {
    pub size: u64,
    pub mtime_ns: i64,
    pub text: Option<String>,
}

pub trait OcrStore {
    fn ensure_model(&mut self, model_id: &str) -> Result<()>;

    fn get(&self, key: &str, size: u64, mtime_ns: i64) -> Result<Option<CachedOcrEntry>>;

    fn put_batch(&mut self, entries: &[(String, CachedOcrEntry)]) -> Result<()>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrLineMatch {
    pub line_number: usize,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrHit {
    pub path: PathBuf,
    pub score: f32,
    pub size: u64,
    pub line_matches: Vec<OcrLineMatch>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrStats {
    pub total_candidates: usize,
    pub cache_hits: usize,
    pub newly_processed: usize,
    pub skipped_unreadable: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrQuery {
    pub patterns: Vec<String>,
    pub ignore_case: bool,
    pub fixed_strings: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrSearchOptions {
    pub invert: bool,
    pub max_count: Option<usize>,
    pub sort: SortOrder,
    pub batch_size: usize,
    pub threads: usize,
}

impl Default for OcrSearchOptions {
    fn default() -> Self {
        Self {
            invert: false,
            max_count: None,
            sort: SortOrder::Score,
            batch_size: 16,
            threads: std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrSearchReport {
    pub model_id: String,
    pub matches: Vec<OcrHit>,
    pub non_matches: Vec<OcrHit>,
    pub stats: OcrStats,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedText {
    pub path: PathBuf,
    pub text: String,
    pub lines: Vec<String>,
    pub cached: bool,
}

#[derive(Debug)]
pub struct OcrSearchEngine<E: OcrEngine, S: OcrStore> {
    engine: E,
    store: S,
}

impl<E: OcrEngine, S: OcrStore> OcrSearchEngine<E, S> {
    pub fn new(engine: E, mut store: S) -> Result<Self> {
        store.ensure_model(&engine.model_info().id)?;
        Ok(Self { engine, store })
    }

    #[must_use]
    pub fn engine(&self) -> &E {
        &self.engine
    }

    #[must_use]
    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn extract_file<F>(
        &mut self,
        candidate: &CandidateFile,
        use_cache: bool,
        mut decode: F,
    ) -> Result<ExtractedText>
    where
        F: FnMut(&CandidateFile) -> Result<DecodedImage>,
    {
        if use_cache {
            if let Some(cached) =
                self.store
                    .get(&candidate.canonical_key, candidate.size, candidate.mtime_ns)?
            {
                let Some(text) = cached.text else {
                    return Err(VgrepError::Image {
                        path: Some(candidate.display_path.clone()),
                        message: "cached unreadable image".into(),
                    });
                };
                let lines = split_lines(&text);
                return Ok(ExtractedText {
                    path: candidate.display_path.clone(),
                    text,
                    lines,
                    cached: true,
                });
            }
        }

        let decoded = decode(candidate)?;
        let lines = self.engine.extract_lines(&decoded)?;
        let text = lines.join("\n");
        if use_cache {
            self.store.put_batch(&[(
                candidate.canonical_key.clone(),
                CachedOcrEntry {
                    size: candidate.size,
                    mtime_ns: candidate.mtime_ns,
                    text: Some(text.clone()),
                },
            )])?;
        }
        Ok(ExtractedText {
            path: candidate.display_path.clone(),
            text,
            lines,
            cached: false,
        })
    }

    pub fn index_candidates<F>(
        &mut self,
        candidates: &[CandidateFile],
        batch_size: usize,
        threads: usize,
        decode: F,
    ) -> Result<(OcrStats, Vec<String>)>
    where
        F: Fn(&CandidateFile) -> Result<DecodedImage> + Sync,
    {
        let mut stats = OcrStats {
            total_candidates: candidates.len(),
            ..OcrStats::default()
        };
        let mut warnings = Vec::new();
        let mut misses = Vec::new();

        for candidate in candidates {
            if let Some(entry) =
                self.store
                    .get(&candidate.canonical_key, candidate.size, candidate.mtime_ns)?
            {
                stats.cache_hits += 1;
                if entry.text.is_none() {
                    stats.skipped_unreadable += 1;
                }
            } else {
                misses.push(candidate);
            }
        }

        let chunk_size = batch_size.max(1);
        let workers = threads.max(1);

        for chunk in misses.chunks(chunk_size) {
            let chunk_results = process_chunk_parallel(&self.engine, chunk, workers, &decode);
            let mut to_store = Vec::with_capacity(chunk.len());
            for (candidate, outcome) in chunk.iter().zip(chunk_results) {
                match outcome {
                    Ok(lines) => {
                        let text = lines.join("\n");
                        stats.newly_processed += 1;
                        to_store.push((
                            candidate.canonical_key.clone(),
                            CachedOcrEntry {
                                size: candidate.size,
                                mtime_ns: candidate.mtime_ns,
                                text: Some(text),
                            },
                        ));
                    }
                    Err(err) => {
                        stats.skipped_unreadable += 1;
                        warnings.push(format!("{}: {err}", candidate.display_path.display()));
                        to_store.push((
                            candidate.canonical_key.clone(),
                            CachedOcrEntry {
                                size: candidate.size,
                                mtime_ns: candidate.mtime_ns,
                                text: None,
                            },
                        ));
                    }
                }
            }
            if !to_store.is_empty() {
                self.store.put_batch(&to_store)?;
            }
        }

        Ok((stats, warnings))
    }

    pub fn search<F>(
        &mut self,
        query: &OcrQuery,
        candidates: &[CandidateFile],
        options: &OcrSearchOptions,
        decode: F,
    ) -> Result<OcrSearchReport>
    where
        F: Fn(&CandidateFile) -> Result<DecodedImage> + Sync,
    {
        let regexes = compile_patterns(query)?;
        let (resolved, stats, warnings) =
            self.resolve_candidate_texts(candidates, options.batch_size, options.threads, decode)?;

        let mut matches = Vec::new();
        let mut non_matches = Vec::new();

        for (candidate, maybe_text) in candidates.iter().zip(resolved) {
            let Some(text) = maybe_text else {
                continue;
            };
            let (line_matches, score) = match_lines(&text, &regexes);
            let is_match = if options.invert {
                line_matches.is_empty()
            } else {
                !line_matches.is_empty()
            };
            let hit = OcrHit {
                path: candidate.display_path.clone(),
                score: if options.invert { 0.0 } else { score },
                size: candidate.size,
                line_matches: if options.invert {
                    Vec::new()
                } else {
                    line_matches
                },
            };
            if is_match {
                matches.push(hit);
            } else {
                non_matches.push(hit);
            }
        }

        sort_ocr_hits(&mut matches, options.sort);
        sort_ocr_hits(&mut non_matches, options.sort);

        if let Some(limit) = options.max_count {
            matches.truncate(limit);
        }

        Ok(OcrSearchReport {
            model_id: self.engine.model_info().id.clone(),
            matches,
            non_matches,
            stats,
            warnings,
        })
    }

    fn resolve_candidate_texts<F>(
        &mut self,
        candidates: &[CandidateFile],
        batch_size: usize,
        threads: usize,
        decode: F,
    ) -> Result<(Vec<Option<String>>, OcrStats, Vec<String>)>
    where
        F: Fn(&CandidateFile) -> Result<DecodedImage> + Sync,
    {
        let mut stats = OcrStats {
            total_candidates: candidates.len(),
            ..OcrStats::default()
        };
        let mut warnings = Vec::new();
        let mut resolved: Vec<Option<String>> = vec![None; candidates.len()];
        let mut miss_indices = Vec::new();

        for (idx, candidate) in candidates.iter().enumerate() {
            if let Some(entry) =
                self.store
                    .get(&candidate.canonical_key, candidate.size, candidate.mtime_ns)?
            {
                stats.cache_hits += 1;
                if entry.text.is_some() {
                    resolved[idx] = entry.text;
                } else {
                    stats.skipped_unreadable += 1;
                }
            } else {
                miss_indices.push(idx);
            }
        }

        let chunk_size = batch_size.max(1);
        let workers = threads.max(1);

        for idx_chunk in miss_indices.chunks(chunk_size) {
            let cand_chunk: Vec<&CandidateFile> =
                idx_chunk.iter().map(|&idx| &candidates[idx]).collect();
            let chunk_results = process_chunk_parallel(&self.engine, &cand_chunk, workers, &decode);
            let mut to_store = Vec::with_capacity(idx_chunk.len());
            for (&idx, outcome) in idx_chunk.iter().zip(chunk_results) {
                let candidate = &candidates[idx];
                match outcome {
                    Ok(lines) => {
                        let text = lines.join("\n");
                        stats.newly_processed += 1;
                        to_store.push((
                            candidate.canonical_key.clone(),
                            CachedOcrEntry {
                                size: candidate.size,
                                mtime_ns: candidate.mtime_ns,
                                text: Some(text.clone()),
                            },
                        ));
                        resolved[idx] = Some(text);
                    }
                    Err(err) => {
                        stats.skipped_unreadable += 1;
                        warnings.push(format!("{}: {err}", candidate.display_path.display()));
                        to_store.push((
                            candidate.canonical_key.clone(),
                            CachedOcrEntry {
                                size: candidate.size,
                                mtime_ns: candidate.mtime_ns,
                                text: None,
                            },
                        ));
                    }
                }
            }
            if !to_store.is_empty() {
                self.store.put_batch(&to_store)?;
            }
        }

        Ok((resolved, stats, warnings))
    }
}

pub fn compile_patterns(query: &OcrQuery) -> Result<Vec<Regex>> {
    if query.patterns.is_empty() {
        return Err(VgrepError::InvalidInput(
            "OCR search requires at least one pattern".into(),
        ));
    }
    let mut compiled = Vec::with_capacity(query.patterns.len());
    for raw in &query.patterns {
        let pattern = if query.fixed_strings {
            regex::escape(raw)
        } else {
            raw.clone()
        };
        let regex = RegexBuilder::new(&pattern)
            .case_insensitive(query.ignore_case)
            .build()
            .map_err(|e| VgrepError::InvalidInput(format!("invalid pattern '{raw}': {e}")))?;
        compiled.push(regex);
    }
    Ok(compiled)
}

fn match_lines(text: &str, regexes: &[Regex]) -> (Vec<OcrLineMatch>, f32) {
    let mut line_matches = Vec::new();
    let mut covered_patterns = HashSet::new();

    for (idx, line) in text.lines().enumerate() {
        let mut matched_line = false;
        for (pat_idx, re) in regexes.iter().enumerate() {
            if re.is_match(line) {
                matched_line = true;
                covered_patterns.insert(pat_idx);
            }
        }
        if matched_line {
            line_matches.push(OcrLineMatch {
                line_number: idx + 1,
                text: line.to_owned(),
            });
        }
    }

    let score = if line_matches.is_empty() {
        0.0
    } else {
        line_matches.len() as f32 + (covered_patterns.len() as f32 * 0.25)
    };
    (line_matches, score)
}

fn split_lines(text: &str) -> Vec<String> {
    if text.is_empty() {
        Vec::new()
    } else {
        text.lines().map(ToOwned::to_owned).collect()
    }
}

fn sort_ocr_hits(hits: &mut [OcrHit], sort: SortOrder) {
    match sort {
        SortOrder::Score => hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.path.cmp(&b.path))
        }),
        SortOrder::Path => hits.sort_by(|a, b| a.path.cmp(&b.path)),
        SortOrder::None => {}
    }
}

fn process_chunk_parallel<E, F>(
    engine: &E,
    chunk: &[&CandidateFile],
    workers: usize,
    decode: &F,
) -> Vec<Result<Vec<String>>>
where
    E: OcrEngine,
    F: Fn(&CandidateFile) -> Result<DecodedImage> + Sync,
{
    let effective_workers = workers.min(chunk.len()).max(1);
    if effective_workers <= 1 {
        return chunk
            .iter()
            .map(|candidate| {
                let decoded = decode(candidate)?;
                engine.extract_lines(&decoded)
            })
            .collect();
    }

    let slice_len = chunk.len().div_ceil(effective_workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(effective_workers);
        for sub in chunk.chunks(slice_len) {
            handles.push(scope.spawn(move || {
                sub.iter()
                    .map(|candidate| {
                        let decoded = decode(candidate)?;
                        engine.extract_lines(&decoded)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        let mut out = Vec::with_capacity(chunk.len());
        for handle in handles {
            match handle.join() {
                Ok(mut part) => out.append(&mut part),
                Err(_) => out.push(Err(VgrepError::Ocr("OCR worker thread panicked".into()))),
            }
        }
        out
    })
}

#[cfg(any(test, feature = "test-doubles"))]
const FAKE_OCR_MAGIC: [u8; 4] = *b"VGOC";

#[cfg(any(test, feature = "test-doubles"))]
#[must_use]
pub fn encode_fake_ocr_rgb(text: &str) -> DecodedImage {
    let bytes = text.as_bytes();
    let len = u16::try_from(bytes.len()).unwrap_or(u16::MAX);
    let mut payload = Vec::with_capacity(6 + usize::from(len));
    payload.extend_from_slice(&FAKE_OCR_MAGIC);
    payload.extend_from_slice(&len.to_le_bytes());
    payload.extend_from_slice(&bytes[..usize::from(len)]);
    let pixels_needed = payload.len().div_ceil(3).max(4);
    let side = (pixels_needed as f64).sqrt().ceil() as u32;
    let width = side.max(4);
    let height = side.max(4);
    let mut rgb = vec![0_u8; (width as usize) * (height as usize) * 3];
    rgb[..payload.len()].copy_from_slice(&payload);
    DecodedImage { width, height, rgb }
}

#[cfg(any(test, feature = "test-doubles"))]
#[derive(Debug, Clone)]
pub struct FakeOcrEngine {
    info: OcrModelInfo,
}

#[cfg(any(test, feature = "test-doubles"))]
impl Default for FakeOcrEngine {
    fn default() -> Self {
        Self::new("fake-ocrs-v1")
    }
}

#[cfg(any(test, feature = "test-doubles"))]
impl FakeOcrEngine {
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            info: OcrModelInfo { id: id.into() },
        }
    }
}

#[cfg(any(test, feature = "test-doubles"))]
impl OcrEngine for FakeOcrEngine {
    fn model_info(&self) -> &OcrModelInfo {
        &self.info
    }

    fn extract_lines(&self, image: &DecodedImage) -> Result<Vec<String>> {
        if image.rgb.len() >= 6 && image.rgb[..4] == FAKE_OCR_MAGIC {
            let len = usize::from(u16::from_le_bytes([image.rgb[4], image.rgb[5]]));
            if 6 + len <= image.rgb.len() {
                let raw = std::str::from_utf8(&image.rgb[6..6 + len])
                    .map_err(|e| VgrepError::Ocr(format!("invalid UTF-8 in fake OCR: {e}")))?;
                return Ok(split_lines(raw));
            }
        }
        let mut r_sum: u64 = 0;
        let mut g_sum: u64 = 0;
        let mut b_sum: u64 = 0;
        let count = (image.rgb.len() / 3).max(1) as u64;
        for px in image.rgb.chunks_exact(3) {
            r_sum += u64::from(px[0]);
            g_sum += u64::from(px[1]);
            b_sum += u64::from(px[2]);
        }
        let r = r_sum / count;
        let g = g_sum / count;
        let b = b_sum / count;
        if r > 200 && g < 80 && b < 80 {
            Ok(vec!["ERROR: red signal".into()])
        } else if g > 200 && r < 80 && b < 80 {
            Ok(vec!["OK: green signal".into()])
        } else if b > 200 && r < 80 && g < 80 {
            Ok(vec!["INFO: blue signal".into()])
        } else {
            Ok(Vec::new())
        }
    }
}

#[cfg(any(test, feature = "test-doubles"))]
#[derive(Debug, Default, Clone)]
pub struct InMemoryOcrStore {
    model_id: Option<String>,
    entries: HashMap<String, CachedOcrEntry>,
}

#[cfg(any(test, feature = "test-doubles"))]
impl InMemoryOcrStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(any(test, feature = "test-doubles"))]
impl OcrStore for InMemoryOcrStore {
    fn ensure_model(&mut self, model_id: &str) -> Result<()> {
        if self.model_id.as_deref() != Some(model_id) {
            self.entries.clear();
            self.model_id = Some(model_id.to_owned());
        }
        Ok(())
    }

    fn get(&self, key: &str, size: u64, mtime_ns: i64) -> Result<Option<CachedOcrEntry>> {
        Ok(self
            .entries
            .get(key)
            .filter(|e| e.size == size && e.mtime_ns == mtime_ns)
            .cloned())
    }

    fn put_batch(&mut self, entries: &[(String, CachedOcrEntry)]) -> Result<()> {
        for (key, entry) in entries {
            self.entries.insert(key.clone(), entry.clone());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_search_matches_regex_fixed_case_and_invert_offline() {
        let mut engine = OcrSearchEngine::new(FakeOcrEngine::default(), InMemoryOcrStore::new())
            .expect("ocr engine");

        let c1 = CandidateFile {
            canonical_key: "/a.png".into(),
            display_path: PathBuf::from("a.png"),
            size: 10,
            mtime_ns: 1,
        };
        let c2 = CandidateFile {
            canonical_key: "/b.png".into(),
            display_path: PathBuf::from("b.png"),
            size: 10,
            mtime_ns: 1,
        };

        let img1 = encode_fake_ocr_rgb("booting\nError: connection refused (code 502)\ndone");
        let img2 = encode_fake_ocr_rgb("all systems nominal");

        let report = engine
            .search(
                &OcrQuery {
                    patterns: vec!["error: connection".into()],
                    ignore_case: true,
                    fixed_strings: false,
                },
                &[c1.clone(), c2.clone()],
                &OcrSearchOptions::default(),
                |c| {
                    if c.canonical_key == "/a.png" {
                        Ok(img1.clone())
                    } else {
                        Ok(img2.clone())
                    }
                },
            )
            .expect("search");

        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].path, PathBuf::from("a.png"));
        assert_eq!(report.matches[0].line_matches.len(), 1);
        assert_eq!(report.matches[0].line_matches[0].line_number, 2);
        assert_eq!(report.stats.newly_processed, 2);

        let fixed = engine
            .search(
                &OcrQuery {
                    patterns: vec!["(code 502)".into()],
                    ignore_case: false,
                    fixed_strings: true,
                },
                &[c1.clone(), c2.clone()],
                &OcrSearchOptions::default(),
                |_| unreachable!("must hit cache"),
            )
            .expect("fixed search");
        assert_eq!(fixed.matches.len(), 1);
        assert_eq!(fixed.stats.cache_hits, 2);

        let inverted = engine
            .search(
                &OcrQuery {
                    patterns: vec!["error".into()],
                    ignore_case: true,
                    fixed_strings: false,
                },
                &[c1, c2],
                &OcrSearchOptions {
                    invert: true,
                    ..OcrSearchOptions::default()
                },
                |_| unreachable!("must hit cache"),
            )
            .expect("invert search");
        assert_eq!(inverted.matches.len(), 1);
        assert_eq!(inverted.matches[0].path, PathBuf::from("b.png"));
    }
}
