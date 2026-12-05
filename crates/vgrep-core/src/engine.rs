use crate::embedder::Embedder;
use crate::error::{Result, VgrepError};
use crate::index::{CachedEntry, EmbeddingStore};
use crate::types::{
    CandidateFile, DecodedImage, IndexStats, SearchHit, SearchOptions, SearchQuery, SearchReport,
    SortOrder,
};

struct ResolvedEmbeddings {
    embeddings: Vec<Option<Vec<f32>>>,
    stats: IndexStats,
    warnings: Vec<String>,
}

/// Orchestrates caching, batched embedding, scoring, filtering, and sorting.
#[derive(Debug)]
pub struct SearchEngine<E, S> {
    embedder: E,
    store: S,
}

impl<E: Embedder, S: EmbeddingStore> SearchEngine<E, S> {
    /// Creates a new search engine and ensures the store matches the embedder's model.
    pub fn new(embedder: E, mut store: S) -> Result<Self> {
        let info = embedder.model_info();
        store.ensure_model(&info.id, info.embedding_dim)?;
        Ok(Self { embedder, store })
    }

    /// Borrows the underlying embedder.
    #[must_use]
    pub fn embedder(&self) -> &E {
        &self.embedder
    }

    /// Borrows the underlying embedding store.
    #[must_use]
    pub fn store(&self) -> &S {
        &self.store
    }

    /// Indexes all uncached or modified candidate files without running a query.
    pub fn index_candidates<F>(
        &mut self,
        candidates: &[CandidateFile],
        batch_size: usize,
        mut decode: F,
    ) -> Result<(IndexStats, Vec<String>)>
    where
        F: FnMut(&CandidateFile) -> std::result::Result<DecodedImage, String>,
    {
        let resolved = self.resolve_embeddings(candidates, batch_size, &mut decode)?;
        Ok((resolved.stats, resolved.warnings))
    }

    /// Searches `candidates` against `query`, reusing cached embeddings where valid.
    pub fn search<F>(
        &mut self,
        query: &SearchQuery,
        candidates: &[CandidateFile],
        options: &SearchOptions,
        mut decode: F,
    ) -> Result<SearchReport>
    where
        F: FnMut(&CandidateFile) -> std::result::Result<DecodedImage, String>,
    {
        let (query_vectors, is_image_query) = self.encode_query(query)?;
        let resolved = self.resolve_embeddings(candidates, options.batch_size, &mut decode)?;

        let threshold = options
            .threshold
            .unwrap_or(self.embedder.model_info().default_threshold);

        let mut matches = Vec::new();
        let mut non_matches = Vec::new();

        for (candidate, maybe_emb) in candidates.iter().zip(resolved.embeddings) {
            let Some(emb) = maybe_emb else {
                continue;
            };
            let score = query_vectors
                .iter()
                .map(|qv| {
                    if is_image_query {
                        self.embedder.score_image_to_image(qv, &emb)
                    } else {
                        self.embedder.score(qv, &emb)
                    }
                })
                .fold(f32::NEG_INFINITY, f32::max);

            let hit = SearchHit {
                path: candidate.display_path.clone(),
                score,
                size: candidate.size,
            };
            if (score >= threshold) == options.invert {
                non_matches.push(hit);
            } else {
                matches.push(hit);
            }
        }

        sort_hits(&mut matches, options.sort, options.invert);
        if let Some(limit) = options.max_count {
            matches.truncate(limit);
        }

        Ok(SearchReport {
            matches,
            non_matches,
            stats: resolved.stats,
            warnings: resolved.warnings,
        })
    }

    fn encode_query(&self, query: &SearchQuery) -> Result<(Vec<Vec<f32>>, bool)> {
        match query {
            SearchQuery::Text(patterns) => {
                if patterns.is_empty() {
                    return Err(VgrepError::InvalidInput(
                        "at least one search pattern is required".into(),
                    ));
                }
                let vectors = patterns
                    .iter()
                    .map(|p| self.embedder.embed_text(p))
                    .collect::<Result<Vec<_>>>()?;
                Ok((vectors, false))
            }
            SearchQuery::Image(image) => {
                let vectors = self.embedder.embed_images(std::slice::from_ref(image))?;
                if vectors.len() != 1 {
                    return Err(VgrepError::Model(
                        "embed_images did not return one vector for query image".into(),
                    ));
                }
                Ok((vectors, true))
            }
        }
    }

    fn resolve_embeddings<F>(
        &mut self,
        candidates: &[CandidateFile],
        batch_size: usize,
        decode: &mut F,
    ) -> Result<ResolvedEmbeddings>
    where
        F: FnMut(&CandidateFile) -> std::result::Result<DecodedImage, String>,
    {
        let batch_size = batch_size.max(1);
        let expected_dim = self.embedder.model_info().embedding_dim;
        let mut stats = IndexStats {
            total_candidates: candidates.len(),
            ..IndexStats::default()
        };
        let mut warnings = Vec::new();
        let mut embeddings: Vec<Option<Vec<f32>>> = vec![None; candidates.len()];
        let pending_indices =
            self.lookup_cached(candidates, expected_dim, &mut embeddings, &mut stats)?;

        let mut to_persist: Vec<(String, CachedEntry)> = Vec::new();
        let mut batch_indices: Vec<usize> = Vec::with_capacity(batch_size);
        let mut batch_images: Vec<DecodedImage> = Vec::with_capacity(batch_size);

        for idx in pending_indices {
            let candidate = &candidates[idx];
            match decode(candidate) {
                Ok(img) => {
                    batch_indices.push(idx);
                    batch_images.push(img);
                    if batch_images.len() >= batch_size {
                        self.flush_batch(
                            candidates,
                            &mut batch_indices,
                            &mut batch_images,
                            &mut embeddings,
                            &mut to_persist,
                            &mut stats,
                        )?;
                    }
                }
                Err(err) => {
                    warnings.push(format!("{}: {err}", candidate.display_path.display()));
                    stats.skipped_unreadable += 1;
                    to_persist.push((
                        candidate.canonical_key.clone(),
                        CachedEntry {
                            size: candidate.size,
                            mtime_ns: candidate.mtime_ns,
                            embedding: None,
                        },
                    ));
                }
            }
        }

        self.flush_batch(
            candidates,
            &mut batch_indices,
            &mut batch_images,
            &mut embeddings,
            &mut to_persist,
            &mut stats,
        )?;

        if !to_persist.is_empty() {
            self.store.put_batch(&to_persist)?;
        }

        Ok(ResolvedEmbeddings {
            embeddings,
            stats,
            warnings,
        })
    }

    fn lookup_cached(
        &self,
        candidates: &[CandidateFile],
        expected_dim: usize,
        embeddings: &mut [Option<Vec<f32>>],
        stats: &mut IndexStats,
    ) -> Result<Vec<usize>> {
        let mut pending = Vec::new();
        for (idx, candidate) in candidates.iter().enumerate() {
            if let Some(entry) = self.store.get(&candidate.canonical_key)? {
                if entry.size == candidate.size && entry.mtime_ns == candidate.mtime_ns {
                    match entry.embedding {
                        Some(vec) if vec.len() == expected_dim => {
                            embeddings[idx] = Some(vec);
                            stats.cache_hits += 1;
                            continue;
                        }
                        None => {
                            stats.cache_hits += 1;
                            stats.skipped_unreadable += 1;
                            continue;
                        }
                        Some(_) => {}
                    }
                }
            }
            pending.push(idx);
        }
        Ok(pending)
    }

    fn flush_batch(
        &self,
        candidates: &[CandidateFile],
        batch_indices: &mut Vec<usize>,
        batch_images: &mut Vec<DecodedImage>,
        embeddings: &mut [Option<Vec<f32>>],
        to_persist: &mut Vec<(String, CachedEntry)>,
        stats: &mut IndexStats,
    ) -> Result<()> {
        if batch_images.is_empty() {
            return Ok(());
        }
        let vectors = self.embedder.embed_images(batch_images)?;
        if vectors.len() != batch_indices.len() {
            return Err(VgrepError::Model(format!(
                "embed_images returned {} vectors for {} images",
                vectors.len(),
                batch_indices.len()
            )));
        }
        for (idx, vec) in batch_indices.drain(..).zip(vectors) {
            let c = &candidates[idx];
            to_persist.push((
                c.canonical_key.clone(),
                CachedEntry {
                    size: c.size,
                    mtime_ns: c.mtime_ns,
                    embedding: Some(vec.clone()),
                },
            ));
            embeddings[idx] = Some(vec);
            stats.newly_embedded += 1;
        }
        batch_images.clear();
        Ok(())
    }
}

fn sort_hits(hits: &mut [SearchHit], order: SortOrder, invert: bool) {
    match order {
        SortOrder::Score => hits.sort_by(|a, b| {
            let cmp = a.score.total_cmp(&b.score);
            if invert { cmp } else { cmp.reverse() }
        }),
        SortOrder::Path => hits.sort_by(|a, b| a.path.cmp(&b.path)),
        SortOrder::None => {}
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::test_doubles::{FakeEmbedder, InMemoryStore};

    fn solid(rgb: [u8; 3]) -> DecodedImage {
        let mut data = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            data.extend_from_slice(&rgb);
        }
        DecodedImage::new(4, 4, data).expect("valid 4x4 rgb")
    }

    fn candidate(name: &str, mtime_ns: i64) -> CandidateFile {
        CandidateFile {
            display_path: PathBuf::from(name),
            canonical_key: format!("/tmp/{name}"),
            size: 100,
            mtime_ns,
        }
    }

    #[test]
    fn ranks_matching_color_first_and_reuses_cache() {
        let mut engine =
            SearchEngine::new(FakeEmbedder::default(), InMemoryStore::new()).expect("engine");
        let files = vec![
            candidate("green.png", 1),
            candidate("red.png", 1),
            candidate("blue.png", 1),
            candidate("corrupt.png", 1),
        ];

        let mut decode_calls = 0usize;
        let report = engine
            .search(
                &SearchQuery::Text(vec!["a bright red square".into()]),
                &files,
                &SearchOptions {
                    threshold: Some(0.80),
                    ..SearchOptions::default()
                },
                |c| {
                    decode_calls += 1;
                    match c.display_path.to_str() {
                        Some("red.png") => Ok(solid([240, 10, 10])),
                        Some("green.png") => Ok(solid([10, 240, 10])),
                        Some("blue.png") => Ok(solid([10, 10, 240])),
                        _ => Err("corrupt header".into()),
                    }
                },
            )
            .expect("search");

        assert_eq!(decode_calls, 4);
        assert_eq!(report.stats.newly_embedded, 3);
        assert_eq!(report.stats.skipped_unreadable, 1);
        assert_eq!(report.warnings.len(), 1);
        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].path, PathBuf::from("red.png"));

        // Second search should hit the cache for all 4 files (including corrupt negative cache).
        let mut second_decodes = 0usize;
        let second = engine
            .search(
                &SearchQuery::Text(vec!["blue".into()]),
                &files,
                &SearchOptions {
                    threshold: Some(0.80),
                    ..SearchOptions::default()
                },
                |_| {
                    second_decodes += 1;
                    Err("should not decode on cache hit".into())
                },
            )
            .expect("cached search");

        assert_eq!(second_decodes, 0);
        assert_eq!(second.stats.cache_hits, 4);
        assert_eq!(second.matches.len(), 1);
        assert_eq!(second.matches[0].path, PathBuf::from("blue.png"));
    }

    #[test]
    fn supports_image_to_image_and_invert_and_max_count() {
        let mut engine =
            SearchEngine::new(FakeEmbedder::default(), InMemoryStore::new()).expect("engine");
        let files = vec![
            candidate("red.png", 1),
            candidate("green.png", 1),
            candidate("blue.png", 1),
        ];

        let report = engine
            .search(
                &SearchQuery::Image(solid([15, 230, 20])),
                &files,
                &SearchOptions {
                    threshold: Some(0.95),
                    max_count: Some(1),
                    ..SearchOptions::default()
                },
                |c| match c.display_path.to_str() {
                    Some("red.png") => Ok(solid([240, 10, 10])),
                    Some("green.png") => Ok(solid([10, 240, 10])),
                    _ => Ok(solid([10, 10, 240])),
                },
            )
            .expect("image query");

        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].path, PathBuf::from("green.png"));

        let inverted = engine
            .search(
                &SearchQuery::Text(vec!["green".into()]),
                &files,
                &SearchOptions {
                    threshold: Some(0.80),
                    invert: true,
                    sort: SortOrder::Path,
                    ..SearchOptions::default()
                },
                |_| unreachable!("cached"),
            )
            .expect("inverted");

        let paths: Vec<_> = inverted.matches.iter().map(|h| h.path.clone()).collect();
        assert_eq!(
            paths,
            vec![PathBuf::from("blue.png"), PathBuf::from("red.png")]
        );
    }

    #[test]
    fn model_change_invalidates_store() {
        let mut store = InMemoryStore::new();
        let mut engine = SearchEngine::new(FakeEmbedder::new("model-a"), store).expect("a");
        let files = vec![candidate("red.png", 1)];
        let (stats, _) = engine
            .index_candidates(&files, 4, |_| Ok(solid([255, 0, 0])))
            .expect("index");
        assert_eq!(stats.newly_embedded, 1);

        store = engine.store;
        assert_eq!(store.len(), 1);

        let engine_b = SearchEngine::new(FakeEmbedder::new("model-b"), store).expect("b");
        assert!(engine_b.store().is_empty());
    }
}
