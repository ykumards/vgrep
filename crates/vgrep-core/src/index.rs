use crate::error::Result;

#[derive(Debug, Clone, PartialEq)]
pub struct CachedEntry {
    pub size: u64,
    pub mtime_ns: i64,
    pub embedding: Option<Vec<f32>>,
}

pub trait EmbeddingStore {
    fn ensure_model(&mut self, model_id: &str, embedding_dim: usize) -> Result<()>;

    fn get(&self, canonical_key: &str) -> Result<Option<CachedEntry>>;

    fn put_batch(&mut self, entries: &[(String, CachedEntry)]) -> Result<()>;
}

#[cfg(any(test, feature = "test-doubles"))]
#[derive(Debug, Default)]
pub struct InMemoryStore {
    model_id: Option<String>,
    embedding_dim: usize,
    rows: std::collections::HashMap<String, CachedEntry>,
}

#[cfg(any(test, feature = "test-doubles"))]
impl InMemoryStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

#[cfg(any(test, feature = "test-doubles"))]
impl EmbeddingStore for InMemoryStore {
    fn ensure_model(&mut self, model_id: &str, embedding_dim: usize) -> Result<()> {
        if self.model_id.as_deref() != Some(model_id) || self.embedding_dim != embedding_dim {
            self.rows.clear();
            self.model_id = Some(model_id.to_owned());
            self.embedding_dim = embedding_dim;
        }
        Ok(())
    }

    fn get(&self, canonical_key: &str) -> Result<Option<CachedEntry>> {
        Ok(self.rows.get(canonical_key).cloned())
    }

    fn put_batch(&mut self, entries: &[(String, CachedEntry)]) -> Result<()> {
        for (key, entry) in entries {
            self.rows.insert(key.clone(), entry.clone());
        }
        Ok(())
    }
}
