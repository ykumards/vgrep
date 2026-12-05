use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rusqlite::{
    Connection, ErrorCode, OptionalExtension, Transaction, TransactionBehavior, params,
};

use crate::error::{Result, VgrepError};
use crate::index::{CachedEntry, EmbeddingStore};

const BUSY_TIMEOUT: Duration = Duration::from_millis(10_000);
const INITIAL_RETRY_BACKOFF: Duration = Duration::from_millis(2);
const MAX_RETRY_BACKOFF: Duration = Duration::from_millis(50);

#[derive(Debug)]
pub struct SqliteStore {
    conn: Connection,
    model_id: Option<String>,
    embedding_dim: usize,
}

impl SqliteStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|err| VgrepError::io(parent, err))?;
            }
        }
        let mut conn = retry_on_busy(|| Connection::open(path))?;
        init_connection(&mut conn)?;
        Ok(Self {
            conn,
            model_id: None,
            embedding_dim: 0,
        })
    }

    pub fn open_in_memory() -> Result<Self> {
        let mut conn = retry_on_busy(Connection::open_in_memory)?;
        init_connection(&mut conn)?;
        Ok(Self {
            conn,
            model_id: None,
            embedding_dim: 0,
        })
    }

    pub fn open_default() -> Result<Self> {
        let path = default_cache_path()?;
        Self::open(&path)
    }

    #[must_use]
    pub fn connection(&self) -> &Connection {
        &self.conn
    }
}

pub fn default_cache_path() -> Result<PathBuf> {
    if let Some(vgrep_home) = std::env::var_os("VGREP_HOME") {
        if !vgrep_home.is_empty() {
            return Ok(PathBuf::from(vgrep_home).join("index.sqlite"));
        }
    }
    if let Some(xdg_cache) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg_cache.is_empty() {
            return Ok(PathBuf::from(xdg_cache).join("vgrep").join("index.sqlite"));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return Ok(PathBuf::from(home)
                .join(".cache")
                .join("vgrep")
                .join("index.sqlite"));
        }
    }
    Err(VgrepError::Store(
        "cannot determine cache path: VGREP_HOME, XDG_CACHE_HOME, and HOME are unset".into(),
    ))
}

impl EmbeddingStore for SqliteStore {
    fn ensure_model(&mut self, model_id: &str, embedding_dim: usize) -> Result<()> {
        if model_id.is_empty() || embedding_dim == 0 {
            return Err(VgrepError::InvalidInput(
                "model_id must be non-empty and embedding_dim must be positive".into(),
            ));
        }

        let expected_dim = embedding_dim.to_string();
        let expected_preprocess = crate::PREPROCESS_VERSION.to_string();

        retry_on_busy(|| {
            let tx = self
                .conn
                .transaction_with_behavior(TransactionBehavior::Immediate)?;

            let stored_model = read_meta(&tx, "model_id")?;
            let stored_dim = read_meta(&tx, "embedding_dim")?;
            let stored_preprocess = read_meta(&tx, "preprocess_version")?;

            if stored_model.as_deref() != Some(model_id)
                || stored_dim.as_deref() != Some(expected_dim.as_str())
                || stored_preprocess.as_deref() != Some(expected_preprocess.as_str())
            {
                tx.execute("DELETE FROM images", [])?;
                write_meta(&tx, "model_id", model_id)?;
                write_meta(&tx, "embedding_dim", &expected_dim)?;
                write_meta(&tx, "preprocess_version", &expected_preprocess)?;
            }

            tx.commit()
        })?;

        self.model_id = Some(model_id.to_owned());
        self.embedding_dim = embedding_dim;
        Ok(())
    }

    fn get(&self, canonical_key: &str) -> Result<Option<CachedEntry>> {
        let row: Option<(i64, i64, Option<Vec<u8>>)> = retry_on_busy(|| {
            let mut stmt = self
                .conn
                .prepare_cached("SELECT size, mtime, embedding FROM images WHERE path = ?1")?;
            stmt.query_row([canonical_key], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
                .optional()
        })?;

        let Some((raw_size, mtime_ns, maybe_blob)) = row else {
            return Ok(None);
        };
        let Ok(size) = u64::try_from(raw_size) else {
            return Ok(None);
        };

        let Some(blob) = maybe_blob else {
            return Ok(Some(CachedEntry {
                size,
                mtime_ns,
                embedding: None,
            }));
        };

        if !blob.len().is_multiple_of(4)
            || (self.embedding_dim > 0 && blob.len() != self.embedding_dim * 4)
        {
            return Ok(None);
        }

        let mut embedding = Vec::with_capacity(blob.len() / 4);
        for chunk in blob.chunks_exact(4) {
            embedding.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        Ok(Some(CachedEntry {
            size,
            mtime_ns,
            embedding: Some(embedding),
        }))
    }

    fn put_batch(&mut self, entries: &[(String, CachedEntry)]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        if self.embedding_dim == 0 {
            return Err(VgrepError::Store(
                "ensure_model must be called before put_batch".into(),
            ));
        }

        let mut prepared_rows = Vec::with_capacity(entries.len());
        for (key, entry) in entries {
            let size_i64 = i64::try_from(entry.size).map_err(|_| {
                VgrepError::InvalidInput("cached file size exceeds i64::MAX".into())
            })?;
            if let Some(vec) = &entry.embedding {
                if vec.len() != self.embedding_dim {
                    return Err(VgrepError::InvalidInput(format!(
                        "embedding length {} does not match store dimension {}",
                        vec.len(),
                        self.embedding_dim
                    )));
                }
            }
            let blob = entry.embedding.as_deref().map(encode_f32_le);
            prepared_rows.push((key.as_str(), size_i64, entry.mtime_ns, blob));
        }

        retry_on_busy(|| {
            let tx = self
                .conn
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            {
                let mut stmt = tx.prepare_cached(
                    "INSERT OR REPLACE INTO images (path, size, mtime, embedding) VALUES (?1, ?2, ?3, ?4)",
                )?;
                for (key, size_i64, mtime_ns, blob) in &prepared_rows {
                    stmt.execute(params![key, size_i64, mtime_ns, blob.as_deref()])?;
                }
            }
            tx.commit()
        })
    }
}

fn init_connection(conn: &mut Connection) -> Result<()> {
    conn.busy_timeout(BUSY_TIMEOUT).map_store()?;
    retry_on_busy(|| {
        let mode: String = conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
        let trimmed = mode.trim();
        if !trimmed.eq_ignore_ascii_case("wal") && !trimmed.eq_ignore_ascii_case("memory") {
            conn.pragma_update(None, "journal_mode", "WAL")?;
        }
        conn.execute_batch("PRAGMA synchronous = NORMAL;")?;
        if !has_table(conn, "meta")? || !has_table(conn, "images")? {
            create_schema(conn)?;
        }
        Ok(())
    })
}

fn has_table(conn: &Connection, table_name: &str) -> std::result::Result<bool, rusqlite::Error> {
    conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [table_name],
        |_| Ok(()),
    )
    .optional()
    .map(|found| found.is_some())
}

fn create_schema(conn: &mut Connection) -> std::result::Result<(), rusqlite::Error> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute_batch(
        "CREATE TABLE IF NOT EXISTS meta (
             key TEXT PRIMARY KEY,
             value TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS images (
             path TEXT PRIMARY KEY,
             size INTEGER NOT NULL,
             mtime INTEGER NOT NULL,
             embedding BLOB
         ) WITHOUT ROWID;",
    )?;
    tx.commit()
}

fn is_sqlite_busy(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(ffi_err, _)
            if matches!(
                ffi_err.code,
                ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked
            )
    )
}

fn retry_on_busy<T, F>(mut op: F) -> Result<T>
where
    F: FnMut() -> std::result::Result<T, rusqlite::Error>,
{
    let deadline = Instant::now() + BUSY_TIMEOUT;
    let mut backoff = INITIAL_RETRY_BACKOFF;
    loop {
        match op() {
            Ok(value) => return Ok(value),
            Err(err) if is_sqlite_busy(&err) => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(VgrepError::Store(err.to_string()));
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(backoff.min(remaining));
                backoff = (backoff * 2).min(MAX_RETRY_BACKOFF);
            }
            Err(err) => return Err(VgrepError::Store(err.to_string())),
        }
    }
}

fn read_meta(
    tx: &Transaction<'_>,
    key: &str,
) -> std::result::Result<Option<String>, rusqlite::Error> {
    tx.query_row("SELECT value FROM meta WHERE key = ?1", [key], |row| {
        row.get(0)
    })
    .optional()
}

fn write_meta(
    tx: &Transaction<'_>,
    key: &str,
    value: &str,
) -> std::result::Result<(), rusqlite::Error> {
    tx.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
        params![key, value],
    )?;
    Ok(())
}

fn encode_f32_le(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

trait SqliteResultExt<T> {
    fn map_store(self) -> Result<T>;
}

impl<T> SqliteResultExt<T> for std::result::Result<T, rusqlite::Error> {
    fn map_store(self) -> Result<T> {
        self.map_err(|err| VgrepError::Store(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn wal_mode_is_enabled_on_disk_store() {
        let tmp = TempDir::new().expect("tempdir");
        let db_path = tmp.path().join("nested").join("index.sqlite");
        let store = SqliteStore::open(&db_path).expect("open");
        let mode: String = store
            .connection()
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .expect("journal_mode");
        assert_eq!(mode.to_ascii_lowercase(), "wal");
    }

    #[test]
    fn corrupt_blob_length_returns_ok_none_instead_of_error() {
        let mut store = SqliteStore::open_in_memory().expect("mem");
        store.ensure_model("m1", 4).expect("ensure");
        store
            .connection()
            .execute(
                "INSERT INTO images (path, size, mtime, embedding) VALUES (?1, ?2, ?3, ?4)",
                params!["/tmp/a.png", 10_i64, 99_i64, vec![1_u8, 2, 3]],
            )
            .expect("insert corrupt");
        assert_eq!(store.get("/tmp/a.png").expect("get"), None);
    }

    #[test]
    fn preprocess_version_mismatch_invalidates_cached_rows() {
        let tmp = TempDir::new().expect("tempdir");
        let db_path = tmp.path().join("index.sqlite");
        {
            let mut store = SqliteStore::open(&db_path).expect("open");
            store.ensure_model("m1", 2).expect("ensure");
            store
                .put_batch(&[(
                    "/tmp/a.png".into(),
                    CachedEntry {
                        size: 10,
                        mtime_ns: 20,
                        embedding: Some(vec![0.5, -0.5]),
                    },
                )])
                .expect("put");
            store
                .connection()
                .execute(
                    "UPDATE meta SET value = '0' WHERE key = 'preprocess_version'",
                    [],
                )
                .expect("tamper preprocess_version");
        }

        let mut reopened = SqliteStore::open(&db_path).expect("reopen");
        reopened.ensure_model("m1", 2).expect("re-ensure");
        assert_eq!(reopened.get("/tmp/a.png").expect("get"), None);
    }

    #[test]
    fn concurrent_open_on_brand_new_database_succeeds_without_busy_errors() {
        const THREADS: u32 = 12;
        const ROUNDS: usize = 5;

        for round in 0..ROUNDS {
            let tmp = TempDir::new().expect("tempdir");
            let db_path = tmp
                .path()
                .join(format!("round-{round}"))
                .join("index.sqlite");
            let barrier = Arc::new(Barrier::new(THREADS as usize));
            let mut handles = Vec::with_capacity(THREADS as usize);

            for tid in 0..THREADS {
                let db_path = db_path.clone();
                let barrier = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    barrier.wait();
                    let mut store = SqliteStore::open(&db_path).expect("concurrent open");
                    store
                        .ensure_model("concurrent-model", 4)
                        .expect("concurrent ensure_model");
                    let key = format!("/tmp/img-{tid}.png");
                    let entry = CachedEntry {
                        size: 100 + u64::from(tid),
                        mtime_ns: 2000 + i64::from(tid),
                        embedding: Some(vec![tid as f32, 1.0, 2.0, 3.0]),
                    };
                    store
                        .put_batch(&[(key.clone(), entry.clone())])
                        .expect("concurrent put_batch");
                    assert_eq!(store.get(&key).expect("concurrent get"), Some(entry));
                }));
            }

            for handle in handles {
                handle.join().expect("thread join");
            }

            let mut verifier = SqliteStore::open(&db_path).expect("verify open");
            verifier
                .ensure_model("concurrent-model", 4)
                .expect("verify ensure");
            let mode: String = verifier
                .connection()
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .expect("journal_mode");
            assert_eq!(mode.to_ascii_lowercase(), "wal");
            for tid in 0..THREADS {
                let key = format!("/tmp/img-{tid}.png");
                let loaded = verifier.get(&key).expect("verify get").expect("present");
                assert_eq!(loaded.size, 100 + u64::from(tid));
                assert_eq!(loaded.embedding, Some(vec![tid as f32, 1.0, 2.0, 3.0]));
            }
        }
    }

    #[test]
    fn concurrent_open_on_existing_wal_database_succeeds_without_busy_errors() {
        const THREADS: u32 = 12;

        let tmp = TempDir::new().expect("tempdir");
        let db_path = tmp.path().join("index.sqlite");
        let seed_key = "/tmp/seed.png".to_owned();
        let seed_entry = CachedEntry {
            size: 42,
            mtime_ns: 99,
            embedding: Some(vec![0.1, 0.2, 0.3, 0.4]),
        };

        {
            let mut store = SqliteStore::open(&db_path).expect("seed open");
            store
                .ensure_model("concurrent-model", 4)
                .expect("seed ensure");
            store
                .put_batch(&[(seed_key.clone(), seed_entry.clone())])
                .expect("seed put");
        }

        let barrier = Arc::new(Barrier::new(THREADS as usize));
        let mut handles = Vec::with_capacity(THREADS as usize);

        for tid in 0..THREADS {
            let db_path = db_path.clone();
            let seed_key = seed_key.clone();
            let seed_entry = seed_entry.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                let mut store = SqliteStore::open(&db_path).expect("concurrent open");
                store
                    .ensure_model("concurrent-model", 4)
                    .expect("concurrent ensure_model");
                assert_eq!(store.get(&seed_key).expect("seed get"), Some(seed_entry));
                let key = format!("/tmp/worker-{tid}.png");
                let entry = CachedEntry {
                    size: 500 + u64::from(tid),
                    mtime_ns: 6000 + i64::from(tid),
                    embedding: Some(vec![0.5, tid as f32, -0.5, 1.0]),
                };
                store
                    .put_batch(&[(key.clone(), entry.clone())])
                    .expect("worker put_batch");
                assert_eq!(store.get(&key).expect("worker get"), Some(entry));
            }));
        }

        for handle in handles {
            handle.join().expect("thread join");
        }

        let mut verifier = SqliteStore::open(&db_path).expect("verify open");
        verifier
            .ensure_model("concurrent-model", 4)
            .expect("verify ensure");
        assert_eq!(
            verifier.get(&seed_key).expect("seed verify"),
            Some(seed_entry)
        );
        for tid in 0..THREADS {
            let key = format!("/tmp/worker-{tid}.png");
            assert!(verifier.get(&key).expect("worker verify").is_some());
        }
    }
}
