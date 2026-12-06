use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use rusqlite::{Connection, ErrorCode, OptionalExtension, TransactionBehavior, params};

use crate::error::{Result, VgrepError};
use crate::fetch::vgrep_home;
use crate::ocr::{CachedOcrEntry, OCR_PREPROCESS_VERSION, OcrStore};

const META_MODEL_ID: &str = "ocr_model_id";
const META_PREPROCESS_VERSION: &str = "ocr_preprocess_version";

const BUSY_RETRY_ATTEMPTS: usize = 20;
const BUSY_RETRY_BASE_MS: u64 = 10;

const SCHEMA_SQL: &str = r"
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ocr_files (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime INTEGER NOT NULL,
    status INTEGER NOT NULL,
    text TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS ocr_fts USING fts5(
    text,
    content='ocr_files',
    content_rowid='doc_id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS ocr_files_ai AFTER INSERT ON ocr_files
WHEN new.status = 1 AND new.text IS NOT NULL
BEGIN
    INSERT INTO ocr_fts(rowid, text) VALUES (new.doc_id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS ocr_files_ad AFTER DELETE ON ocr_files
WHEN old.status = 1 AND old.text IS NOT NULL
BEGIN
    INSERT INTO ocr_fts(ocr_fts, rowid, text) VALUES ('delete', old.doc_id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS ocr_files_au AFTER UPDATE ON ocr_files
BEGIN
    INSERT INTO ocr_fts(ocr_fts, rowid, text)
    SELECT 'delete', old.doc_id, old.text
    WHERE old.status = 1 AND old.text IS NOT NULL;
    INSERT INTO ocr_fts(rowid, text)
    SELECT new.doc_id, new.text
    WHERE new.status = 1 AND new.text IS NOT NULL;
END;
";

#[derive(Debug)]
pub struct SqliteOcrStore {
    conn: Connection,
}

impl SqliteOcrStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| VgrepError::io(parent, e))?;
            }
        }
        let conn = Connection::open(path).map_err(store_err)?;
        configure_connection(&conn, true)?;
        Ok(Self { conn })
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().map_err(store_err)?;
        configure_connection(&conn, false)?;
        Ok(Self { conn })
    }

    pub fn fts_match_paths(&self, fts_query: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT f.path FROM ocr_fts
                 JOIN ocr_files f ON f.doc_id = ocr_fts.rowid
                 WHERE ocr_fts MATCH ?1 AND f.status = 1
                 ORDER BY bm25(ocr_fts)",
            )
            .map_err(store_err)?;
        let rows = stmt
            .query_map(params![fts_query], |row| row.get::<_, String>(0))
            .map_err(store_err)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(store_err)?);
        }
        Ok(out)
    }
}

pub fn default_ocr_cache_path() -> Result<PathBuf> {
    Ok(vgrep_home()?.join("ocr.sqlite"))
}

impl OcrStore for SqliteOcrStore {
    fn ensure_model(&mut self, model_id: &str) -> Result<()> {
        let expected_preprocess = OCR_PREPROCESS_VERSION.to_string();
        retry_on_busy(|| {
            let tx = self
                .conn
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            let current_model = read_meta(&tx, META_MODEL_ID)?;
            let current_preprocess = read_meta(&tx, META_PREPROCESS_VERSION)?;
            if current_model.as_deref() != Some(model_id)
                || current_preprocess.as_deref() != Some(expected_preprocess.as_str())
            {
                tx.execute("DELETE FROM ocr_files", [])?;
                tx.execute("INSERT INTO ocr_fts(ocr_fts) VALUES('rebuild')", [])?;
                write_meta(&tx, META_MODEL_ID, model_id)?;
                write_meta(&tx, META_PREPROCESS_VERSION, &expected_preprocess)?;
            }
            tx.commit()?;
            Ok(())
        })
        .map_err(store_err)
    }

    fn get(&self, key: &str, size: u64, mtime_ns: i64) -> Result<Option<CachedOcrEntry>> {
        let size_i64 = i64::try_from(size)
            .map_err(|_| VgrepError::Store(format!("file size exceeds i64::MAX: {size}")))?;
        let row = self
            .conn
            .query_row(
                "SELECT size, mtime, status, text FROM ocr_files WHERE path = ?1",
                params![key],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, Option<String>>(3)?,
                    ))
                },
            )
            .optional()
            .map_err(store_err)?;

        let Some((stored_size, stored_mtime, status, text)) = row else {
            return Ok(None);
        };
        if stored_size != size_i64 || stored_mtime != mtime_ns {
            return Ok(None);
        }

        let resolved_text = if status == 1 {
            Some(text.unwrap_or_default())
        } else {
            None
        };
        Ok(Some(CachedOcrEntry {
            size,
            mtime_ns,
            text: resolved_text,
        }))
    }

    fn put_batch(&mut self, entries: &[(String, CachedOcrEntry)]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut prepared = Vec::with_capacity(entries.len());
        for (key, entry) in entries {
            let size_i64 = i64::try_from(entry.size).map_err(|_| {
                VgrepError::Store(format!("file size exceeds i64::MAX: {}", entry.size))
            })?;
            let status: i64 = i64::from(entry.text.is_some());
            prepared.push((
                key.as_str(),
                size_i64,
                entry.mtime_ns,
                status,
                entry.text.as_deref(),
            ));
        }

        retry_on_busy(|| {
            let tx = self
                .conn
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            {
                let mut stmt = tx.prepare_cached(
                    "INSERT INTO ocr_files (path, size, mtime, status, text)
                     VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(path) DO UPDATE SET
                         size = excluded.size,
                         mtime = excluded.mtime,
                         status = excluded.status,
                         text = excluded.text",
                )?;
                for &(key, size_i64, mtime_ns, status, text) in &prepared {
                    stmt.execute(params![key, size_i64, mtime_ns, status, text])?;
                }
            }
            tx.commit()?;
            Ok(())
        })
        .map_err(store_err)
    }
}

fn configure_connection(conn: &Connection, enable_wal: bool) -> Result<()> {
    conn.busy_timeout(Duration::from_secs(10))
        .map_err(store_err)?;
    if enable_wal {
        retry_on_busy(|| {
            let mode: String = conn.pragma_query_value(None, "journal_mode", |r| r.get(0))?;
            if !mode.eq_ignore_ascii_case("wal") {
                conn.pragma_update(None, "journal_mode", "WAL")?;
            }
            conn.pragma_update(None, "synchronous", "NORMAL")?;
            Ok(())
        })
        .map_err(store_err)?;
    }
    retry_on_busy(|| {
        conn.execute_batch(SCHEMA_SQL)?;
        Ok(())
    })
    .map_err(store_err)?;
    Ok(())
}

fn read_meta(conn: &Connection, key: &str) -> rusqlite::Result<Option<String>> {
    conn.query_row(
        "SELECT value FROM meta WHERE key = ?1",
        params![key],
        |row| row.get(0),
    )
    .optional()
}

fn write_meta(conn: &Connection, key: &str, value: &str) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![key, value],
    )?;
    Ok(())
}

fn retry_on_busy<T, F>(mut op: F) -> rusqlite::Result<T>
where
    F: FnMut() -> rusqlite::Result<T>,
{
    let mut attempt = 0;
    loop {
        match op() {
            Ok(val) => return Ok(val),
            Err(err) if is_busy_error(&err) && attempt < BUSY_RETRY_ATTEMPTS => {
                attempt += 1;
                thread::sleep(Duration::from_millis(BUSY_RETRY_BASE_MS * attempt as u64));
            }
            Err(err) => return Err(err),
        }
    }
}

fn is_busy_error(err: &rusqlite::Error) -> bool {
    matches!(
        err.sqlite_error_code(),
        Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
    )
}

fn store_err(err: impl std::fmt::Display) -> VgrepError {
    VgrepError::Store(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_ocr_store_supports_fts5_cache_invalidation_and_negative_entries() {
        let mut store = SqliteOcrStore::open_in_memory().expect("open");
        store.ensure_model("ocrs-v1").expect("model");
        store
            .put_batch(&[
                (
                    "/a.png".into(),
                    CachedOcrEntry {
                        size: 100,
                        mtime_ns: 10,
                        text: Some("connection refused on port 8080".into()),
                    },
                ),
                (
                    "/b.png".into(),
                    CachedOcrEntry {
                        size: 200,
                        mtime_ns: 20,
                        text: None,
                    },
                ),
            ])
            .expect("put");

        let hit = store.get("/a.png", 100, 10).expect("get").expect("hit");
        assert_eq!(hit.text.as_deref(), Some("connection refused on port 8080"));
        assert!(store.get("/a.png", 101, 10).expect("stale").is_none());

        let neg = store.get("/b.png", 200, 20).expect("neg").expect("entry");
        assert!(neg.text.is_none());

        let fts_hits = store.fts_match_paths("connection").expect("fts");
        assert_eq!(fts_hits, vec!["/a.png".to_owned()]);

        store.ensure_model("ocrs-v2").expect("reset");
        assert!(store.get("/a.png", 100, 10).expect("cleared").is_none());
        assert_eq!(
            store.fts_match_paths("connection").expect("fts empty"),
            Vec::<String>::new()
        );
    }
}
