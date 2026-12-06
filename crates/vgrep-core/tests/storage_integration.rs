use std::fs::{self, OpenOptions};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, SystemTime};

use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};
use tempfile::TempDir;
use vgrep_core::{
    CandidateFile, DecodedImage, Embedder, EmbeddingStore, ModelInfo, Result, SIGLIP2_IMAGE_SIZE,
    SearchEngine, SearchOptions, SearchQuery, SqliteStore, VgrepError, WalkOptions,
    decode_image_bytes, decode_image_file, l2_normalize, preprocess_siglip2, resize_thumbnail,
    walk_candidates,
};

#[derive(Debug, Clone)]
struct ColorEmbedder {
    info: ModelInfo,
}

impl ColorEmbedder {
    fn new(id: &str, embedding_dim: usize) -> Self {
        Self {
            info: ModelInfo {
                id: id.to_owned(),
                embedding_dim,
                image_size: 16,
                default_threshold: 0.75,
            },
        }
    }
}

impl Embedder for ColorEmbedder {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let lower = text.to_ascii_lowercase();
        let mut vec = vec![0.05_f32; self.info.embedding_dim];
        if lower.contains("red") && self.info.embedding_dim > 0 {
            vec[0] += 1.0;
        }
        if lower.contains("green") && self.info.embedding_dim > 1 {
            vec[1] += 1.0;
        }
        if lower.contains("blue") && self.info.embedding_dim > 2 {
            vec[2] += 1.0;
        }
        l2_normalize(&mut vec)?;
        Ok(vec)
    }

    fn embed_images(&self, images: &[DecodedImage]) -> Result<Vec<Vec<f32>>> {
        images
            .iter()
            .map(|img| {
                let count = (img.rgb.len() / 3).max(1) as f32;
                let mut sums = [0.0_f32; 3];
                for px in img.rgb.chunks_exact(3) {
                    sums[0] += f32::from(px[0]) / 255.0;
                    sums[1] += f32::from(px[1]) / 255.0;
                    sums[2] += f32::from(px[2]) / 255.0;
                }
                let mut vec = vec![0.01_f32; self.info.embedding_dim];
                if self.info.embedding_dim > 0 {
                    vec[0] += sums[0] / count;
                }
                if self.info.embedding_dim > 1 {
                    vec[1] += sums[1] / count;
                }
                if self.info.embedding_dim > 2 {
                    vec[2] += sums[2] / count;
                }
                l2_normalize(&mut vec)?;
                Ok(vec)
            })
            .collect()
    }
}

fn write_solid_image(path: &Path, rgb: [u8; 3], width: u32, height: u32, fmt: ImageFormat) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    let mut data = Vec::with_capacity((width * height * 3) as usize);
    for _ in 0..(width * height) {
        data.extend_from_slice(&rgb);
    }
    let buf = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width, height, data).expect("rgb buf");
    let mut bytes = Vec::new();
    DynamicImage::ImageRgb8(buf)
        .write_to(&mut Cursor::new(&mut bytes), fmt)
        .expect("encode");
    fs::write(path, bytes).expect("write image");
}

fn bump_mtime(path: &Path, seconds_ahead: u64) {
    let file = OpenOptions::new().write(true).open(path).expect("open");
    let future = SystemTime::now() + Duration::from_secs(seconds_ahead);
    file.set_modified(future).expect("set_modified");
}

fn decode_candidate(candidate: &CandidateFile) -> std::result::Result<DecodedImage, String> {
    decode_image_file(&candidate.display_path).map_err(|err| err.to_string())
}

fn search_options(threshold: f32) -> SearchOptions {
    SearchOptions {
        threshold: Some(threshold),
        ..SearchOptions::default()
    }
}

#[test]
fn sqlite_wal_cache_hits_and_size_mtime_invalidation() {
    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path().join("images");
    let db_path = tmp.path().join("cache").join("index.sqlite");

    let red_path = root.join("red.png");
    let green_path = root.join("sub").join("green.jpg");
    let ignored_dir_img = root.join("ignored_dir").join("blue.png");

    write_solid_image(&red_path, [245, 10, 10], 8, 8, ImageFormat::Png);
    write_solid_image(&green_path, [10, 245, 10], 8, 8, ImageFormat::Jpeg);
    write_solid_image(&ignored_dir_img, [10, 10, 245], 8, 8, ImageFormat::Png);
    fs::write(root.join("readme.txt"), b"not an image").expect("write txt");

    let walk_opts = WalkOptions {
        recursive: true,
        exclude_dir: vec!["ignored_dir".into()],
        ..WalkOptions::default()
    };
    let walk_1 = walk_candidates(std::slice::from_ref(&root), &walk_opts).expect("walk");
    assert_eq!(walk_1.candidates.len(), 2);

    {
        let store = SqliteStore::open(&db_path).expect("open sqlite");
        let mode: String = store
            .connection()
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .expect("journal_mode");
        assert_eq!(mode.to_ascii_lowercase(), "wal");

        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let report = engine
            .search(
                &SearchQuery::Text(vec!["red".into()]),
                &walk_1.candidates,
                &search_options(0.80),
                decode_candidate,
            )
            .expect("pass 1");

        assert_eq!(report.stats.cache_hits, 0);
        assert_eq!(report.stats.newly_embedded, 2);
        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].path, red_path);
    }

    {
        let store = SqliteStore::open(&db_path).expect("reopen");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let decode_calls = AtomicUsize::new(0);
        let report = engine
            .search(
                &SearchQuery::Text(vec!["green".into()]),
                &walk_1.candidates,
                &search_options(0.80),
                |_| {
                    decode_calls.fetch_add(1, Ordering::SeqCst);
                    Err("decode closure must not run on cache hits".into())
                },
            )
            .expect("pass 2");

        assert_eq!(decode_calls.load(Ordering::SeqCst), 0);
        assert_eq!(report.stats.cache_hits, 2);
        assert_eq!(report.stats.newly_embedded, 0);
        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].path, green_path);
    }

    write_solid_image(&red_path, [10, 10, 245], 16, 12, ImageFormat::Png);
    let walk_2 = walk_candidates(std::slice::from_ref(&root), &walk_opts).expect("walk");
    {
        let store = SqliteStore::open(&db_path).expect("reopen");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let report = engine
            .search(
                &SearchQuery::Text(vec!["blue".into()]),
                &walk_2.candidates,
                &search_options(0.80),
                decode_candidate,
            )
            .expect("size invalidation");

        assert_eq!(report.stats.cache_hits, 1);
        assert_eq!(report.stats.newly_embedded, 1);
        assert_eq!(report.matches[0].path, red_path);
    }

    bump_mtime(&green_path, 30);
    let walk_3 = walk_candidates(std::slice::from_ref(&root), &walk_opts).expect("walk");
    {
        let store = SqliteStore::open(&db_path).expect("reopen");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let report = engine
            .search(
                &SearchQuery::Text(vec!["green".into()]),
                &walk_3.candidates,
                &search_options(0.80),
                decode_candidate,
            )
            .expect("mtime invalidation");

        assert_eq!(report.stats.cache_hits, 1);
        assert_eq!(report.stats.newly_embedded, 1);
        assert_eq!(report.matches[0].path, green_path);
    }
}

#[test]
fn negative_caching_persists_until_corrupt_file_is_repaired() {
    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path().join("images");
    let db_path = tmp.path().join("index.sqlite");
    let valid_path = root.join("green.png");
    let corrupt_path = root.join("broken.png");

    write_solid_image(&valid_path, [10, 245, 10], 8, 8, ImageFormat::Png);
    fs::write(&corrupt_path, b"corrupt-png-bytes").expect("write corrupt");

    let walk_opts = WalkOptions {
        recursive: true,
        ..WalkOptions::default()
    };
    let walk_1 = walk_candidates(std::slice::from_ref(&root), &walk_opts).expect("walk");
    assert_eq!(walk_1.candidates.len(), 2);

    {
        let store = SqliteStore::open(&db_path).expect("open");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let report = engine
            .search(
                &SearchQuery::Text(vec!["green".into()]),
                &walk_1.candidates,
                &search_options(0.80),
                decode_candidate,
            )
            .expect("pass 1");
        assert_eq!(report.stats.newly_embedded, 1);
        assert_eq!(report.stats.skipped_unreadable, 1);
        assert_eq!(report.warnings.len(), 1);
    }

    {
        let store = SqliteStore::open(&db_path).expect("reopen");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let decode_calls = AtomicUsize::new(0);
        let report = engine
            .search(
                &SearchQuery::Text(vec!["green".into()]),
                &walk_1.candidates,
                &search_options(0.80),
                |_| {
                    decode_calls.fetch_add(1, Ordering::SeqCst);
                    Err("must not re-decode negative cached entry".into())
                },
            )
            .expect("pass 2");
        assert_eq!(decode_calls.load(Ordering::SeqCst), 0);
        assert_eq!(report.stats.cache_hits, 2);
        assert_eq!(report.stats.skipped_unreadable, 1);
        assert_eq!(report.warnings, Vec::<String>::new());
    }

    write_solid_image(&corrupt_path, [245, 10, 10], 10, 10, ImageFormat::Png);
    bump_mtime(&corrupt_path, 45);
    let walk_2 = walk_candidates(std::slice::from_ref(&root), &walk_opts).expect("walk");
    {
        let store = SqliteStore::open(&db_path).expect("reopen");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let report = engine
            .search(
                &SearchQuery::Text(vec!["red".into()]),
                &walk_2.candidates,
                &search_options(0.80),
                decode_candidate,
            )
            .expect("repair");
        assert_eq!(report.stats.cache_hits, 1);
        assert_eq!(report.stats.newly_embedded, 1);
        assert_eq!(report.stats.skipped_unreadable, 0);
        assert_eq!(report.matches.len(), 1);
        assert_eq!(report.matches[0].path, corrupt_path);
    }
}

#[test]
fn model_id_and_dimension_changes_atomically_clear_sqlite_cache() {
    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path().join("images");
    let db_path = tmp.path().join("index.sqlite");
    let img_path = root.join("red.png");
    write_solid_image(&img_path, [245, 10, 10], 8, 8, ImageFormat::Png);

    let walk = walk_candidates(
        &[root],
        &WalkOptions {
            recursive: true,
            ..WalkOptions::default()
        },
    )
    .expect("walk");

    {
        let store = SqliteStore::open(&db_path).expect("open");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-a", 4), store).expect("eng");
        let (stats, _) = engine
            .index_candidates(&walk.candidates, 4, decode_candidate)
            .expect("index");
        assert_eq!(stats.newly_embedded, 1);
    }

    {
        let store = SqliteStore::open(&db_path).expect("reopen");
        let mut engine = SearchEngine::new(ColorEmbedder::new("model-b", 4), store).expect("eng");
        let report = engine
            .search(
                &SearchQuery::Text(vec!["red".into()]),
                &walk.candidates,
                &SearchOptions::default(),
                decode_candidate,
            )
            .expect("model change");
        assert_eq!(report.stats.cache_hits, 0);
        assert_eq!(report.stats.newly_embedded, 1);
    }

    {
        let mut store = SqliteStore::open(&db_path).expect("reopen");
        store.ensure_model("model-b", 8).expect("dim change");
        let key = &walk.candidates[0].canonical_key;
        assert_eq!(store.get(key).expect("get"), None);
    }
}

#[test]
fn image_io_formats_preprocessing_and_thumbnails_work_end_to_end() {
    let tmp = TempDir::new().expect("tempdir");
    let formats = [
        ("a.jpg", ImageFormat::Jpeg),
        ("b.png", ImageFormat::Png),
        ("c.webp", ImageFormat::WebP),
        ("d.gif", ImageFormat::Gif),
        ("e.bmp", ImageFormat::Bmp),
        ("f.tiff", ImageFormat::Tiff),
    ];

    for (name, fmt) in formats {
        let path = tmp.path().join(name);
        write_solid_image(&path, [20, 200, 40], 12, 6, fmt);
        let decoded = decode_image_file(&path).expect("decode");
        assert_eq!((decoded.width, decoded.height), (12, 6));

        let tensor = preprocess_siglip2(&decoded, SIGLIP2_IMAGE_SIZE).expect("preprocess");
        assert_eq!(tensor.len(), 3 * 224 * 224);
        assert!(tensor.iter().all(|v| (-1.0..=1.0).contains(v)));

        let thumb = resize_thumbnail(&decoded, 6).expect("thumb");
        assert_eq!((thumb.width, thumb.height), (6, 3));
    }

    let err = decode_image_bytes(b"").expect_err("empty bytes");
    assert!(matches!(err, VgrepError::Image { .. }));
}

#[test]
fn walk_candidates_deduplicates_identical_explicit_and_discovered_files() {
    let tmp = TempDir::new().expect("tempdir");
    let img = tmp.path().join("photo.png");
    write_solid_image(&img, [100, 100, 100], 4, 4, ImageFormat::Png);

    let roots = vec![tmp.path().to_path_buf(), PathBuf::from(&img)];
    let report = walk_candidates(
        &roots,
        &WalkOptions {
            recursive: true,
            ..WalkOptions::default()
        },
    )
    .expect("walk");
    assert_eq!(report.candidates.len(), 1);
}

#[test]
fn concurrent_search_engines_share_sqlite_wal_store_without_locking() {
    const THREADS: usize = 8;

    let tmp = TempDir::new().expect("tempdir");
    let root = tmp.path().join("images");
    let db_path = tmp.path().join("shared").join("index.sqlite");
    let red_path = root.join("red.png");
    let green_path = root.join("green.png");
    write_solid_image(&red_path, [245, 10, 10], 8, 8, ImageFormat::Png);
    write_solid_image(&green_path, [10, 245, 10], 8, 8, ImageFormat::Png);

    let walk = walk_candidates(
        &[root],
        &WalkOptions {
            recursive: true,
            ..WalkOptions::default()
        },
    )
    .expect("walk");
    assert_eq!(walk.candidates.len(), 2);

    let barrier_new = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let db_path = db_path.clone();
        let candidates = walk.candidates.clone();
        let expected_path = red_path.clone();
        let barrier = Arc::clone(&barrier_new);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let store = SqliteStore::open(&db_path).expect("concurrent open brand-new");
            let mut engine =
                SearchEngine::new(ColorEmbedder::new("concurrent-model", 4), store).expect("eng");
            let report = engine
                .search(
                    &SearchQuery::Text(vec!["red".into()]),
                    &candidates,
                    &search_options(0.80),
                    decode_candidate,
                )
                .expect("concurrent search brand-new");
            assert_eq!(report.matches.len(), 1);
            assert_eq!(report.matches[0].path, expected_path);
        }));
    }
    for handle in handles {
        handle.join().expect("wave 1 join");
    }

    let barrier_existing = Arc::new(Barrier::new(THREADS));
    let mut handles_existing = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let db_path = db_path.clone();
        let candidates = walk.candidates.clone();
        let expected_path = green_path.clone();
        let barrier = Arc::clone(&barrier_existing);
        handles_existing.push(std::thread::spawn(move || {
            barrier.wait();
            let store = SqliteStore::open(&db_path).expect("concurrent open existing wal");
            let mut engine =
                SearchEngine::new(ColorEmbedder::new("concurrent-model", 4), store).expect("eng");
            let report = engine
                .search(
                    &SearchQuery::Text(vec!["green".into()]),
                    &candidates,
                    &search_options(0.80),
                    |_| Err("cache should already be populated".into()),
                )
                .expect("concurrent search existing wal");
            assert_eq!(report.stats.cache_hits, 2);
            assert_eq!(report.matches.len(), 1);
            assert_eq!(report.matches[0].path, expected_path);
        }));
    }
    for handle in handles_existing {
        handle.join().expect("wave 2 join");
    }
}
