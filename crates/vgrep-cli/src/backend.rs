use std::fs::{self, Metadata};
use std::io::{self, Cursor, Write};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use image::imageops::FilterType;
use image::{ImageReader, RgbImage};
use vgrep_core::{CandidateFile, DecodedImage, Result};

const MAX_IMAGE_SIDE: u32 = 32768;

const IMAGE_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "gif", "bmp", "tif", "tiff", "webp", "heic", "heif", "avif", "tga",
    "pnm", "ppm", "pgm", "pbm", "pam", "qoi", "ico",
];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalkConfig {
    pub recursive: bool,
    pub dereference: bool,
    pub include: Vec<String>,
    pub exclude: Vec<String>,
    pub exclude_dir: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalkOutcome {
    pub candidates: Vec<CandidateFile>,
    pub errors: Vec<String>,
}

pub trait FileWalker {
    fn collect(&self, paths: &[PathBuf], config: &WalkConfig) -> WalkOutcome;
}

pub trait ImageCodec {
    fn decode_file(&self, path: &Path) -> std::result::Result<DecodedImage, String>;
    fn decode_bytes(&self, bytes: &[u8]) -> std::result::Result<DecodedImage, String>;
    fn resize(
        &self,
        image: &DecodedImage,
        width: u32,
        height: u32,
    ) -> std::result::Result<DecodedImage, String>;
}

pub trait ModelFetcher {
    fn fetch(&self, stderr: &mut dyn Write, show_progress: bool) -> Result<()>;
}

#[derive(Debug, Default, Clone)]
pub struct LocalWalker {
    pub base_dir: Option<PathBuf>,
}

impl LocalWalker {
    #[must_use]
    pub fn in_dir(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: Some(base_dir.into()),
        }
    }

    fn resolve_fs_path(&self, path: &Path) -> PathBuf {
        match &self.base_dir {
            Some(base) if path.is_relative() => base.join(path),
            _ => path.to_path_buf(),
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct LocalImageCodec;

#[derive(Debug, Default, Clone, Copy)]
pub struct NoopModelFetcher;

impl ModelFetcher for NoopModelFetcher {
    fn fetch(&self, _stderr: &mut dyn Write, _show_progress: bool) -> Result<()> {
        Err(vgrep_core::VgrepError::Model(
            "model fetcher is not wired in this build".into(),
        ))
    }
}

pub(crate) fn build_glob_set(patterns: &[String]) -> std::result::Result<GlobSet, String> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        let glob = GlobBuilder::new(pat)
            .literal_separator(false)
            .build()
            .map_err(|e| format!("invalid glob pattern '{pat}': {e}"))?;
        builder.add(glob);
    }
    builder
        .build()
        .map_err(|e| format!("failed to compile globs: {e}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DirIdentity {
    #[cfg(unix)]
    DevIno(u64, u64),
    #[cfg(not(unix))]
    Canonical(PathBuf),
}

fn dir_identity(path: &Path, meta: &Metadata) -> DirIdentity {
    #[cfg(unix)]
    {
        let _ = path;
        DirIdentity::DevIno(meta.dev(), meta.ino())
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        DirIdentity::Canonical(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()))
    }
}

fn is_image_extension(name: &str) -> bool {
    let Some(ext) = Path::new(name).extension().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    IMAGE_EXTENSIONS.contains(&lower.as_str())
}

fn mtime_ns(meta: &Metadata) -> i64 {
    let Ok(modified) = meta.modified() else {
        return 0;
    };
    match modified.duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
        Err(e) => {
            let d = e.duration();
            i64::try_from(d.as_nanos()).map_or(i64::MIN, |v| -v)
        }
    }
}

fn canonical_key_for(path: &Path) -> String {
    let resolved = fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf());
    resolved.to_string_lossy().into_owned()
}

fn base_name_str(path: &Path) -> String {
    path.file_name()
        .or_else(|| path.components().next_back().map(Component::as_os_str))
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn join_display(prefix: &Path, name: &std::ffi::OsStr) -> PathBuf {
    if prefix.as_os_str().is_empty() {
        PathBuf::from(name)
    } else {
        prefix.join(name)
    }
}

struct WalkContext<'a> {
    config: &'a WalkConfig,
    include: GlobSet,
    exclude: GlobSet,
    exclude_dir: GlobSet,
    has_include: bool,
    outcome: WalkOutcome,
}

impl WalkContext<'_> {
    fn wanted(&self, name: &str, named_explicitly: bool) -> bool {
        if self.has_include && !self.include.is_match(name) {
            return false;
        }
        if self.exclude.is_match(name) {
            return false;
        }
        named_explicitly || is_image_extension(name)
    }

    fn walk_root(
        &mut self,
        fs_path: &Path,
        display_path: &Path,
        err_label: &Path,
        recursive: bool,
    ) {
        let meta = match fs::metadata(fs_path) {
            Ok(m) => m,
            Err(err) => {
                self.outcome
                    .errors
                    .push(format!("{}: {err}", err_label.display()));
                return;
            }
        };

        if meta.is_dir() {
            if !recursive {
                self.outcome
                    .errors
                    .push(format!("{}: Is a directory", err_label.display()));
                return;
            }
            if !display_path.as_os_str().is_empty() {
                let name = base_name_str(err_label);
                if self.exclude_dir.is_match(&name) {
                    return;
                }
            }
            let mut ancestors = vec![dir_identity(fs_path, &meta)];
            self.walk_dir(fs_path, display_path, &mut ancestors);
        } else if meta.is_file() {
            let name = base_name_str(err_label);
            if self.wanted(&name, true) {
                self.outcome.candidates.push(CandidateFile {
                    display_path: display_path.to_path_buf(),
                    canonical_key: canonical_key_for(fs_path),
                    size: meta.len(),
                    mtime_ns: mtime_ns(&meta),
                });
            }
        }
    }

    fn walk_dir(&mut self, fs_dir: &Path, display_dir: &Path, ancestors: &mut Vec<DirIdentity>) {
        let read_dir = match fs::read_dir(fs_dir) {
            Ok(rd) => rd,
            Err(err) => {
                let shown = if display_dir.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    display_dir
                };
                self.outcome
                    .errors
                    .push(format!("{}: {err}", shown.display()));
                return;
            }
        };

        let mut names = Vec::new();
        for entry in read_dir {
            match entry {
                Ok(e) => names.push(e.file_name()),
                Err(err) => {
                    let shown = if display_dir.as_os_str().is_empty() {
                        Path::new(".")
                    } else {
                        display_dir
                    };
                    self.outcome
                        .errors
                        .push(format!("{}: {err}", shown.display()));
                }
            }
        }
        names.sort();

        for name in names {
            let child_fs = fs_dir.join(&name);
            let child_display = join_display(display_dir, &name);
            let meta = if self.config.dereference {
                fs::metadata(&child_fs)
            } else {
                fs::symlink_metadata(&child_fs)
            };
            let meta = match meta {
                Ok(m) => m,
                Err(err) => {
                    self.outcome
                        .errors
                        .push(format!("{}: {err}", child_display.display()));
                    continue;
                }
            };

            if !self.config.dereference && meta.file_type().is_symlink() {
                continue;
            }

            let name_str = name.to_string_lossy();
            if meta.is_dir() {
                if self.exclude_dir.is_match(name_str.as_ref()) {
                    continue;
                }
                let id = dir_identity(&child_fs, &meta);
                if ancestors.contains(&id) {
                    self.outcome.errors.push(format!(
                        "{}: warning: recursive directory loop",
                        child_display.display()
                    ));
                    continue;
                }
                ancestors.push(id);
                self.walk_dir(&child_fs, &child_display, ancestors);
                ancestors.pop();
            } else if meta.is_file() && self.wanted(name_str.as_ref(), false) {
                self.outcome.candidates.push(CandidateFile {
                    display_path: child_display,
                    canonical_key: canonical_key_for(&child_fs),
                    size: meta.len(),
                    mtime_ns: mtime_ns(&meta),
                });
            }
        }
    }
}

impl FileWalker for LocalWalker {
    fn collect(&self, paths: &[PathBuf], config: &WalkConfig) -> WalkOutcome {
        let include = match build_glob_set(&config.include) {
            Ok(set) => set,
            Err(err) => {
                return WalkOutcome {
                    candidates: Vec::new(),
                    errors: vec![err],
                };
            }
        };
        let exclude = match build_glob_set(&config.exclude) {
            Ok(set) => set,
            Err(err) => {
                return WalkOutcome {
                    candidates: Vec::new(),
                    errors: vec![err],
                };
            }
        };
        let exclude_dir = match build_glob_set(&config.exclude_dir) {
            Ok(set) => set,
            Err(err) => {
                return WalkOutcome {
                    candidates: Vec::new(),
                    errors: vec![err],
                };
            }
        };

        let mut ctx = WalkContext {
            config,
            include,
            exclude,
            exclude_dir,
            has_include: !config.include.is_empty(),
            outcome: WalkOutcome::default(),
        };

        if paths.is_empty() {
            let fs_dot = self.resolve_fs_path(Path::new("."));
            ctx.walk_root(&fs_dot, Path::new(""), Path::new("."), true);
        } else {
            for path in paths {
                let fs_path = self.resolve_fs_path(path);
                ctx.walk_root(&fs_path, path, path, config.recursive);
            }
        }
        ctx.outcome
    }
}

fn rgb_image_to_decoded(rgb: RgbImage) -> std::result::Result<DecodedImage, String> {
    let width = rgb.width();
    let height = rgb.height();
    if width == 0 || height == 0 || width > MAX_IMAGE_SIDE || height > MAX_IMAGE_SIDE {
        return Err("image dimensions out of range".into());
    }
    DecodedImage::new(width, height, rgb.into_raw())
        .ok_or_else(|| "invalid decoded image buffer".into())
}

impl ImageCodec for LocalImageCodec {
    fn decode_file(&self, path: &Path) -> std::result::Result<DecodedImage, String> {
        let reader = ImageReader::open(path)
            .map_err(|e| format!("{e}"))?
            .with_guessed_format()
            .map_err(|e| format!("{e}"))?;
        let dynamic = reader.decode().map_err(|e| format!("{e}"))?;
        rgb_image_to_decoded(dynamic.to_rgb8())
    }

    fn decode_bytes(&self, bytes: &[u8]) -> std::result::Result<DecodedImage, String> {
        if bytes.is_empty() {
            return Err("empty image input".into());
        }
        let reader = ImageReader::new(Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| format!("{e}"))?;
        let dynamic = reader.decode().map_err(|e| format!("{e}"))?;
        rgb_image_to_decoded(dynamic.to_rgb8())
    }

    fn resize(
        &self,
        image: &DecodedImage,
        width: u32,
        height: u32,
    ) -> std::result::Result<DecodedImage, String> {
        let target_w = width.max(1);
        let target_h = height.max(1);
        let rgb = RgbImage::from_raw(image.width, image.height, image.rgb.clone())
            .ok_or_else(|| "invalid source image buffer".to_owned())?;
        let resized = image::imageops::resize(&rgb, target_w, target_h, FilterType::Triangle);
        DecodedImage::new(target_w, target_h, resized.into_raw())
            .ok_or_else(|| "failed to build resized image".into())
    }
}

pub fn read_all_bytes(reader: &mut dyn io::Read) -> std::result::Result<Vec<u8>, io::Error> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    Ok(bytes)
}
