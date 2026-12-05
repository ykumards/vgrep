use std::collections::HashSet;
use std::fs::{self, Metadata};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder as _, ImageReader};
use vgrep_core::{CandidateFile, DecodedImage};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PreviewFormat {
    Png,
    #[default]
    Jpeg,
}

impl PreviewFormat {
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "png" => Some(Self::Png),
            "jpeg" | "jpg" => Some(Self::Jpeg),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewOptions {
    pub max_dimension: u32,
    pub format: PreviewFormat,
    pub quality: u8,
}

impl Default for PreviewOptions {
    fn default() -> Self {
        Self {
            max_dimension: 512,
            format: PreviewFormat::Jpeg,
            quality: 85,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPreview {
    pub path: PathBuf,
    pub mime_type: &'static str,
    pub base64_data: String,
    pub width: u32,
    pub height: u32,
    pub original_width: u32,
    pub original_height: u32,
    pub byte_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkRequest {
    pub path: PathBuf,
    pub recursive: bool,
    pub follow_symlinks: bool,
    pub include: Vec<String>,
    pub exclude: Vec<String>,
    pub exclude_dir: Vec<String>,
}

impl WalkRequest {
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            recursive: true,
            follow_symlinks: false,
            include: Vec::new(),
            exclude: Vec::new(),
            exclude_dir: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalkOutput {
    pub candidates: Vec<CandidateFile>,
    pub warnings: Vec<String>,
}

pub trait WorkspaceOps {
    fn discover_candidates(&self, request: &WalkRequest) -> Result<WalkOutput, String>;
    fn decode_image(&self, path: &Path) -> Result<DecodedImage, String>;
    fn render_preview(
        &self,
        path: &Path,
        options: &PreviewOptions,
    ) -> Result<RenderedPreview, String>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LocalWorkspace;

impl WorkspaceOps for LocalWorkspace {
    fn discover_candidates(&self, request: &WalkRequest) -> Result<WalkOutput, String> {
        let root_meta = fs::metadata(&request.path)
            .map_err(|err| format!("{}: {err}", request.path.display()))?;
        let mut output = WalkOutput::default();

        if root_meta.is_file() {
            if !is_supported_image_path(&request.path) {
                return Err(format!(
                    "{}: unsupported image file extension",
                    request.path.display()
                ));
            }
            if matches_file_filters(
                &request.path,
                &request.path,
                &request.include,
                &request.exclude,
            ) {
                output
                    .candidates
                    .push(build_candidate(&request.path, &root_meta));
            }
            return Ok(output);
        }

        if !root_meta.is_dir() {
            return Err(format!(
                "{}: path is neither a regular file nor a directory",
                request.path.display()
            ));
        }

        let root_id = dir_identity(&request.path, &root_meta);
        let mut state = WalkState {
            visited_dirs: HashSet::from([root_id.clone()]),
            active_ancestors: vec![root_id],
            seen_files: HashSet::new(),
        };
        walk_directory(&request.path, request, &mut state, &mut output);
        Ok(output)
    }

    fn decode_image(&self, path: &Path) -> Result<DecodedImage, String> {
        let dynamic = load_oriented_image(path)?;
        let rgb = dynamic.to_rgb8();
        let width = rgb.width();
        let height = rgb.height();
        DecodedImage::new(width, height, rgb.into_raw())
            .ok_or_else(|| format!("{}: invalid decoded image dimensions", path.display()))
    }

    fn render_preview(
        &self,
        path: &Path,
        options: &PreviewOptions,
    ) -> Result<RenderedPreview, String> {
        let dynamic = load_oriented_image(path)?;
        let original_width = dynamic.width();
        let original_height = dynamic.height();
        let clamped_dim = options.max_dimension.clamp(32, 2048);
        let resized = if original_width > clamped_dim || original_height > clamped_dim {
            dynamic.resize(clamped_dim, clamped_dim, FilterType::Lanczos3)
        } else {
            dynamic
        };
        let width = resized.width();
        let height = resized.height();
        let encoded = encode_preview(&resized, options.format, options.quality.clamp(1, 100))
            .map_err(|err| format!("{}: {err}", path.display()))?;
        let byte_len = encoded.len();
        let base64_data = STANDARD.encode(&encoded);
        Ok(RenderedPreview {
            path: path.to_path_buf(),
            mime_type: options.format.as_mime_type(),
            base64_data,
            width,
            height,
            original_width,
            original_height,
            byte_len,
        })
    }
}

fn load_oriented_image(path: &Path) -> Result<DynamicImage, String> {
    let reader = ImageReader::open(path)
        .map_err(|err| format!("{}: {err}", path.display()))?
        .with_guessed_format()
        .map_err(|err| format!("{}: {err}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|err| format!("{}: {err}", path.display()))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dynamic =
        DynamicImage::from_decoder(decoder).map_err(|err| format!("{}: {err}", path.display()))?;
    dynamic.apply_orientation(orientation);
    Ok(dynamic)
}

fn encode_preview(
    image: &DynamicImage,
    format: PreviewFormat,
    quality: u8,
) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    match format {
        PreviewFormat::Png => {
            let encoder = PngEncoder::new(&mut bytes);
            if image.color().has_alpha() {
                let rgba = DynamicImage::ImageRgba8(image.to_rgba8());
                rgba.write_with_encoder(encoder)
                    .map_err(|err| err.to_string())?;
            } else {
                let rgb = DynamicImage::ImageRgb8(image.to_rgb8());
                rgb.write_with_encoder(encoder)
                    .map_err(|err| err.to_string())?;
            }
        }
        PreviewFormat::Jpeg => {
            let mut cursor = Cursor::new(&mut bytes);
            let encoder = JpegEncoder::new_with_quality(&mut cursor, quality);
            let rgb = DynamicImage::ImageRgb8(image.to_rgb8());
            rgb.write_with_encoder(encoder)
                .map_err(|err| err.to_string())?;
        }
    }
    Ok(bytes)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum DirIdentity {
    #[cfg(unix)]
    Unix { dev: u64, ino: u64 },
    #[cfg(not(unix))]
    Path(PathBuf),
}

#[cfg(unix)]
fn dir_identity(_path: &Path, meta: &Metadata) -> DirIdentity {
    use std::os::unix::fs::MetadataExt;
    DirIdentity::Unix {
        dev: meta.dev(),
        ino: meta.ino(),
    }
}

#[cfg(not(unix))]
fn dir_identity(path: &Path, _meta: &Metadata) -> DirIdentity {
    DirIdentity::Path(fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()))
}

struct WalkState {
    visited_dirs: HashSet<DirIdentity>,
    active_ancestors: Vec<DirIdentity>,
    seen_files: HashSet<String>,
}

fn walk_directory(
    dir: &Path,
    request: &WalkRequest,
    state: &mut WalkState,
    output: &mut WalkOutput,
) {
    let read_dir = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            output.warnings.push(format!("{}: {err}", dir.display()));
            return;
        }
    };

    let mut entries = Vec::new();
    for entry_res in read_dir {
        match entry_res {
            Ok(entry) => entries.push(entry),
            Err(err) => output.warnings.push(format!("{}: {err}", dir.display())),
        }
    }
    entries.sort_by_key(fs::DirEntry::file_name);

    for entry in entries {
        let entry_path = entry.path();
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(err) => {
                output
                    .warnings
                    .push(format!("{}: {err}", entry_path.display()));
                continue;
            }
        };

        if file_type.is_symlink() && !request.follow_symlinks {
            continue;
        }

        let meta = if request.follow_symlinks {
            fs::metadata(&entry_path)
        } else {
            fs::symlink_metadata(&entry_path)
        };
        let meta = match meta {
            Ok(m) => m,
            Err(err) => {
                output
                    .warnings
                    .push(format!("{}: {err}", entry_path.display()));
                continue;
            }
        };

        if meta.is_dir() {
            if !request.recursive {
                continue;
            }
            let dir_name = entry.file_name().to_string_lossy().into_owned();
            let rel_dir = relative_slash_path(&request.path, &entry_path);
            if matches_dir_exclude(&request.exclude_dir, &dir_name, &rel_dir) {
                continue;
            }
            let identity = dir_identity(&entry_path, &meta);
            if state.active_ancestors.contains(&identity) {
                output.warnings.push(format!(
                    "{}: skipped symlink directory loop",
                    entry_path.display()
                ));
                continue;
            }
            if !state.visited_dirs.insert(identity.clone()) {
                continue;
            }
            state.active_ancestors.push(identity);
            walk_directory(&entry_path, request, state, output);
            state.active_ancestors.pop();
        } else if meta.is_file() {
            if !is_supported_image_path(&entry_path) {
                continue;
            }
            if matches_file_filters(
                &request.path,
                &entry_path,
                &request.include,
                &request.exclude,
            ) {
                let candidate = build_candidate(&entry_path, &meta);
                if state.seen_files.insert(candidate.canonical_key.clone()) {
                    output.candidates.push(candidate);
                }
            }
        }
    }
}

fn build_candidate(path: &Path, meta: &Metadata) -> CandidateFile {
    CandidateFile {
        display_path: path.to_path_buf(),
        canonical_key: canonical_key_for(path),
        size: meta.len(),
        mtime_ns: modified_unix_nanos(meta),
    }
}

#[must_use]
pub fn canonical_key_for(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

fn modified_unix_nanos(meta: &Metadata) -> i64 {
    let Ok(modified) = meta.modified() else {
        return 0;
    };
    system_time_to_nanos(modified)
}

fn system_time_to_nanos(time: SystemTime) -> i64 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(dur) => i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX),
        Err(err) => {
            let neg = err.duration().as_nanos();
            let signed = -i128::try_from(neg).unwrap_or(i128::MAX);
            i64::try_from(signed).unwrap_or(i64::MIN)
        }
    }
}

fn is_supported_image_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp" | "tiff" | "tif"
    )
}

fn relative_slash_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    normalize_slashes(rel)
}

fn normalize_slashes(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn matches_file_filters(root: &Path, path: &Path, include: &[String], exclude: &[String]) -> bool {
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let rel_raw = relative_slash_path(root, path);
    let rel_path = if rel_raw.is_empty() {
        file_name.as_str()
    } else {
        rel_raw.as_str()
    };
    let full_path = normalize_slashes(path);

    if !include.is_empty()
        && !include
            .iter()
            .any(|pat| match_pattern(pat, &file_name, rel_path, &full_path))
    {
        return false;
    }

    !exclude
        .iter()
        .any(|pat| match_pattern(pat, &file_name, rel_path, &full_path))
}

fn matches_dir_exclude(patterns: &[String], dir_name: &str, rel_dir: &str) -> bool {
    patterns.iter().any(|raw| {
        let trimmed = raw.trim_end_matches(['/', '\\']);
        if trimmed.is_empty() {
            return false;
        }
        let normalized = trimmed.replace('\\', "/");
        if normalized.contains('/') {
            glob_match(&normalized, rel_dir)
        } else {
            glob_match(&normalized, dir_name) || glob_match(&normalized, rel_dir)
        }
    })
}

fn match_pattern(pattern: &str, file_name: &str, rel_path: &str, full_path: &str) -> bool {
    let normalized = pattern.replace('\\', "/");
    if normalized.contains('/') {
        glob_match(&normalized, rel_path) || glob_match(&normalized, full_path)
    } else {
        glob_match(&normalized, file_name)
    }
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let mut pi = 0usize;
    let mut ti = 0usize;
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(star) = star_idx {
            pi = star + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }

    pi == p.len()
}
