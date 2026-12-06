use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use globset::{Glob, GlobSet, GlobSetBuilder};
use walkdir::WalkDir;

use crate::error::{Result, VgrepError};
use crate::types::CandidateFile;

const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalkOptions {
    pub recursive: bool,
    pub dereference: bool,
    pub include: Vec<String>,
    pub exclude: Vec<String>,
    pub exclude_dir: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalkReport {
    pub candidates: Vec<CandidateFile>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Default)]
struct PatternMatcher {
    basename: Option<GlobSet>,
    path: Option<GlobSet>,
}

impl PatternMatcher {
    fn compile(patterns: &[String]) -> Result<Self> {
        if patterns.is_empty() {
            return Ok(Self::default());
        }
        let mut base_builder = GlobSetBuilder::new();
        let mut path_builder = GlobSetBuilder::new();
        let mut has_base = false;
        let mut has_path = false;

        for pattern in patterns {
            let glob = Glob::new(pattern).map_err(|err| {
                VgrepError::InvalidInput(format!("invalid glob pattern '{pattern}': {err}"))
            })?;
            if pattern.contains('/') {
                path_builder.add(glob);
                has_path = true;
            } else {
                base_builder.add(glob);
                has_base = true;
            }
        }

        let basename = if has_base {
            Some(base_builder.build().map_err(|err| {
                VgrepError::InvalidInput(format!("failed to compile glob patterns: {err}"))
            })?)
        } else {
            None
        };
        let path = if has_path {
            Some(path_builder.build().map_err(|err| {
                VgrepError::InvalidInput(format!("failed to compile glob patterns: {err}"))
            })?)
        } else {
            None
        };

        Ok(Self { basename, path })
    }

    fn is_empty(&self) -> bool {
        self.basename.is_none() && self.path.is_none()
    }

    fn is_match(&self, file_name: &OsStr, display_path: &Path) -> bool {
        let base_hit = self
            .basename
            .as_ref()
            .is_some_and(|set| set.is_match(file_name));
        let path_hit = self
            .path
            .as_ref()
            .is_some_and(|set| set.is_match(display_path));
        base_hit || path_hit
    }
}

struct CompiledMatchers {
    include: PatternMatcher,
    exclude: PatternMatcher,
    exclude_dir: PatternMatcher,
}

impl CompiledMatchers {
    fn from_options(options: &WalkOptions) -> Result<Self> {
        Ok(Self {
            include: PatternMatcher::compile(&options.include)?,
            exclude: PatternMatcher::compile(&options.exclude)?,
            exclude_dir: PatternMatcher::compile(&options.exclude_dir)?,
        })
    }

    fn file_wanted(&self, file_name: &OsStr, display_path: &Path, explicit_file: bool) -> bool {
        if !explicit_file && !is_image_path(display_path) {
            return false;
        }
        if !self.include.is_empty() && !self.include.is_match(file_name, display_path) {
            return false;
        }
        if !self.exclude.is_empty() && self.exclude.is_match(file_name, display_path) {
            return false;
        }
        true
    }

    fn dir_excluded(&self, file_name: &OsStr, display_path: &Path) -> bool {
        !self.exclude_dir.is_empty() && self.exclude_dir.is_match(file_name, display_path)
    }
}

#[must_use]
pub fn is_image_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    IMAGE_EXTENSIONS
        .iter()
        .any(|candidate| ext.eq_ignore_ascii_case(candidate))
}

pub fn canonical_key(path: &Path) -> Result<String> {
    let canonical = fs::canonicalize(path).map_err(|err| VgrepError::io(path, err))?;
    Ok(canonical.to_string_lossy().into_owned())
}

pub fn candidate_from_path(path: &Path) -> Result<CandidateFile> {
    let meta = fs::metadata(path).map_err(|err| VgrepError::io(path, err))?;
    if !meta.is_file() {
        return Err(VgrepError::InvalidInput(format!(
            "{}: not a regular file",
            path.display()
        )));
    }
    build_candidate(path.to_path_buf(), path, &meta)
}

pub fn walk_candidates(roots: &[PathBuf], options: &WalkOptions) -> Result<WalkReport> {
    let matchers = CompiledMatchers::from_options(options)?;
    let default_roots = [PathBuf::from(".")];
    let implicit_cwd = roots.is_empty();
    let effective_roots = if implicit_cwd {
        &default_roots[..]
    } else {
        roots
    };

    let mut report = WalkReport::default();
    let mut seen = HashSet::new();

    for root in effective_roots {
        let meta = match fs::metadata(root) {
            Ok(meta) => meta,
            Err(err) => {
                report.warnings.push(format!("{}: {err}", root.display()));
                continue;
            }
        };

        if meta.is_dir() {
            if !options.recursive {
                report
                    .warnings
                    .push(format!("{}: Is a directory", root.display()));
                continue;
            }
            walk_directory(
                root,
                implicit_cwd,
                options,
                &matchers,
                &mut seen,
                &mut report,
            );
        } else if meta.is_file() {
            let file_name = root.file_name().unwrap_or_else(|| root.as_os_str());
            if !matchers.file_wanted(file_name, root, true) {
                continue;
            }
            match build_candidate(root.clone(), root, &meta) {
                Ok(candidate) => {
                    if seen.insert(candidate.canonical_key.clone()) {
                        report.candidates.push(candidate);
                    }
                }
                Err(err) => report.warnings.push(err.to_string()),
            }
        }
    }

    Ok(report)
}

fn walk_directory(
    root: &Path,
    strip_dot_prefix: bool,
    options: &WalkOptions,
    matchers: &CompiledMatchers,
    seen: &mut HashSet<String>,
    report: &mut WalkReport,
) {
    let walker = WalkDir::new(root)
        .follow_links(options.dereference)
        .follow_root_links(true)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_dir() {
                let display = display_for_entry(entry.path(), strip_dot_prefix);
                return !matchers.dir_excluded(entry.file_name(), &display);
            }
            true
        });

    for item in walker {
        let entry = match item {
            Ok(entry) => entry,
            Err(err) => {
                if err.loop_ancestor().is_some() {
                    let display = err.path().map_or_else(
                        || root.display().to_string(),
                        |p| display_for_entry(p, strip_dot_prefix).display().to_string(),
                    );
                    report
                        .warnings
                        .push(format!("{display}: warning: recursive directory loop"));
                } else {
                    report.warnings.push(err.to_string());
                }
                continue;
            }
        };

        if !entry.file_type().is_file() {
            continue;
        }

        let display_path = display_for_entry(entry.path(), strip_dot_prefix);
        if !matchers.file_wanted(entry.file_name(), &display_path, false) {
            continue;
        }

        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(err) => {
                report.warnings.push(err.to_string());
                continue;
            }
        };

        match build_candidate(display_path, entry.path(), &meta) {
            Ok(candidate) => {
                if seen.insert(candidate.canonical_key.clone()) {
                    report.candidates.push(candidate);
                }
            }
            Err(err) => report.warnings.push(err.to_string()),
        }
    }
}

fn display_for_entry(path: &Path, strip_dot_prefix: bool) -> PathBuf {
    if strip_dot_prefix {
        path.strip_prefix(".")
            .map_or_else(|_| path.to_path_buf(), Path::to_path_buf)
    } else {
        path.to_path_buf()
    }
}

fn build_candidate(
    display_path: PathBuf,
    actual_path: &Path,
    meta: &fs::Metadata,
) -> Result<CandidateFile> {
    let key = canonical_key(actual_path)?;
    Ok(CandidateFile {
        display_path,
        canonical_key: key,
        size: meta.len(),
        mtime_ns: metadata_mtime_ns(meta),
    })
}

fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.mtime()
            .saturating_mul(1_000_000_000)
            .saturating_add(meta.mtime_nsec())
    }
    #[cfg(not(unix))]
    {
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .and_then(|d| i64::try_from(d.as_nanos()).ok())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::sync::Mutex;

    use tempfile::TempDir;

    use super::*;

    static CWD_LOCK: Mutex<()> = Mutex::new(());

    fn write_empty(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        File::create(path).expect("create file");
    }

    #[test]
    fn non_recursive_dir_emits_warning_while_explicit_file_bypasses_extension() {
        let tmp = TempDir::new().expect("tempdir");
        let dir = tmp.path().join("photos");
        let txt = tmp.path().join("notes.txt");
        write_empty(&dir.join("cat.png"));
        write_empty(&txt);

        let report =
            walk_candidates(&[dir.clone(), txt.clone()], &WalkOptions::default()).expect("walk");

        assert_eq!(report.candidates.len(), 1);
        assert_eq!(report.candidates[0].display_path, txt);
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("Is a directory"));
    }

    #[test]
    fn recursive_include_exclude_and_exclude_dir_filters() {
        let tmp = TempDir::new().expect("tempdir");
        write_empty(&tmp.path().join("a.png"));
        write_empty(&tmp.path().join("thumb_a.png"));
        write_empty(&tmp.path().join("b.jpg"));
        write_empty(&tmp.path().join("readme.md"));
        write_empty(&tmp.path().join(".git/hidden.png"));
        write_empty(&tmp.path().join("sub/c.PNG"));

        let opts = WalkOptions {
            recursive: true,
            dereference: false,
            include: vec!["*.png".into(), "*.PNG".into()],
            exclude: vec!["thumb_*".into()],
            exclude_dir: vec![".*".into()],
        };
        let report = walk_candidates(&[tmp.path().to_path_buf()], &opts).expect("walk");

        let names: Vec<_> = report
            .candidates
            .iter()
            .map(|c| {
                c.display_path
                    .strip_prefix(tmp.path())
                    .expect("strip")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names, vec!["a.png", "sub/c.PNG"]);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_behavior_differs_between_r_and_capital_r_and_catches_loops() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new().expect("tempdir");
        let target_dir = tmp.path().join("real");
        let scan_dir = tmp.path().join("scan");
        write_empty(&target_dir.join("dog.jpg"));
        write_empty(&scan_dir.join("cat.jpg"));
        symlink(&target_dir, scan_dir.join("link_to_real")).expect("symlink dir");
        symlink(scan_dir.join("cat.jpg"), scan_dir.join("link_to_cat.jpg")).expect("symlink file");
        symlink(&scan_dir, scan_dir.join("loop")).expect("symlink loop");

        let r_lower = walk_candidates(
            std::slice::from_ref(&scan_dir),
            &WalkOptions {
                recursive: true,
                dereference: false,
                ..WalkOptions::default()
            },
        )
        .expect("walk -r");
        assert_eq!(r_lower.candidates.len(), 1);
        assert_eq!(r_lower.warnings, Vec::<String>::new());

        let r_upper = walk_candidates(
            std::slice::from_ref(&scan_dir),
            &WalkOptions {
                recursive: true,
                dereference: true,
                ..WalkOptions::default()
            },
        )
        .expect("walk -R");
        assert_eq!(r_upper.candidates.len(), 2);
        assert!(
            r_upper
                .warnings
                .iter()
                .any(|w| w.contains("recursive directory loop"))
        );
    }

    #[test]
    fn empty_roots_uses_bare_relative_display_paths() {
        let _guard = CWD_LOCK.lock().expect("cwd lock");
        let tmp = TempDir::new().expect("tempdir");
        write_empty(&tmp.path().join("top.JPG"));
        write_empty(&tmp.path().join("sub/nested.png"));

        let original = std::env::current_dir().expect("cwd");
        std::env::set_current_dir(tmp.path()).expect("chdir");
        let res = walk_candidates(
            &[],
            &WalkOptions {
                recursive: true,
                ..WalkOptions::default()
            },
        );
        std::env::set_current_dir(original).expect("restore cwd");

        let report = res.expect("walk cwd");
        let paths: Vec<_> = report
            .candidates
            .iter()
            .map(|c| c.display_path.to_string_lossy().into_owned())
            .collect();
        assert_eq!(paths, vec!["sub/nested.png", "top.JPG"]);
    }

    #[test]
    fn invalid_glob_returns_invalid_input_error() {
        let opts = WalkOptions {
            include: vec!["[unclosed".into()],
            ..WalkOptions::default()
        };
        let err = walk_candidates(&[], &opts).expect_err("invalid glob");
        assert!(matches!(err, VgrepError::InvalidInput(_)));
    }
}
