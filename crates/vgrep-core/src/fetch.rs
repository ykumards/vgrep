use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::error::{Result, VgrepError};

pub const MODEL_REPO: &str = "google/siglip2-base-patch16-224";
pub const MODEL_REV: &str = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2";
pub const MODEL_SHORT_REV: &str = "75de2d5";
pub const MODEL_SUBDIR: &str = "models/siglip2-base-patch16-224";

#[derive(Debug, Clone, Copy)]
struct PinnedAsset {
    filename: &'static str,
    size: u64,
    sha256: &'static str,
}

const PINNED_ASSETS: [PinnedAsset; 5] = [
    PinnedAsset {
        filename: "config.json",
        size: 253,
        sha256: "fe8b5fe6d5734360678fd71c11c21e1ea3364bd8598d34295d9206335973ffd7",
    },
    PinnedAsset {
        filename: "preprocessor_config.json",
        size: 394,
        sha256: "9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc",
    },
    PinnedAsset {
        filename: "tokenizer_config.json",
        size: 47_164,
        sha256: "14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8",
    },
    PinnedAsset {
        filename: "tokenizer.json",
        size: 34_363_039,
        sha256: "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
    },
    PinnedAsset {
        filename: "model.safetensors",
        size: 1_500_800_904,
        sha256: "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b",
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPaths {
    pub dir: PathBuf,
    pub weights: PathBuf,
    pub tokenizer: PathBuf,
    pub tokenizer_config: PathBuf,
    pub config: PathBuf,
    pub preprocessor_config: PathBuf,
}

impl ModelPaths {
    #[must_use]
    pub fn from_dir(dir: PathBuf) -> Self {
        Self {
            weights: dir.join("model.safetensors"),
            tokenizer: dir.join("tokenizer.json"),
            tokenizer_config: dir.join("tokenizer_config.json"),
            config: dir.join("config.json"),
            preprocessor_config: dir.join("preprocessor_config.json"),
            dir,
        }
    }
}

pub fn vgrep_home() -> Result<PathBuf> {
    if let Ok(home) = env::var("VGREP_HOME") {
        if !home.is_empty() {
            return Ok(PathBuf::from(home));
        }
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return Ok(PathBuf::from(xdg).join("vgrep"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.is_empty() {
            return Ok(PathBuf::from(home).join(".cache").join("vgrep"));
        }
    }
    Err(VgrepError::InvalidInput(
        "cannot determine vgrep cache directory: set VGREP_HOME, XDG_CACHE_HOME, or HOME".into(),
    ))
}

#[must_use]
pub fn model_ready(dir: &Path) -> bool {
    PINNED_ASSETS.iter().all(|asset| {
        let path = dir.join(asset.filename);
        fs::metadata(&path).is_ok_and(|meta| meta.is_file() && meta.len() == asset.size)
    })
}

pub fn ensure_model_files(cache_dir: Option<&Path>) -> Result<ModelPaths> {
    let base_dir = match cache_dir {
        Some(dir) => dir.to_path_buf(),
        None => vgrep_home()?,
    };
    let model_dir = base_dir.join(MODEL_SUBDIR);
    fs::create_dir_all(&model_dir).map_err(|e| VgrepError::io(&model_dir, e))?;

    for asset in &PINNED_ASSETS {
        let dest = model_dir.join(asset.filename);
        if verify_existing_file(&dest, asset.size, asset.sha256)? {
            continue;
        }
        let url = format!(
            "https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{}",
            asset.filename
        );
        download_verified(&url, &dest, asset.size, asset.sha256)?;
    }

    Ok(ModelPaths::from_dir(model_dir))
}

fn verify_existing_file(path: &Path, expected_size: u64, expected_sha256: &str) -> Result<bool> {
    let Ok(meta) = fs::metadata(path) else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != expected_size {
        return Ok(false);
    }
    let digest = sha256_file(path)?;
    Ok(digest == expected_sha256)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|e| VgrepError::io(path, e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 65_536];
    loop {
        let read_bytes = file.read(&mut buf).map_err(|e| VgrepError::io(path, e))?;
        if read_bytes == 0 {
            break;
        }
        hasher.update(&buf[..read_bytes]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn download_verified(
    url: &str,
    dest: &Path,
    expected_size: u64,
    expected_sha256: &str,
) -> Result<()> {
    let part = dest.with_extension("part");
    let result = download_to_part(url, &part, expected_size, expected_sha256);
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result?;
    fs::rename(&part, dest).map_err(|e| VgrepError::io(dest, e))
}

fn download_to_part(
    url: &str,
    part: &Path,
    expected_size: u64,
    expected_sha256: &str,
) -> Result<()> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(1800)))
        .build()
        .new_agent();

    let response = agent
        .get(url)
        .call()
        .map_err(|e| VgrepError::Model(format!("failed to download {url}: {e}")))?;

    let mut reader = response.into_body().into_reader();
    let mut file = File::create(part).map_err(|e| VgrepError::io(part, e))?;
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut buf = vec![0_u8; 65_536];

    loop {
        let read_bytes = reader.read(&mut buf).map_err(|e| VgrepError::io(part, e))?;
        if read_bytes == 0 {
            break;
        }
        let chunk = &buf[..read_bytes];
        file.write_all(chunk).map_err(|e| VgrepError::io(part, e))?;
        hasher.update(chunk);
        total = total
            .checked_add(read_bytes as u64)
            .ok_or_else(|| VgrepError::Model("downloaded byte count overflow".into()))?;
    }

    file.flush().map_err(|e| VgrepError::io(part, e))?;

    if total != expected_size {
        return Err(VgrepError::Model(format!(
            "size mismatch for {url}: got {total} bytes, expected {expected_size}"
        )));
    }
    let digest = hex::encode(hasher.finalize());
    if digest != expected_sha256 {
        return Err(VgrepError::Model(format!(
            "SHA-256 mismatch for {url}: got {digest}, expected {expected_sha256}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn model_paths_resolves_expected_filenames() {
        let paths = ModelPaths::from_dir(PathBuf::from("/tmp/m"));
        assert_eq!(paths.weights, PathBuf::from("/tmp/m/model.safetensors"));
        assert_eq!(paths.tokenizer, PathBuf::from("/tmp/m/tokenizer.json"));
        assert_eq!(paths.config, PathBuf::from("/tmp/m/config.json"));
    }

    #[test]
    fn sha256_verification_detects_corrupt_and_valid_files() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("sample.bin");
        let payload = b"vgrep-siglip2-test";
        let mut f = File::create(&file_path).unwrap();
        f.write_all(payload).unwrap();
        f.flush().unwrap();

        let expected = hex::encode(Sha256::digest(payload));
        assert!(verify_existing_file(&file_path, payload.len() as u64, &expected).unwrap());
        assert!(!verify_existing_file(&file_path, payload.len() as u64 + 1, &expected).unwrap());
        assert!(!verify_existing_file(&file_path, payload.len() as u64, "0000").unwrap());
    }

    #[test]
    fn model_ready_requires_all_assets_with_exact_sizes() {
        let dir = tempdir().unwrap();
        assert!(!model_ready(dir.path()));
        for asset in &PINNED_ASSETS {
            let p = dir.path().join(asset.filename);
            if asset.filename != "model.safetensors" {
                let f = File::create(p).unwrap();
                f.set_len(asset.size).unwrap();
            }
        }
        assert!(!model_ready(dir.path()));
    }
}
