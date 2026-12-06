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

pub const TINYCLIP_REPO: &str = "wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M";
pub const TINYCLIP_REV: &str = "95ec8197b3f2fe7f747865c61ca556cf0768b2f7";
pub const TINYCLIP_SHORT_REV: &str = "95ec819";
pub const TINYCLIP_SUBDIR: &str = "models/tinyclip-vit-40m-32-text-19m";

pub const OCRS_REPO: &str = "robertknight/ocrs";
pub const OCRS_REV: &str = "df0edd170279ab971b53e094c627255a87e1a503";
pub const OCRS_SHORT_REV: &str = "df0edd1";
pub const OCRS_SUBDIR: &str = "models/ocrs";
pub const OCRS_DETECTION_FILE: &str = "text-detection-ssfbcj81.rten";
pub const OCRS_RECOGNITION_FILE: &str = "text-rec-checkpoint-s52qdbqt.rten";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelPreset {
    #[default]
    Siglip2,
    TinyClip,
}

impl ModelPreset {
    #[must_use]
    pub const fn all() -> [Self; 2] {
        [Self::Siglip2, Self::TinyClip]
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Siglip2 => "siglip2",
            Self::TinyClip => "tinyclip",
        }
    }

    #[must_use]
    pub const fn repo(self) -> &'static str {
        match self {
            Self::Siglip2 => MODEL_REPO,
            Self::TinyClip => TINYCLIP_REPO,
        }
    }

    #[must_use]
    pub const fn rev(self) -> &'static str {
        match self {
            Self::Siglip2 => MODEL_REV,
            Self::TinyClip => TINYCLIP_REV,
        }
    }

    #[must_use]
    pub const fn short_rev(self) -> &'static str {
        match self {
            Self::Siglip2 => MODEL_SHORT_REV,
            Self::TinyClip => TINYCLIP_SHORT_REV,
        }
    }

    #[must_use]
    pub const fn subdir(self) -> &'static str {
        match self {
            Self::Siglip2 => MODEL_SUBDIR,
            Self::TinyClip => TINYCLIP_SUBDIR,
        }
    }

    #[must_use]
    pub const fn approx_size_label(self) -> &'static str {
        match self {
            Self::Siglip2 => "~1.53 GB",
            Self::TinyClip => "~323 MB",
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Siglip2 => {
                "SigLIP 2 Base (google/siglip2-base-patch16-224, ~1.53 GB, best quality & OCR, 109 languages)"
            }
            Self::TinyClip => {
                "TinyCLIP ViT-40M/32 (wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M, ~323 MB, fast & lightweight)"
            }
        }
    }

    #[must_use]
    pub fn model_dir(self, home: &Path) -> PathBuf {
        home.join(self.subdir())
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "siglip2" | "siglip" | "default" => Ok(Self::Siglip2),
            "tinyclip" | "tiny" | "fast" | "clip" => Ok(Self::TinyClip),
            other => Err(VgrepError::InvalidInput(format!(
                "unknown model '{other}': expected 'siglip2' or 'tinyclip' (aliases: tiny, fast)"
            ))),
        }
    }

    pub fn from_env() -> Result<Self> {
        match env::var("VGREP_MODEL") {
            Ok(val) if !val.trim().is_empty() => Self::parse(&val),
            _ => Ok(Self::default()),
        }
    }

    fn assets(self) -> &'static [PinnedAsset] {
        match self {
            Self::Siglip2 => &PINNED_ASSETS,
            Self::TinyClip => &TINYCLIP_ASSETS,
        }
    }
}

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

const TINYCLIP_ASSETS: [PinnedAsset; 2] = [
    PinnedAsset {
        filename: "tokenizer.json",
        size: 2_224_041,
        sha256: "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    },
    PinnedAsset {
        filename: "model.safetensors",
        size: 336_859_508,
        sha256: "1b08131ac0ac54429aab216c397c550527d31f5682afb5d21d35091ad39538ae",
    },
];

const OCRS_ASSETS: [PinnedAsset; 2] = [
    PinnedAsset {
        filename: OCRS_DETECTION_FILE,
        size: 2_523_564,
        sha256: "614aafabf27c94d386f7aa036c967c2e47e4b9938fa11531ca8f5698c1ca4c36",
    },
    PinnedAsset {
        filename: OCRS_RECOGNITION_FILE,
        size: 9_716_444,
        sha256: "606d9a0414c6b73c99df75b707c11c70d1c8b12e1d4f900922e185fc37bfca65",
    },
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrModelPaths {
    pub dir: PathBuf,
    pub detection: PathBuf,
    pub recognition: PathBuf,
}

impl OcrModelPaths {
    #[must_use]
    pub fn from_dir(dir: PathBuf) -> Self {
        Self {
            detection: dir.join(OCRS_DETECTION_FILE),
            recognition: dir.join(OCRS_RECOGNITION_FILE),
            dir,
        }
    }
}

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
    model_ready_for(dir, ModelPreset::Siglip2)
}

#[must_use]
pub fn model_ready_for(dir: &Path, preset: ModelPreset) -> bool {
    preset.assets().iter().all(|asset| {
        let path = dir.join(asset.filename);
        fs::metadata(&path).is_ok_and(|meta| meta.is_file() && meta.len() == asset.size)
    })
}

pub fn ensure_model_files(cache_dir: Option<&Path>) -> Result<ModelPaths> {
    ensure_model_files_for(cache_dir, ModelPreset::Siglip2)
}

pub fn ensure_model_files_for(cache_dir: Option<&Path>, preset: ModelPreset) -> Result<ModelPaths> {
    let base_dir = match cache_dir {
        Some(dir) => dir.to_path_buf(),
        None => vgrep_home()?,
    };
    let model_dir = preset.model_dir(&base_dir);
    fs::create_dir_all(&model_dir).map_err(|e| VgrepError::io(&model_dir, e))?;

    for asset in preset.assets() {
        let dest = model_dir.join(asset.filename);
        if verify_existing_file(&dest, asset.size, asset.sha256)? {
            continue;
        }
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            preset.repo(),
            preset.rev(),
            asset.filename
        );
        download_verified(&url, &dest, asset.size, asset.sha256)?;
    }

    Ok(ModelPaths::from_dir(model_dir))
}

#[must_use]
pub fn ocr_model_dir(home: &Path) -> PathBuf {
    home.join(OCRS_SUBDIR)
}

#[must_use]
pub fn ocr_model_ready(dir: &Path) -> bool {
    OCRS_ASSETS.iter().all(|asset| {
        let path = dir.join(asset.filename);
        fs::metadata(&path).is_ok_and(|meta| meta.is_file() && meta.len() == asset.size)
    })
}

pub fn ensure_ocr_model_files(cache_dir: Option<&Path>) -> Result<OcrModelPaths> {
    let base_dir = match cache_dir {
        Some(dir) => dir.to_path_buf(),
        None => vgrep_home()?,
    };
    let model_dir = ocr_model_dir(&base_dir);
    fs::create_dir_all(&model_dir).map_err(|e| VgrepError::io(&model_dir, e))?;

    for asset in &OCRS_ASSETS {
        let dest = model_dir.join(asset.filename);
        if verify_existing_file(&dest, asset.size, asset.sha256)? {
            continue;
        }
        let url = format!(
            "https://huggingface.co/{OCRS_REPO}/resolve/{OCRS_REV}/{}",
            asset.filename
        );
        download_verified(&url, &dest, asset.size, asset.sha256)?;
    }

    Ok(OcrModelPaths::from_dir(model_dir))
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
