use std::fmt;
use std::io;
use std::path::PathBuf;

/// Crate-wide result alias.
pub type Result<T> = std::result::Result<T, VgrepError>;

/// Structured errors returned by `vgrep-core`.
#[derive(Debug)]
pub enum VgrepError {
    /// Filesystem or OS I/O error.
    Io {
        path: Option<PathBuf>,
        source: io::Error,
    },
    /// Invalid configuration, query, or caller input.
    InvalidInput(String),
    /// Model loading, tokenization, or inference failure.
    Model(String),
    /// Image decoding or preprocessing failure.
    Image {
        path: Option<PathBuf>,
        message: String,
    },
    /// Embedding cache / storage failure.
    Store(String),
}

impl VgrepError {
    #[must_use]
    pub fn io(path: impl Into<PathBuf>, source: io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }
}

impl fmt::Display for VgrepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                path: Some(path),
                source,
            } => write!(f, "{}: {source}", path.display()),
            Self::Io { path: None, source } => write!(f, "{source}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Model(msg) => write!(f, "model error: {msg}"),
            Self::Image {
                path: Some(path),
                message,
            } => write!(f, "{}: {message}", path.display()),
            Self::Image {
                path: None,
                message,
            } => write!(f, "image error: {message}"),
            Self::Store(msg) => write!(f, "index error: {msg}"),
        }
    }
}

impl std::error::Error for VgrepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<io::Error> for VgrepError {
    fn from(source: io::Error) -> Self {
        Self::Io { path: None, source }
    }
}
