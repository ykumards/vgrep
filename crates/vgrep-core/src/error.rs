use std::fmt;
use std::io;
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, VgrepError>;

#[derive(Debug)]
pub enum VgrepError {
    Io {
        path: Option<PathBuf>,
        source: io::Error,
    },
    InvalidInput(String),
    Model(String),
    Image {
        path: Option<PathBuf>,
        message: String,
    },
    Store(String),
    Ocr(String),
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
            Self::Ocr(msg) => write!(f, "ocr error: {msg}"),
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
