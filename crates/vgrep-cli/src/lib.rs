pub mod backend;
pub mod cli;
pub mod ocr_runner;
pub mod output;
pub mod runner;
pub mod terminal;

pub use backend::{
    FileWalker, ImageCodec, LocalImageCodec, LocalWalker, ModelFetcher, NoopModelFetcher,
    WalkConfig, WalkOutcome,
};
pub use cli::{
    CliAction, CliArgs, DiagnosticConfig, ExecutionMode, ListMode, OutputConfig, help_text,
    parse_args,
};
pub use ocr_runner::run_ocr_with;
pub use runner::{CliIo, run_with};
pub use terminal::{TerminalCaps, When, paint, render_image};
