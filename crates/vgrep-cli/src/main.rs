use std::io::{self, IsTerminal as _, Write as _};
use std::path::Path;
use std::process::ExitCode;

use vgrep_cli::{
    CliAction, CliArgs, CliIo, ExecutionMode, ImageCodec, LocalWalker, ModelFetcher, parse_args,
    run_with,
};
use vgrep_core::{
    DecodedImage, ModelPaths, Result, Siglip2Embedder, SqliteStore, decode_image_bytes,
    decode_image_file, ensure_model_files, model_ready, resize_rgb, vgrep_home,
};

struct CoreImageCodec;

impl ImageCodec for CoreImageCodec {
    fn decode_file(&self, path: &Path) -> std::result::Result<DecodedImage, String> {
        decode_image_file(path).map_err(|err| err.to_string())
    }

    fn decode_bytes(&self, bytes: &[u8]) -> std::result::Result<DecodedImage, String> {
        decode_image_bytes(bytes).map_err(|err| err.to_string())
    }

    fn resize(
        &self,
        image: &DecodedImage,
        width: u32,
        height: u32,
    ) -> std::result::Result<DecodedImage, String> {
        resize_rgb(image, width.max(1), height.max(1)).map_err(|err| err.to_string())
    }
}

struct Siglip2ModelFetcher;

impl ModelFetcher for Siglip2ModelFetcher {
    fn fetch(&self, stderr: &mut dyn io::Write, show_progress: bool) -> Result<()> {
        if show_progress {
            let home = vgrep_home()?;
            let _ = writeln!(
                stderr,
                "vgrep: ensuring SigLIP 2 model in {}",
                home.display()
            );
        }
        ensure_model_files(None)?;
        Ok(())
    }
}

fn run_cli(
    args: &CliArgs,
    stdin: &mut io::StdinLock<'_>,
    stdout: &mut io::StdoutLock<'_>,
    stderr: &mut io::StderrLock<'_>,
) -> ExitCode {
    if args.mode == ExecutionMode::FetchModel {
        let show_progress = !args.diagnostics.no_messages && io::stderr().is_terminal();
        let fetcher = Siglip2ModelFetcher;
        return match fetcher.fetch(stderr, show_progress) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                if !args.diagnostics.no_messages {
                    let _ = writeln!(stderr, "vgrep: {err}");
                }
                ExitCode::from(2)
            }
        };
    }

    let model_paths = match vgrep_home() {
        Ok(home) => {
            let model_dir = home.join(vgrep_core::fetch::MODEL_SUBDIR);
            if model_ready(&model_dir) {
                ModelPaths::from_dir(model_dir)
            } else {
                if !args.diagnostics.no_messages {
                    let _ = writeln!(
                        stderr,
                        "vgrep: downloading SigLIP 2 model to {}",
                        model_dir.display()
                    );
                }
                match ensure_model_files(Some(&home)) {
                    Ok(paths) => paths,
                    Err(err) => {
                        if !args.diagnostics.no_messages {
                            let _ = writeln!(stderr, "vgrep: {err}");
                        }
                        return ExitCode::from(2);
                    }
                }
            }
        }
        Err(err) => {
            if !args.diagnostics.no_messages {
                let _ = writeln!(stderr, "vgrep: {err}");
            }
            return ExitCode::from(2);
        }
    };

    let embedder = match Siglip2Embedder::load(&model_paths) {
        Ok(embedder) => embedder,
        Err(err) => {
            if !args.diagnostics.no_messages {
                let _ = writeln!(stderr, "vgrep: {err}");
            }
            return ExitCode::from(2);
        }
    };

    let store = if args.no_index {
        SqliteStore::open_in_memory()
    } else {
        SqliteStore::open_default()
    };
    let store = match store {
        Ok(store) => store,
        Err(err) => {
            if !args.diagnostics.no_messages {
                let _ = writeln!(stderr, "vgrep: {err}");
            }
            return ExitCode::from(2);
        }
    };

    let walker = LocalWalker::default();
    let codec = CoreImageCodec;
    let fetcher = Siglip2ModelFetcher;
    let mut cli_io = CliIo {
        stdin,
        stdout,
        stderr,
        stdin_is_tty: io::stdin().is_terminal(),
        stdout_is_tty: io::stdout().is_terminal(),
        stderr_is_tty: io::stderr().is_terminal(),
        terminal_override: None,
    };

    run_with(
        args,
        embedder,
        store,
        &walker,
        &codec,
        &fetcher,
        &mut cli_io,
    )
}

fn main() -> ExitCode {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    match parse_args(std::env::args_os()) {
        Ok(CliAction::Help(text) | CliAction::Version(text)) => {
            if write!(stdout, "{text}").is_err() || stdout.flush().is_err() {
                return ExitCode::from(2);
            }
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(args)) => run_cli(&args, &mut stdin, &mut stdout, &mut stderr),
        Err(err) => {
            let _ = write!(stderr, "{err}");
            ExitCode::from(2)
        }
    }
}
