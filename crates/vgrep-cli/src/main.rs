use std::fs::{self, OpenOptions};
use std::io::{self, BufRead as _, IsTerminal as _, Write as _};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};

use vgrep_cli::{
    CliAction, CliArgs, CliIo, ExecutionMode, ImageCodec, LocalWalker, ModelFetcher, parse_args,
    run_with,
};
use vgrep_core::{
    DecodedImage, ModelPaths, Result, Siglip2Embedder, SqliteStore, Tokenizer, decode_image_bytes,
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
                "vgrep: downloading SigLIP 2 model (~1.53 GB) into {}",
                home.display()
            );
        }
        let paths = ensure_model_files(None)?;
        let _ = Tokenizer::load(&paths.tokenizer)?;
        if show_progress {
            let _ = writeln!(stderr, "vgrep: model ready");
        }
        Ok(())
    }
}

fn spawn_background_fetch(home: &Path, stderr: &mut dyn io::Write) -> ExitCode {
    if let Err(err) = fs::create_dir_all(home) {
        let _ = writeln!(stderr, "vgrep: cannot create {}: {err}", home.display());
        return ExitCode::from(2);
    }
    let log_path = home.join("fetch.log");
    let log_file = match OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)
    {
        Ok(file) => file,
        Err(err) => {
            let _ = writeln!(stderr, "vgrep: cannot open {}: {err}", log_path.display());
            return ExitCode::from(2);
        }
    };
    let log_err = match log_file.try_clone() {
        Ok(file) => file,
        Err(err) => {
            let _ = writeln!(stderr, "vgrep: {err}");
            return ExitCode::from(2);
        }
    };
    let exe = match std::env::current_exe() {
        Ok(path) => path,
        Err(err) => {
            let _ = writeln!(stderr, "vgrep: cannot locate executable: {err}");
            return ExitCode::from(2);
        }
    };
    match Command::new(exe)
        .arg("--fetch-model")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
    {
        Ok(child) => {
            let _ = writeln!(
                stderr,
                "vgrep: downloading SigLIP 2 model in background (pid {}, log: {}). Re-run your search once complete.",
                child.id(),
                log_path.display()
            );
            ExitCode::from(2)
        }
        Err(err) => {
            let _ = writeln!(stderr, "vgrep: failed to start background download: {err}");
            ExitCode::from(2)
        }
    }
}

fn handle_missing_model(
    home: &Path,
    no_messages: bool,
    stdin: &mut io::StdinLock<'_>,
    stderr: &mut io::StderrLock<'_>,
) -> ExitCode {
    if !no_messages && io::stdin().is_terminal() && io::stderr().is_terminal() {
        let _ = write!(
            stderr,
            "vgrep: SigLIP 2 model (~1.53 GB) is not downloaded yet.\nDownload in the background to {}? [y/N] ",
            home.join(vgrep_core::fetch::MODEL_SUBDIR).display()
        );
        let _ = stderr.flush();
        let mut answer = String::new();
        if stdin.read_line(&mut answer).is_ok() {
            let trimmed = answer.trim();
            if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
                return spawn_background_fetch(home, stderr);
            }
        }
        let _ = writeln!(
            stderr,
            "vgrep: download skipped. Run 'vgrep --fetch-model' when ready."
        );
        return ExitCode::from(2);
    }

    if !no_messages {
        let _ = writeln!(
            stderr,
            "vgrep: SigLIP 2 model (~1.53 GB) is not downloaded. Run 'vgrep --fetch-model' first."
        );
    }
    ExitCode::from(2)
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
                return handle_missing_model(&home, args.diagnostics.no_messages, stdin, stderr);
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
