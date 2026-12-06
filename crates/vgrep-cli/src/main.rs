use std::fs::{self, OpenOptions};
use std::io::{self, BufRead as _, IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use vgrep_cli::{
    CliAction, CliArgs, CliIo, ExecutionMode, ImageCodec, LocalWalker, ModelFetcher, parse_args,
    run_ocr_with, run_with,
};
use vgrep_core::{
    AnyEmbedder, DecodedImage, ModelPaths, ModelPreset, OcrModelPaths, OcrsEngine, Result,
    SqliteOcrStore, SqliteStore, Tokenizer, decode_image_bytes, decode_image_file,
    default_ocr_cache_path, ensure_model_files_for, ensure_ocr_model_files, model_ready_for,
    ocr_model_dir, ocr_model_ready, resize_rgb, vgrep_home,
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

struct PresetModelFetcher {
    preset: ModelPreset,
}

impl ModelFetcher for PresetModelFetcher {
    fn fetch(&self, stderr: &mut dyn io::Write, show_progress: bool) -> Result<()> {
        let home = vgrep_home()?;
        if show_progress {
            let _ = writeln!(
                stderr,
                "vgrep: downloading {} ({}) into {}",
                self.preset.name(),
                self.preset.approx_size_label(),
                self.preset.model_dir(&home).display()
            );
        }
        let paths = ensure_model_files_for(Some(&home), self.preset)?;
        if self.preset == ModelPreset::Siglip2 {
            let _ = Tokenizer::load(&paths.tokenizer)?;
        }
        if show_progress {
            let _ = writeln!(stderr, "vgrep: model '{}' ready", self.preset.name());
        }
        Ok(())
    }
}

fn store_path_for(home: &Path, preset: ModelPreset) -> PathBuf {
    match preset {
        ModelPreset::Siglip2 => home.join("index.sqlite"),
        ModelPreset::TinyClip => home.join("index-tinyclip.sqlite"),
    }
}

fn spawn_background_fetch(
    home: &Path,
    preset: ModelPreset,
    stderr: &mut dyn io::Write,
) -> ExitCode {
    if let Err(err) = fs::create_dir_all(home) {
        let _ = writeln!(stderr, "vgrep: cannot create {}: {err}", home.display());
        return ExitCode::from(2);
    }
    let log_path = home.join(format!("fetch-{}.log", preset.name()));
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
        .args(["--model", preset.name(), "--fetch-model"])
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
    {
        Ok(child) => {
            let _ = writeln!(
                stderr,
                "vgrep: downloading '{}' ({}) in background (pid {}, log: {}). Re-run your search once complete.",
                preset.name(),
                preset.approx_size_label(),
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
    preset: ModelPreset,
    no_messages: bool,
    stdin: &mut io::StdinLock<'_>,
    stderr: &mut io::StderrLock<'_>,
) -> ExitCode {
    let model_dir = preset.model_dir(home);
    if !no_messages && io::stdin().is_terminal() && io::stderr().is_terminal() {
        let _ = write!(
            stderr,
            "vgrep: model '{}' ({}) is not downloaded yet.\nDownload in the background to {}? [y/N] ",
            preset.name(),
            preset.approx_size_label(),
            model_dir.display()
        );
        let _ = stderr.flush();
        let mut answer = String::new();
        if stdin.read_line(&mut answer).is_ok() {
            let trimmed = answer.trim();
            if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
                return spawn_background_fetch(home, preset, stderr);
            }
        }
        let _ = writeln!(
            stderr,
            "vgrep: download skipped. Run 'vgrep --model {} --fetch-model' when ready.",
            preset.name()
        );
        return ExitCode::from(2);
    }

    if !no_messages {
        let _ = writeln!(
            stderr,
            "vgrep: model '{}' ({}) is not downloaded. Run 'vgrep --model {} --fetch-model' first.",
            preset.name(),
            preset.approx_size_label(),
            preset.name()
        );
    }
    ExitCode::from(2)
}

struct OcrModelFetcher;

impl ModelFetcher for OcrModelFetcher {
    fn fetch(&self, stderr: &mut dyn io::Write, show_progress: bool) -> Result<()> {
        let home = vgrep_home()?;
        if show_progress {
            let _ = writeln!(
                stderr,
                "vgrep: downloading ocrs (~12 MB) into {}",
                ocr_model_dir(&home).display()
            );
        }
        let _ = ensure_ocr_model_files(Some(&home))?;
        if show_progress {
            let _ = writeln!(stderr, "vgrep: OCR models ready");
        }
        Ok(())
    }
}

fn spawn_background_ocr_fetch(home: &Path, stderr: &mut dyn io::Write) -> ExitCode {
    if let Err(err) = fs::create_dir_all(home) {
        let _ = writeln!(stderr, "vgrep: cannot create {}: {err}", home.display());
        return ExitCode::from(2);
    }
    let log_path = home.join("fetch-ocrs.log");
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
        .args(["--ocr", "--fetch-model"])
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
    {
        Ok(child) => {
            let _ = writeln!(
                stderr,
                "vgrep: downloading OCR models (~12 MB) in background (pid {}, log: {}). Re-run your search once complete.",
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

fn handle_missing_ocr_model(
    home: &Path,
    no_messages: bool,
    stdin: &mut io::StdinLock<'_>,
    stderr: &mut io::StderrLock<'_>,
) -> ExitCode {
    let dir = ocr_model_dir(home);
    if !no_messages && io::stdin().is_terminal() && io::stderr().is_terminal() {
        let _ = write!(
            stderr,
            "vgrep: OCR models (~12 MB) are not downloaded yet.\nDownload in the background to {}? [y/N] ",
            dir.display()
        );
        let _ = stderr.flush();
        let mut answer = String::new();
        if stdin.read_line(&mut answer).is_ok() {
            let trimmed = answer.trim();
            if trimmed.eq_ignore_ascii_case("y") || trimmed.eq_ignore_ascii_case("yes") {
                return spawn_background_ocr_fetch(home, stderr);
            }
        }
        let _ = writeln!(
            stderr,
            "vgrep: download skipped. Run 'vgrep --ocr --fetch-model' when ready."
        );
        return ExitCode::from(2);
    }

    if !no_messages {
        let _ = writeln!(
            stderr,
            "vgrep: OCR models (~12 MB) are not downloaded. Run 'vgrep --ocr --fetch-model' first."
        );
    }
    ExitCode::from(2)
}

fn run_ocr_cli(
    args: &CliArgs,
    stdin: &mut io::StdinLock<'_>,
    stdout: &mut io::StdoutLock<'_>,
    stderr: &mut io::StderrLock<'_>,
) -> ExitCode {
    let fetcher = OcrModelFetcher;
    if args.mode == ExecutionMode::FetchModel {
        let show_progress = !args.diagnostics.no_messages && io::stderr().is_terminal();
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

    let home = match vgrep_home() {
        Ok(home) => home,
        Err(err) => {
            if !args.diagnostics.no_messages {
                let _ = writeln!(stderr, "vgrep: {err}");
            }
            return ExitCode::from(2);
        }
    };
    let dir = ocr_model_dir(&home);
    if !ocr_model_ready(&dir) {
        return handle_missing_ocr_model(&home, args.diagnostics.no_messages, stdin, stderr);
    }
    let engine = match OcrsEngine::load(&OcrModelPaths::from_dir(dir)) {
        Ok(engine) => engine,
        Err(err) => {
            if !args.diagnostics.no_messages {
                let _ = writeln!(stderr, "vgrep: {err}");
            }
            return ExitCode::from(2);
        }
    };
    let store = if args.no_index {
        SqliteOcrStore::open_in_memory()
    } else {
        default_ocr_cache_path().and_then(SqliteOcrStore::open)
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
    let mut cli_io = CliIo {
        stdin,
        stdout,
        stderr,
        stdin_is_tty: io::stdin().is_terminal(),
        stdout_is_tty: io::stdout().is_terminal(),
        stderr_is_tty: io::stderr().is_terminal(),
        terminal_override: None,
    };

    run_ocr_with(args, engine, store, &walker, &codec, &fetcher, &mut cli_io)
}

fn print_models(stdout: &mut io::StdoutLock<'_>, stderr: &mut io::StderrLock<'_>) -> ExitCode {
    let home = vgrep_home().ok();
    let active = ModelPreset::from_env().unwrap_or_default();
    for preset in ModelPreset::all() {
        let status = match &home {
            Some(dir) if model_ready_for(&preset.model_dir(dir), preset) => "downloaded",
            _ => "not downloaded",
        };
        let marker = if preset == active { "*" } else { " " };
        if writeln!(
            stdout,
            "{marker} {:<10} [{status:<14}] {}",
            preset.name(),
            preset.description()
        )
        .is_err()
        {
            let _ = writeln!(stderr, "vgrep: write error");
            return ExitCode::from(2);
        }
    }
    let ocr_status = match &home {
        Some(dir) if ocr_model_ready(&ocr_model_dir(dir)) => "downloaded",
        _ => "not downloaded",
    };
    if writeln!(
        stdout,
        "  {:<10} [{ocr_status:<14}] Pure-Rust OCR (robertknight/ocrs, ~12 MB, enabled via --ocr)",
        "ocrs"
    )
    .is_err()
    {
        let _ = writeln!(stderr, "vgrep: write error");
        return ExitCode::from(2);
    }
    if stdout.flush().is_err() {
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

fn run_cli(
    args: &CliArgs,
    stdin: &mut io::StdinLock<'_>,
    stdout: &mut io::StdoutLock<'_>,
    stderr: &mut io::StderrLock<'_>,
) -> ExitCode {
    if args.ocr.enabled {
        return run_ocr_cli(args, stdin, stdout, stderr);
    }
    let preset = match args.model {
        Some(p) => p,
        None => match ModelPreset::from_env() {
            Ok(p) => p,
            Err(err) => {
                if !args.diagnostics.no_messages {
                    let _ = writeln!(stderr, "vgrep: {err}");
                }
                return ExitCode::from(2);
            }
        },
    };

    let fetcher = PresetModelFetcher { preset };
    if args.mode == ExecutionMode::FetchModel {
        let show_progress = !args.diagnostics.no_messages && io::stderr().is_terminal();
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

    let home = match vgrep_home() {
        Ok(home) => home,
        Err(err) => {
            if !args.diagnostics.no_messages {
                let _ = writeln!(stderr, "vgrep: {err}");
            }
            return ExitCode::from(2);
        }
    };
    let model_dir = preset.model_dir(&home);
    if !model_ready_for(&model_dir, preset) {
        return handle_missing_model(&home, preset, args.diagnostics.no_messages, stdin, stderr);
    }
    let model_paths = ModelPaths::from_dir(model_dir);

    let embedder = match AnyEmbedder::load(preset, &model_paths) {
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
        SqliteStore::open(&store_path_for(&home, preset))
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
        Ok(CliAction::ListModels) => print_models(&mut stdout, &mut stderr),
        Ok(CliAction::Run(args)) => run_cli(&args, &mut stdin, &mut stdout, &mut stderr),
        Err(err) => {
            let _ = write!(stderr, "{err}");
            ExitCode::from(2)
        }
    }
}
