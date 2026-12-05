use std::io::{self, Write as _};
use std::process::ExitCode;

use vgrep_cli::{CliAction, parse_args};

fn main() -> ExitCode {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    match parse_args(std::env::args_os()) {
        Ok(CliAction::Help(text) | CliAction::Version(text)) => {
            if write!(stdout, "{text}").is_err() || stdout.flush().is_err() {
                return ExitCode::from(2);
            }
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(_args)) => {
            let _ = writeln!(
                stderr,
                "vgrep: SigLIP 2 model and SQLite store are not wired in this standalone build"
            );
            ExitCode::from(2)
        }
        Err(err) => {
            let _ = write!(stderr, "{err}");
            ExitCode::from(2)
        }
    }
}
