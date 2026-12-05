use std::process::ExitCode;

fn main() -> ExitCode {
    println!(
        "vgrep {} (harness ready — CLI implementation tracked in docs/tasks.json T3-cli)",
        vgrep_core::VERSION
    );
    ExitCode::SUCCESS
}
