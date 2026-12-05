use std::process::ExitCode;

fn main() -> ExitCode {
    println!(
        "vgrep-mcp {} (harness ready — MCP implementation tracked in docs/tasks.json T4-mcp)",
        vgrep_core::VERSION
    );
    ExitCode::SUCCESS
}
