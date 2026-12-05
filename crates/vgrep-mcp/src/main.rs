use std::process::ExitCode;

use vgrep_mcp::{LocalWorkspace, McpServer, UnconfiguredEngineFactory, serve_stdio};

fn main() -> ExitCode {
    let mut server = McpServer::new(UnconfiguredEngineFactory, LocalWorkspace);
    match serve_stdio(&mut server) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("vgrep-mcp fatal I/O error: {err}");
            ExitCode::FAILURE
        }
    }
}
