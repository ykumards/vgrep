use std::process::ExitCode;

use vgrep_core::{
    ModelPaths, Result, SearchEngine, Siglip2Embedder, SqliteStore, ensure_model_files,
    model_ready, vgrep_home,
};
use vgrep_mcp::{EngineFactory, LocalWorkspace, McpServer, serve_stdio};

struct Siglip2EngineFactory;

impl EngineFactory for Siglip2EngineFactory {
    type Embedder = Siglip2Embedder;
    type Store = SqliteStore;

    fn create(&mut self) -> Result<SearchEngine<Self::Embedder, Self::Store>> {
        let home = vgrep_home()?;
        let model_dir = home.join(vgrep_core::fetch::MODEL_SUBDIR);
        let paths = if model_ready(&model_dir) {
            ModelPaths::from_dir(model_dir)
        } else {
            ensure_model_files(Some(&home))?
        };
        let embedder = Siglip2Embedder::load(&paths)?;
        let store = SqliteStore::open_default()?;
        SearchEngine::new(embedder, store)
    }
}

fn main() -> ExitCode {
    let mut server = McpServer::new(Siglip2EngineFactory, LocalWorkspace);
    match serve_stdio(&mut server) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("vgrep-mcp fatal I/O error: {err}");
            ExitCode::FAILURE
        }
    }
}
