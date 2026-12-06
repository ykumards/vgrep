use std::process::ExitCode;

use vgrep_core::{
    ModelPaths, Result, SearchEngine, Siglip2Embedder, SqliteStore, VgrepError, model_ready,
    vgrep_home,
};
use vgrep_mcp::{EngineFactory, LocalWorkspace, McpServer, serve_stdio};

struct Siglip2EngineFactory;

impl EngineFactory for Siglip2EngineFactory {
    type Embedder = Siglip2Embedder;
    type Store = SqliteStore;

    fn create(&mut self) -> Result<SearchEngine<Self::Embedder, Self::Store>> {
        let home = vgrep_home()?;
        let model_dir = home.join(vgrep_core::fetch::MODEL_SUBDIR);
        if !model_ready(&model_dir) {
            return Err(VgrepError::Model(
                "SigLIP 2 model (~1.53 GB) is not downloaded yet. Ask the user for permission and run 'vgrep --fetch-model' first.".into(),
            ));
        }
        let paths = ModelPaths::from_dir(model_dir);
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
