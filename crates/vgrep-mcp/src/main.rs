use std::path::{Path, PathBuf};
use std::process::ExitCode;

use vgrep_core::{
    AnyEmbedder, ModelPaths, ModelPreset, Result, SearchEngine, SqliteStore, VgrepError,
    model_ready_for, vgrep_home,
};
use vgrep_mcp::{EngineFactory, LocalWorkspace, McpServer, serve_stdio};

struct PresetEngineFactory {
    preset: ModelPreset,
}

fn store_path_for(home: &Path, preset: ModelPreset) -> PathBuf {
    match preset {
        ModelPreset::Siglip2 => home.join("index.sqlite"),
        ModelPreset::TinyClip => home.join("index-tinyclip.sqlite"),
    }
}

impl EngineFactory for PresetEngineFactory {
    type Embedder = AnyEmbedder;
    type Store = SqliteStore;

    fn create(&mut self) -> Result<SearchEngine<Self::Embedder, Self::Store>> {
        let home = vgrep_home()?;
        let model_dir = self.preset.model_dir(&home);
        if !model_ready_for(&model_dir, self.preset) {
            return Err(VgrepError::Model(format!(
                "model '{}' ({}) is not downloaded yet. Ask the user for permission and run 'vgrep --model {} --fetch-model' first.",
                self.preset.name(),
                self.preset.approx_size_label(),
                self.preset.name()
            )));
        }
        let paths = ModelPaths::from_dir(model_dir);
        let embedder = AnyEmbedder::load(self.preset, &paths)?;
        let store = SqliteStore::open(&store_path_for(&home, self.preset))?;
        SearchEngine::new(embedder, store)
    }
}

fn parse_model_arg() -> Result<ModelPreset> {
    let mut args = std::env::args().skip(1);
    let mut selected = None;
    while let Some(arg) = args.next() {
        if let Some(val) = arg.strip_prefix("--model=") {
            selected = Some(ModelPreset::parse(val)?);
        } else if arg == "--model" {
            let val = args.next().ok_or_else(|| {
                VgrepError::InvalidInput("option '--model' requires an argument".into())
            })?;
            selected = Some(ModelPreset::parse(&val)?);
        } else {
            return Err(VgrepError::InvalidInput(format!(
                "unrecognized argument '{arg}' (supported: --model=siglip2|tinyclip)"
            )));
        }
    }
    match selected {
        Some(preset) => Ok(preset),
        None => ModelPreset::from_env(),
    }
}

fn main() -> ExitCode {
    let preset = match parse_model_arg() {
        Ok(preset) => preset,
        Err(err) => {
            eprintln!("vgrep-mcp: {err}");
            return ExitCode::from(2);
        }
    };
    let mut server = McpServer::new(PresetEngineFactory { preset }, LocalWorkspace);
    match serve_stdio(&mut server) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("vgrep-mcp fatal I/O error: {err}");
            ExitCode::FAILURE
        }
    }
}
