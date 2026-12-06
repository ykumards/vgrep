pub mod ocr_tools;
pub mod protocol;
pub mod tools;
pub mod workspace;

pub use ocr_tools::{
    OcrEngineFactory, PrebuiltOcrEngineFactory, UnconfiguredOcrEngine, UnconfiguredOcrFactory,
    UnconfiguredOcrStore,
};

pub use protocol::{
    INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, JSONRPC_VERSION, JsonRpcError,
    JsonRpcResponse, METHOD_NOT_FOUND, McpServer, PARSE_ERROR, ServerInfo, serve_stdio,
};
pub use tools::{
    CallToolResult, ContentBlock, EngineFactory, PrebuiltEngineFactory, ToolDefinition,
    ToolDispatchError, UnconfiguredEmbedder, UnconfiguredEngineFactory, UnconfiguredStore,
    tool_definitions,
};
pub use workspace::{
    LocalWorkspace, PreviewFormat, PreviewOptions, RenderedPreview, WalkOutput, WalkRequest,
    WorkspaceOps, canonical_key_for,
};
