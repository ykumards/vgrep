use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ocr_tools::{OcrEngineFactory, OcrSlot, UnconfiguredOcrFactory};
use crate::tools::{EngineFactory, EngineSlot, ToolDispatchError, dispatch_tool, tool_definitions};
use crate::workspace::WorkspaceOps;

pub const JSONRPC_VERSION: &str = "2.0";
pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;

const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    #[must_use]
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    #[must_use]
    pub fn error(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerInfo {
    pub name: String,
    pub version: String,
}

pub struct McpServer<
    F: EngineFactory,
    W: WorkspaceOps + Sync,
    O: OcrEngineFactory = UnconfiguredOcrFactory,
> {
    engine_slot: EngineSlot<F>,
    ocr_slot: OcrSlot<O>,
    workspace: W,
}

impl<F, W, O> std::fmt::Debug for McpServer<F, W, O>
where
    F: EngineFactory + std::fmt::Debug,
    W: WorkspaceOps + Sync + std::fmt::Debug,
    O: OcrEngineFactory,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpServer")
            .field("workspace", &self.workspace)
            .finish_non_exhaustive()
    }
}

impl<F: EngineFactory, W: WorkspaceOps + Sync> McpServer<F, W, UnconfiguredOcrFactory> {
    #[must_use]
    pub fn new(factory: F, workspace: W) -> Self {
        Self {
            engine_slot: EngineSlot::new(factory),
            ocr_slot: OcrSlot::new(UnconfiguredOcrFactory),
            workspace,
        }
    }
}

impl<F: EngineFactory, W: WorkspaceOps + Sync, O: OcrEngineFactory> McpServer<F, W, O> {
    #[must_use]
    pub fn with_ocr(factory: F, ocr_factory: O, workspace: W) -> Self {
        Self {
            engine_slot: EngineSlot::new(factory),
            ocr_slot: OcrSlot::new(ocr_factory),
            workspace,
        }
    }

    pub fn handle_line(&mut self, line: &str) -> Option<JsonRpcResponse> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }

        let value: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                return Some(JsonRpcResponse::error(
                    Value::Null,
                    PARSE_ERROR,
                    format!("parse error: {err}"),
                ));
            }
        };

        let Some(obj) = value.as_object() else {
            return Some(JsonRpcResponse::error(
                Value::Null,
                INVALID_REQUEST,
                "request must be a JSON object",
            ));
        };

        let id = match obj.get("id") {
            None => None,
            Some(v) if is_valid_request_id(v) => Some(v.clone()),
            Some(_) => {
                return Some(JsonRpcResponse::error(
                    Value::Null,
                    INVALID_REQUEST,
                    "invalid JSON-RPC id type",
                ));
            }
        };

        let version_ok = obj.get("jsonrpc").and_then(Value::as_str) == Some(JSONRPC_VERSION);
        if !version_ok {
            return Some(JsonRpcResponse::error(
                id.unwrap_or(Value::Null),
                INVALID_REQUEST,
                "jsonrpc field must be '2.0'",
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(JsonRpcResponse::error(
                id.unwrap_or(Value::Null),
                INVALID_REQUEST,
                "method field must be a string",
            ));
        };

        let request_id = id?;

        let params = obj.get("params");
        let outcome = match method {
            "initialize" => handle_initialize(params.cloned()),
            "ping" => handle_ping(params),
            "tools/list" => handle_tools_list(params),
            "tools/call" => handle_tools_call(
                params.cloned(),
                &mut self.engine_slot,
                &mut self.ocr_slot,
                &self.workspace,
            ),
            _ => Err((METHOD_NOT_FOUND, format!("method not found: {method}"))),
        };

        match outcome {
            Ok(result) => Some(JsonRpcResponse::ok(request_id, result)),
            Err((code, message)) => Some(JsonRpcResponse::error(request_id, code, message)),
        }
    }

    pub fn serve<R: BufRead, WOut: Write>(
        &mut self,
        mut reader: R,
        mut writer: WOut,
    ) -> io::Result<()> {
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let bytes_read = reader.read_until(b'\n', &mut buf)?;
            if bytes_read == 0 {
                return Ok(());
            }
            let response = match std::str::from_utf8(&buf) {
                Ok(line) => self.handle_line(line),
                Err(err) => Some(JsonRpcResponse::error(
                    Value::Null,
                    PARSE_ERROR,
                    format!("invalid UTF-8 input: {err}"),
                )),
            };
            if let Some(response) = response {
                serde_json::to_writer(&mut writer, &response).map_err(io::Error::other)?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
    }
}

pub fn serve_stdio<F: EngineFactory, W: WorkspaceOps + Sync, O: OcrEngineFactory>(
    server: &mut McpServer<F, W, O>,
) -> io::Result<()> {
    let stdin = io::stdin().lock();
    let stdout = io::stdout().lock();
    server.serve(stdin, stdout)
}

fn is_valid_request_id(value: &Value) -> bool {
    value.is_string() || value.is_number()
}

fn handle_initialize(params: Option<Value>) -> Result<Value, (i64, String)> {
    let negotiated_version = match params {
        None | Some(Value::Null) => DEFAULT_PROTOCOL_VERSION.to_owned(),
        Some(Value::Object(map)) => match map.get("protocolVersion") {
            None | Some(Value::Null) => DEFAULT_PROTOCOL_VERSION.to_owned(),
            Some(Value::String(requested)) => {
                if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested.as_str()) {
                    requested.clone()
                } else {
                    DEFAULT_PROTOCOL_VERSION.to_owned()
                }
            }
            Some(_) => {
                return Err((
                    INVALID_PARAMS,
                    "protocolVersion must be a string".to_owned(),
                ));
            }
        },
        Some(_) => {
            return Err((
                INVALID_PARAMS,
                "initialize params must be an object".to_owned(),
            ));
        }
    };

    Ok(json!({
        "protocolVersion": negotiated_version,
        "capabilities": {
            "tools": {
                "listChanged": false
            }
        },
        "serverInfo": ServerInfo {
            name: "vgrep-mcp".to_owned(),
            version: vgrep_core::VERSION.to_owned(),
        }
    }))
}

fn handle_ping(params: Option<&Value>) -> Result<Value, (i64, String)> {
    match params {
        None | Some(Value::Null | Value::Object(_)) => Ok(json!({})),
        Some(_) => Err((INVALID_PARAMS, "ping params must be an object".to_owned())),
    }
}

fn handle_tools_list(params: Option<&Value>) -> Result<Value, (i64, String)> {
    match params {
        None | Some(Value::Null | Value::Object(_)) => Ok(json!({
            "tools": tool_definitions()
        })),
        Some(_) => Err((
            INVALID_PARAMS,
            "tools/list params must be an object".to_owned(),
        )),
    }
}

fn handle_tools_call<F: EngineFactory, W: WorkspaceOps + Sync, O: OcrEngineFactory>(
    params: Option<Value>,
    engine_slot: &mut EngineSlot<F>,
    ocr_slot: &mut OcrSlot<O>,
    workspace: &W,
) -> Result<Value, (i64, String)> {
    let Some(Value::Object(map)) = params else {
        return Err((
            INVALID_PARAMS,
            "tools/call params must be an object".to_owned(),
        ));
    };

    let Some(name) = map.get("name").and_then(Value::as_str) else {
        return Err((
            INVALID_PARAMS,
            "tools/call requires a string 'name' field".to_owned(),
        ));
    };
    if name.trim().is_empty() {
        return Err((
            INVALID_PARAMS,
            "tools/call 'name' must not be empty".to_owned(),
        ));
    }

    let arguments = map.get("arguments").cloned().unwrap_or(Value::Null);
    match dispatch_tool(name, arguments, engine_slot, ocr_slot, workspace) {
        Ok(result) => serde_json::to_value(result).map_err(|err| (INTERNAL_ERROR, err.to_string())),
        Err(ToolDispatchError::InvalidParams(msg)) => Err((INVALID_PARAMS, msg)),
        Err(ToolDispatchError::Internal(msg)) => Err((INTERNAL_ERROR, msg)),
    }
}
