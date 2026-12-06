use std::io::{BufReader, Cursor, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, GenericImageView, ImageBuffer, Rgb, Rgba};
use serde_json::{Value, json};
use tempfile::TempDir;
use vgrep_core::SearchEngine;
use vgrep_core::test_doubles::{FakeEmbedder, InMemoryStore};
use vgrep_mcp::{
    INVALID_PARAMS, INVALID_REQUEST, LocalWorkspace, METHOD_NOT_FOUND, McpServer, PARSE_ERROR,
    PrebuiltEngineFactory, UnconfiguredEngineFactory, WalkRequest, WorkspaceOps,
};

fn build_test_server()
-> McpServer<PrebuiltEngineFactory<FakeEmbedder, InMemoryStore>, LocalWorkspace> {
    let engine = SearchEngine::new(FakeEmbedder::default(), InMemoryStore::new()).unwrap();
    McpServer::new(PrebuiltEngineFactory::new(engine), LocalWorkspace)
}

fn write_solid_rgb_png(path: &Path, width: u32, height: u32, rgb: [u8; 3]) {
    let img = ImageBuffer::from_pixel(width, height, Rgb(rgb));
    DynamicImage::ImageRgb8(img).save(path).unwrap();
}

fn write_solid_rgba_png(path: &Path, width: u32, height: u32, rgba: [u8; 4]) {
    let img = ImageBuffer::from_pixel(width, height, Rgba(rgba));
    DynamicImage::ImageRgba8(img).save(path).unwrap();
}

fn send_lines<F, W, O>(server: &mut McpServer<F, W, O>, lines: &[Value]) -> Vec<Value>
where
    F: vgrep_mcp::EngineFactory,
    W: WorkspaceOps + Sync,
    O: vgrep_mcp::OcrEngineFactory,
{
    let mut input = String::new();
    for line in lines {
        input.push_str(&serde_json::to_string(line).unwrap());
        input.push('\n');
    }
    let reader = BufReader::new(Cursor::new(input.into_bytes()));
    let mut out = Vec::new();
    server.serve(reader, &mut out).unwrap();
    let stdout_str = String::from_utf8(out).unwrap();
    stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn call_tool<F, W, O>(
    server: &mut McpServer<F, W, O>,
    id: i64,
    name: &str,
    arguments: &Value,
) -> Value
where
    F: vgrep_mcp::EngineFactory,
    W: WorkspaceOps + Sync,
    O: vgrep_mcp::OcrEngineFactory,
{
    let responses = send_lines(
        server,
        &[json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        })],
    );
    assert_eq!(responses.len(), 1);
    responses.into_iter().next().unwrap()
}

#[test]
fn initialize_notifications_ping_and_clean_eof() {
    let mut server = build_test_server();
    let raw_input = [
        "",
        "   ",
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": "init-1",
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "1.0.0" }
            }
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": { "requestId": "init-1" }
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "ping"
        }))
        .unwrap(),
    ]
    .join("\n");

    let reader = BufReader::new(Cursor::new(format!("{raw_input}\n").into_bytes()));
    let mut out = Vec::new();
    server.serve(reader, &mut out).unwrap();

    let lines: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["jsonrpc"], "2.0");
    assert_eq!(lines[0]["id"], "init-1");
    assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "vgrep-mcp");
    assert_eq!(
        lines[0]["result"]["serverInfo"]["version"],
        vgrep_core::VERSION
    );
    assert_eq!(
        lines[0]["result"]["capabilities"]["tools"]["listChanged"],
        false
    );

    assert_eq!(lines[1]["jsonrpc"], "2.0");
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[1]["result"], json!({}));
}

#[test]
fn jsonrpc_error_codes_cover_malformed_and_invalid_inputs() {
    let mut server = build_test_server();
    let raw_input = [
        "{not valid json",
        "[1, 2, 3]",
        &serde_json::to_string(&json!({
            "jsonrpc": "1.0",
            "id": 10,
            "method": "ping"
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": true,
            "method": "ping"
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 11
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "resources/list"
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": { "name": "unknown_tool", "arguments": {} }
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": { "name": "search_images", "arguments": { "query": "red", "max_results": 0 } }
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": { "name": "search_images", "arguments": { "query": "red", "sort": "invalid" } }
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": { "name": "preview_images", "arguments": { "paths": [] } }
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 17,
            "method": "tools/call",
            "params": { "name": "preview_images", "arguments": { "paths": ["a.png"], "format": "webp" } }
        }))
        .unwrap(),
        &serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 18,
            "method": "tools/call",
            "params": { "name": "preview_images", "arguments": { "paths": ["a.png"], "quality": 0 } }
        }))
        .unwrap(),
    ]
    .join("\n");

    let reader = BufReader::new(Cursor::new(format!("{raw_input}\n").into_bytes()));
    let mut out = Vec::new();
    server.serve(reader, &mut out).unwrap();

    let responses: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert_eq!(responses.len(), 12);
    assert_eq!(responses[0]["error"]["code"], PARSE_ERROR);
    assert_eq!(responses[0]["id"], Value::Null);
    assert_eq!(responses[1]["error"]["code"], INVALID_REQUEST);
    assert_eq!(responses[2]["error"]["code"], INVALID_REQUEST);
    assert_eq!(responses[2]["id"], 10);
    assert_eq!(responses[3]["error"]["code"], INVALID_REQUEST);
    assert_eq!(responses[3]["id"], Value::Null);
    assert_eq!(responses[4]["error"]["code"], INVALID_REQUEST);
    assert_eq!(responses[4]["id"], 11);
    assert_eq!(responses[5]["error"]["code"], METHOD_NOT_FOUND);
    assert_eq!(responses[5]["id"], 12);
    for resp in &responses[6..] {
        assert_eq!(resp["error"]["code"], INVALID_PARAMS);
    }
}

#[test]
fn tools_list_exposes_all_four_tools_with_schemas() {
    let mut server = build_test_server();
    let responses = send_lines(
        &mut server,
        &[json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list"
        })],
    );
    assert_eq!(responses.len(), 1);
    let tools = responses[0]["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        vec![
            "search_images",
            "find_similar_images",
            "index_directory",
            "preview_images",
            "ocr_search",
            "extract_text"
        ]
    );
    for tool in tools {
        assert_eq!(tool["inputSchema"]["type"], "object");
        assert!(tool["inputSchema"]["properties"].is_object());
    }
    let preview_schema = &tools[3]["inputSchema"]["properties"];
    assert_eq!(
        preview_schema["format"]["enum"],
        json!(["jpeg", "jpg", "png"])
    );
    assert_eq!(preview_schema["max_dimension"]["minimum"], 32);
    assert_eq!(preview_schema["max_dimension"]["maximum"], 2048);
}

fn populate_fixture_tree(root: &Path) {
    std::fs::create_dir_all(root.join("sub")).unwrap();
    std::fs::create_dir_all(root.join("ignored")).unwrap();

    write_solid_rgb_png(&root.join("red.png"), 16, 16, [245, 10, 10]);
    write_solid_rgb_png(&root.join("green.png"), 16, 16, [10, 245, 10]);
    write_solid_rgb_png(&root.join("blue.png"), 16, 16, [10, 10, 245]);
    write_solid_rgb_png(&root.join("sub/bright_red.png"), 16, 16, [250, 20, 20]);
    write_solid_rgb_png(&root.join("ignored/skip_red.png"), 16, 16, [255, 0, 0]);
    std::fs::write(root.join("broken.png"), b"not a valid png header").unwrap();
    std::fs::write(root.join("notes.txt"), b"not an image").unwrap();
}

#[test]
fn index_directory_caches_embeddings_and_negative_entries() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    populate_fixture_tree(root);

    let mut server = build_test_server();

    let idx1 = call_tool(
        &mut server,
        1,
        "index_directory",
        &json!({
            "path": root.to_string_lossy(),
            "exclude_dir": ["ignored"]
        }),
    );
    assert_eq!(idx1["result"]["isError"], false);
    let idx1_body: Value =
        serde_json::from_str(idx1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(idx1_body["stats"]["total_candidates"], 5);
    assert_eq!(idx1_body["stats"]["newly_embedded"], 4);
    assert_eq!(idx1_body["stats"]["skipped_unreadable"], 1);
    assert_eq!(idx1_body["warnings"].as_array().unwrap().len(), 1);

    let idx2 = call_tool(
        &mut server,
        2,
        "index_directory",
        &json!({
            "path": root.to_string_lossy(),
            "exclude_dir": ["ignored"]
        }),
    );
    let idx2_body: Value =
        serde_json::from_str(idx2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(idx2_body["stats"]["cache_hits"], 5);
    assert_eq!(idx2_body["stats"]["newly_embedded"], 0);
    assert_eq!(idx2_body["stats"]["skipped_unreadable"], 1);

    let missing = call_tool(
        &mut server,
        3,
        "index_directory",
        &json!({
            "path": root.join("does_not_exist").to_string_lossy()
        }),
    );
    assert_eq!(missing["result"]["isError"], true);
}

fn parse_tool_body(resp: &Value) -> Value {
    serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
}

#[test]
fn search_images_ranks_and_filters() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    populate_fixture_tree(root);

    let mut server = build_test_server();

    let search1 = call_tool(
        &mut server,
        1,
        "search_images",
        &json!({
            "query": "red",
            "path": root.to_string_lossy(),
            "exclude_dir": ["ignored"],
            "threshold": 0.85
        }),
    );
    assert_eq!(search1["result"]["isError"], false);
    let first_body = parse_tool_body(&search1);
    assert_eq!(first_body["matches"].as_array().unwrap().len(), 2);
    assert_eq!(first_body["stats"]["newly_embedded"], 4);

    let search_multi = call_tool(
        &mut server,
        2,
        "search_images",
        &json!({
            "queries": ["green", "blue"],
            "path": root.to_string_lossy(),
            "exclude_dir": ["ignored"],
            "exclude": ["*blue*"],
            "threshold": 0.85,
            "sort": "path",
            "max_results": 1
        }),
    );
    let multi_body = parse_tool_body(&search_multi);
    let multi_matches = multi_body["matches"].as_array().unwrap();
    assert_eq!(multi_matches.len(), 1);
    assert!(
        multi_matches[0]["path"]
            .as_str()
            .unwrap()
            .ends_with("green.png")
    );
    assert_eq!(multi_body["stats"]["total_candidates"], 4);
    assert_eq!(multi_body["stats"]["cache_hits"], 4);

    let search_include = call_tool(
        &mut server,
        3,
        "search_images",
        &json!({
            "query": "red",
            "path": root.to_string_lossy(),
            "include": ["bright_?ed.png"],
            "threshold": 0.85
        }),
    );
    let include_body = parse_tool_body(&search_include);
    assert_eq!(include_body["stats"]["total_candidates"], 1);
    let include_matches = include_body["matches"].as_array().unwrap();
    assert_eq!(include_matches.len(), 1);
    assert!(
        include_matches[0]["path"]
            .as_str()
            .unwrap()
            .ends_with("bright_red.png")
    );
}

#[test]
fn search_images_handles_non_recursive_invert_and_missing_dir() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    populate_fixture_tree(root);

    let mut server = build_test_server();

    let search_non_recursive = call_tool(
        &mut server,
        1,
        "search_images",
        &json!({
            "query": "red",
            "path": root.to_string_lossy(),
            "recursive": false,
            "threshold": 0.85
        }),
    );
    let flat_body = parse_tool_body(&search_non_recursive);
    let flat_matches = flat_body["matches"].as_array().unwrap();
    assert_eq!(flat_matches.len(), 1);
    assert!(
        flat_matches[0]["path"]
            .as_str()
            .unwrap()
            .ends_with("red.png")
    );

    let search_inverted = call_tool(
        &mut server,
        2,
        "search_images",
        &json!({
            "query": "red",
            "path": root.to_string_lossy(),
            "exclude_dir": ["ignored"],
            "threshold": 0.85,
            "invert": true,
            "sort": "path"
        }),
    );
    let inv_body = parse_tool_body(&search_inverted);
    let inv_paths: Vec<&str> = inv_body["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["path"].as_str().unwrap())
        .collect();
    assert_eq!(inv_paths.len(), 2);
    assert!(inv_paths[0].ends_with("blue.png"));
    assert!(inv_paths[1].ends_with("green.png"));

    let missing_dir = call_tool(
        &mut server,
        3,
        "search_images",
        &json!({
            "query": "red",
            "path": root.join("missing_dir").to_string_lossy()
        }),
    );
    assert_eq!(missing_dir["result"]["isError"], true);
}

#[test]
fn find_similar_images_handles_include_self_and_errors() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let query_path = root.join("red_query.png");
    let copy_path = root.join("red_copy.png");
    let blue_path = root.join("blue.png");

    write_solid_rgb_png(&query_path, 16, 16, [240, 15, 15]);
    write_solid_rgb_png(&copy_path, 16, 16, [235, 20, 20]);
    write_solid_rgb_png(&blue_path, 16, 16, [10, 10, 240]);

    let mut server = build_test_server();

    let exclude_self = call_tool(
        &mut server,
        1,
        "find_similar_images",
        &json!({
            "image_path": query_path.to_string_lossy(),
            "path": root.to_string_lossy(),
            "threshold": 0.90,
            "include_self": false
        }),
    );
    assert_eq!(exclude_self["result"]["isError"], false);
    let es_body: Value = serde_json::from_str(
        exclude_self["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let es_matches = es_body["matches"].as_array().unwrap();
    assert_eq!(es_matches.len(), 1);
    assert!(
        es_matches[0]["path"]
            .as_str()
            .unwrap()
            .ends_with("red_copy.png")
    );

    let include_self = call_tool(
        &mut server,
        2,
        "find_similar_images",
        &json!({
            "image_path": query_path.to_string_lossy(),
            "path": root.to_string_lossy(),
            "threshold": 0.90,
            "include_self": true
        }),
    );
    let is_body: Value = serde_json::from_str(
        include_self["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(is_body["matches"].as_array().unwrap().len(), 2);

    let missing_query = call_tool(
        &mut server,
        3,
        "find_similar_images",
        &json!({
            "image_path": root.join("missing.png").to_string_lossy(),
            "path": root.to_string_lossy()
        }),
    );
    assert_eq!(missing_query["result"]["isError"], true);
}

#[test]
fn preview_images_resizes_without_upscaling_and_encodes_png_and_jpeg() {
    let tmp = TempDir::new().unwrap();
    let large_png = tmp.path().join("wide_rgba.png");
    let small_png = tmp.path().join("tiny.png");

    write_solid_rgba_png(&large_png, 1024, 512, [40, 120, 220, 200]);
    write_solid_rgb_png(&small_png, 64, 32, [20, 200, 80]);

    let mut server = build_test_server();

    let png_resp = call_tool(
        &mut server,
        1,
        "preview_images",
        &json!({
            "paths": [
                large_png.to_string_lossy(),
                small_png.to_string_lossy()
            ],
            "max_dimension": 256,
            "format": "png"
        }),
    );
    assert_eq!(png_resp["result"]["isError"], false);
    let png_content = png_resp["result"]["content"].as_array().unwrap();
    assert_eq!(png_content.len(), 4);

    let meta_large: Value = serde_json::from_str(png_content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(meta_large["original_width"], 1024);
    assert_eq!(meta_large["original_height"], 512);
    assert_eq!(meta_large["width"], 256);
    assert_eq!(meta_large["height"], 128);
    assert_eq!(png_content[1]["type"], "image");
    assert_eq!(png_content[1]["mimeType"], "image/png");
    let decoded_large_bytes = STANDARD
        .decode(png_content[1]["data"].as_str().unwrap())
        .unwrap();
    let decoded_large = image::load_from_memory(&decoded_large_bytes).unwrap();
    assert_eq!(decoded_large.dimensions(), (256, 128));

    let meta_small: Value = serde_json::from_str(png_content[2]["text"].as_str().unwrap()).unwrap();
    assert_eq!(meta_small["width"], 64);
    assert_eq!(meta_small["height"], 32);
    let decoded_small_bytes = STANDARD
        .decode(png_content[3]["data"].as_str().unwrap())
        .unwrap();
    let decoded_small = image::load_from_memory(&decoded_small_bytes).unwrap();
    assert_eq!(decoded_small.dimensions(), (64, 32));

    let jpeg_resp = call_tool(
        &mut server,
        2,
        "preview_images",
        &json!({
            "paths": [large_png.to_string_lossy()],
            "max_dimension": 256,
            "format": "jpeg",
            "quality": 80
        }),
    );
    assert_eq!(jpeg_resp["result"]["isError"], false);
    let jpeg_content = jpeg_resp["result"]["content"].as_array().unwrap();
    assert_eq!(jpeg_content[1]["type"], "image");
    assert_eq!(jpeg_content[1]["mimeType"], "image/jpeg");
    let decoded_jpeg_bytes = STANDARD
        .decode(jpeg_content[1]["data"].as_str().unwrap())
        .unwrap();
    let decoded_jpeg = image::load_from_memory(&decoded_jpeg_bytes).unwrap();
    assert_eq!(decoded_jpeg.dimensions(), (256, 128));

    let missing_resp = call_tool(
        &mut server,
        3,
        "preview_images",
        &json!({
            "paths": [tmp.path().join("nope.png").to_string_lossy()]
        }),
    );
    assert_eq!(missing_resp["result"]["isError"], true);
}

#[test]
fn unconfigured_engine_allows_initialize_and_preview_but_errors_on_search() {
    let tmp = TempDir::new().unwrap();
    let img_path = tmp.path().join("sample.png");
    write_solid_rgb_png(&img_path, 128, 64, [200, 50, 50]);

    let mut server = McpServer::new(UnconfiguredEngineFactory, LocalWorkspace);

    let init = send_lines(
        &mut server,
        &[json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize"
        })],
    );
    assert_eq!(init[0]["result"]["serverInfo"]["name"], "vgrep-mcp");

    let preview = call_tool(
        &mut server,
        2,
        "preview_images",
        &json!({
            "paths": [img_path.to_string_lossy()],
            "format": "png"
        }),
    );
    assert_eq!(preview["result"]["isError"], false);

    let search = call_tool(
        &mut server,
        3,
        "search_images",
        &json!({
            "query": "red",
            "path": tmp.path().to_string_lossy()
        }),
    );
    assert_eq!(search["result"]["isError"], true);
    let msg = search["result"]["content"][0]["text"].as_str().unwrap();
    assert!(msg.contains("not configured"));
}

#[test]
fn compiled_binary_speaks_stdio_jsonrpc_and_exits_cleanly() {
    let tmp = TempDir::new().unwrap();
    let img_path = tmp.path().join("shot.png");
    write_solid_rgb_png(&img_path, 400, 200, [10, 100, 200]);

    let blocker_file = tmp.path().join("not_a_dir");
    std::fs::write(&blocker_file, b"x").unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_vgrep-mcp"))
        .env("VGREP_HOME", &blocker_file)
        .env_remove("HOME")
        .env_remove("XDG_CACHE_HOME")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let messages = [
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2024-11-05" }
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "ping"
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list"
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "preview_images",
                "arguments": {
                    "paths": [img_path.to_string_lossy()],
                    "max_dimension": 200,
                    "format": "png"
                }
            }
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "search_images",
                "arguments": {
                    "query": "blue",
                    "path": tmp.path().to_string_lossy()
                }
            }
        }))
        .unwrap(),
        "{broken".to_owned(),
    ];

    for msg in &messages {
        writeln!(stdin, "{msg}").unwrap();
    }
    drop(stdin);

    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(output.stderr, b"");

    let stdout_str = String::from_utf8(output.stdout).unwrap();
    let responses: Vec<Value> = stdout_str
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    assert_eq!(responses.len(), 6);
    assert_eq!(responses[0]["id"], 1);
    assert_eq!(responses[0]["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(responses[1]["id"], 2);
    assert_eq!(responses[1]["result"], json!({}));
    assert_eq!(responses[2]["id"], 3);
    assert_eq!(responses[2]["result"]["tools"].as_array().unwrap().len(), 6);
    assert_eq!(responses[3]["id"], 4);
    assert_eq!(responses[3]["result"]["isError"], false);
    assert_eq!(
        responses[3]["result"]["content"][1]["mimeType"],
        "image/png"
    );
    assert_eq!(responses[4]["id"], 5);
    assert_eq!(responses[4]["result"]["isError"], true);
    assert_eq!(responses[5]["id"], Value::Null);
    assert_eq!(responses[5]["error"]["code"], PARSE_ERROR);
}

#[cfg(unix)]
#[test]
fn local_workspace_avoids_symlink_loops_and_respects_follow_symlinks() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let sub = root.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    write_solid_rgb_png(&sub.join("img.png"), 8, 8, [100, 100, 100]);
    std::os::unix::fs::symlink(root, sub.join("loop_back")).unwrap();

    let workspace = LocalWorkspace;
    let no_follow = workspace
        .discover_candidates(&WalkRequest::new(root))
        .unwrap();
    assert_eq!(no_follow.candidates.len(), 1);
    assert_eq!(no_follow.warnings, Vec::<String>::new());

    let mut follow_req = WalkRequest::new(root);
    follow_req.follow_symlinks = true;
    let followed = workspace.discover_candidates(&follow_req).unwrap();
    assert_eq!(followed.candidates.len(), 1);
    assert_eq!(followed.warnings.len(), 1);
}

#[test]
fn non_utf8_stdin_emits_parse_error_and_server_stays_alive() {
    let mut server = build_test_server();
    let mut raw = Vec::new();
    raw.extend_from_slice(b"\xff\xfe\xfd\n");
    raw.extend_from_slice(br#"{"jsonrpc":"2.0","id":99,"method":"ping"}"#);
    raw.push(b'\n');

    let reader = BufReader::new(Cursor::new(raw));
    let mut out = Vec::new();
    server.serve(reader, &mut out).unwrap();

    let responses: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0]["id"], Value::Null);
    assert_eq!(responses[0]["error"]["code"], PARSE_ERROR);
    assert_eq!(responses[1]["id"], 99);
    assert_eq!(responses[1]["result"], json!({}));

    let mut child = Command::new(env!("CARGO_BIN_EXE_vgrep-mcp"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"\xff\xfe\xfd\n").unwrap();
    stdin
        .write_all(br#"{"jsonrpc":"2.0","id":100,"method":"ping"}"#)
        .unwrap();
    stdin.write_all(b"\n").unwrap();
    drop(stdin);

    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(output.stderr, b"");

    let bin_responses: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(bin_responses.len(), 2);
    assert_eq!(bin_responses[0]["id"], Value::Null);
    assert_eq!(bin_responses[0]["error"]["code"], PARSE_ERROR);
    assert_eq!(bin_responses[1]["id"], 100);
    assert_eq!(bin_responses[1]["result"], json!({}));
}

#[test]
fn preview_images_rejects_out_of_range_max_dimension_and_accepts_bounds() {
    let tmp = TempDir::new().unwrap();
    let img_path = tmp.path().join("wide.png");
    write_solid_rgb_png(&img_path, 400, 100, [30, 140, 210]);

    let mut server = build_test_server();

    for invalid_dim in [0_u32, 31_u32, 2049_u32] {
        let resp = call_tool(
            &mut server,
            i64::from(invalid_dim) + 1,
            "preview_images",
            &json!({
                "paths": [img_path.to_string_lossy()],
                "max_dimension": invalid_dim
            }),
        );
        assert_eq!(resp["error"]["code"], INVALID_PARAMS);
    }

    let min_bound = call_tool(
        &mut server,
        10,
        "preview_images",
        &json!({
            "paths": [img_path.to_string_lossy()],
            "max_dimension": 32,
            "format": "jpg"
        }),
    );
    assert_eq!(min_bound["result"]["isError"], false);
    let min_meta: Value =
        serde_json::from_str(min_bound["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(min_meta["width"], 32);
    assert_eq!(min_meta["height"], 8);
    assert_eq!(min_bound["result"]["content"][1]["mimeType"], "image/jpeg");

    let max_bound = call_tool(
        &mut server,
        11,
        "preview_images",
        &json!({
            "paths": [img_path.to_string_lossy()],
            "max_dimension": 2048,
            "format": "png"
        }),
    );
    assert_eq!(max_bound["result"]["isError"], false);
    let max_meta: Value =
        serde_json::from_str(max_bound["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(max_meta["width"], 400);
    assert_eq!(max_meta["height"], 100);
}

#[cfg(unix)]
#[test]
fn follow_symlinks_deduplicates_files_and_skips_diamond_dirs_without_warning() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let shared = root.join("shared");
    let dir_a = root.join("dir_a");
    let dir_b = root.join("dir_b");
    std::fs::create_dir_all(&shared).unwrap();
    std::fs::create_dir_all(&dir_a).unwrap();
    std::fs::create_dir_all(&dir_b).unwrap();

    let red = root.join("red.png");
    let blue = shared.join("blue.png");
    write_solid_rgb_png(&red, 16, 16, [245, 10, 10]);
    write_solid_rgb_png(&blue, 16, 16, [10, 10, 245]);

    std::os::unix::fs::symlink(&red, root.join("red_alias.png")).unwrap();
    std::os::unix::fs::symlink(&shared, dir_a.join("link_shared")).unwrap();
    std::os::unix::fs::symlink(&shared, dir_b.join("link_shared")).unwrap();

    let workspace = LocalWorkspace;
    let mut walk_req = WalkRequest::new(root);
    walk_req.follow_symlinks = true;
    let walked = workspace.discover_candidates(&walk_req).unwrap();
    assert_eq!(walked.candidates.len(), 2);
    assert_eq!(walked.warnings, Vec::<String>::new());

    let mut server = build_test_server();
    let search_resp = call_tool(
        &mut server,
        1,
        "search_images",
        &json!({
            "query": "red",
            "path": root.to_string_lossy(),
            "follow_symlinks": true,
            "threshold": 0.85
        }),
    );
    assert_eq!(search_resp["result"]["isError"], false);
    let body = parse_tool_body(&search_resp);
    assert_eq!(body["matches"].as_array().unwrap().len(), 1);
    assert_eq!(body["stats"]["total_candidates"], 2);
    assert_eq!(body["stats"]["newly_embedded"], 2);
    assert_eq!(body["warnings"], json!([]));
}

#[test]
fn relative_subpath_globs_and_exclude_dir_patterns_work() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let sub = root.join("sub");
    let nested = sub.join("nested");
    std::fs::create_dir_all(&nested).unwrap();

    write_solid_rgb_png(&root.join("top.png"), 12, 12, [200, 20, 20]);
    write_solid_rgb_png(&sub.join("sub_keep.png"), 12, 12, [240, 20, 20]);
    write_solid_rgb_png(&sub.join("sub_drop.png"), 12, 12, [240, 20, 20]);
    write_solid_rgb_png(&nested.join("deep.png"), 12, 12, [240, 20, 20]);

    let workspace = LocalWorkspace;

    let mut include_sub = WalkRequest::new(root);
    include_sub.include = vec![concat!("sub/", "*.png").to_owned()];
    include_sub.exclude = vec![concat!("sub/", "*drop*").to_owned()];
    let sub_walk = workspace.discover_candidates(&include_sub).unwrap();
    let sub_names: Vec<String> = sub_walk
        .candidates
        .iter()
        .map(|c| {
            c.display_path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    assert_eq!(sub_names, vec!["sub/nested/deep.png", "sub/sub_keep.png"]);

    let mut excl_trailing = WalkRequest::new(root);
    excl_trailing.exclude_dir = vec!["sub/".to_owned()];
    let trailing_walk = workspace.discover_candidates(&excl_trailing).unwrap();
    assert_eq!(trailing_walk.candidates.len(), 1);
    assert!(
        trailing_walk.candidates[0]
            .display_path
            .ends_with("top.png")
    );

    let mut excl_subpath = WalkRequest::new(root);
    excl_subpath.exclude_dir = vec!["sub/nested".to_owned()];
    let subpath_walk = workspace.discover_candidates(&excl_subpath).unwrap();
    assert_eq!(subpath_walk.candidates.len(), 3);
    assert!(
        !subpath_walk
            .candidates
            .iter()
            .any(|c| c.display_path.ends_with("deep.png"))
    );
}

#[test]
fn protocol_rejects_null_id_and_empty_query_with_queries() {
    let mut server = build_test_server();
    let raw_input = [
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": null,
            "method": "ping"
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "search_images",
                "arguments": {
                    "query": "",
                    "queries": ["red"]
                }
            }
        }))
        .unwrap(),
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_images",
                "arguments": {
                    "query": "   ",
                    "queries": ["red"]
                }
            }
        }))
        .unwrap(),
    ]
    .join("\n");

    let reader = BufReader::new(Cursor::new(format!("{raw_input}\n").into_bytes()));
    let mut out = Vec::new();
    server.serve(reader, &mut out).unwrap();

    let responses: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(responses.len(), 3);
    assert_eq!(responses[0]["id"], Value::Null);
    assert_eq!(responses[0]["error"]["code"], INVALID_REQUEST);
    assert_eq!(responses[1]["id"], 2);
    assert_eq!(responses[1]["error"]["code"], INVALID_PARAMS);
    assert_eq!(responses[2]["id"], 3);
    assert_eq!(responses[2]["error"]["code"], INVALID_PARAMS);
}

#[test]
fn preview_and_decode_apply_exif_orientation() {
    let tmp = TempDir::new().unwrap();
    let jpeg_path = tmp.path().join("oriented.jpg");

    let img = ImageBuffer::from_pixel(400, 200, Rgb([210_u8, 60, 40]));
    let mut raw_jpeg = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut raw_jpeg, 90);
    DynamicImage::ImageRgb8(img)
        .write_with_encoder(encoder)
        .unwrap();
    assert_eq!(&raw_jpeg[..2], &[0xFF, 0xD8]);

    let exif_segment: [u8; 36] = [
        0xFF, 0xE1, 0x00, 0x22, b'E', b'x', b'i', b'f', 0x00, 0x00, b'M', b'M', 0x00, 0x2A, 0x00,
        0x00, 0x00, 0x08, 0x00, 0x01, 0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    let mut oriented_jpeg = Vec::with_capacity(raw_jpeg.len() + exif_segment.len());
    oriented_jpeg.extend_from_slice(&raw_jpeg[..2]);
    oriented_jpeg.extend_from_slice(&exif_segment);
    oriented_jpeg.extend_from_slice(&raw_jpeg[2..]);
    std::fs::write(&jpeg_path, oriented_jpeg).unwrap();

    let workspace = LocalWorkspace;
    let decoded = workspace.decode_image(&jpeg_path).unwrap();
    assert_eq!(decoded.width, 200);
    assert_eq!(decoded.height, 400);

    let mut server = build_test_server();
    let resp = call_tool(
        &mut server,
        1,
        "preview_images",
        &json!({
            "paths": [jpeg_path.to_string_lossy()],
            "max_dimension": 256,
            "format": "jpeg"
        }),
    );
    assert_eq!(resp["result"]["isError"], false);
    let content = resp["result"]["content"].as_array().unwrap();
    let meta: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(meta["original_width"], 200);
    assert_eq!(meta["original_height"], 400);
    assert_eq!(meta["width"], 128);
    assert_eq!(meta["height"], 256);

    let decoded_preview_bytes = STANDARD
        .decode(content[1]["data"].as_str().unwrap())
        .unwrap();
    let decoded_preview = image::load_from_memory(&decoded_preview_bytes).unwrap();
    assert_eq!(decoded_preview.dimensions(), (128, 256));
}

#[test]
fn ocr_search_and_extract_text_work_offline_without_visual_model() {
    use vgrep_core::OcrSearchEngine;
    use vgrep_core::test_doubles::{FakeOcrEngine, InMemoryOcrStore, encode_fake_ocr_rgb};
    use vgrep_mcp::{PrebuiltOcrEngineFactory, UnconfiguredEngineFactory};

    let tmp = TempDir::new().unwrap();
    let img_path = tmp.path().join("screen.png");
    let encoded = encode_fake_ocr_rgb("service boot\nERROR: database timeout\nretrying");
    let rgb = ImageBuffer::<Rgb<u8>, _>::from_raw(encoded.width, encoded.height, encoded.rgb)
        .expect("rgb");
    DynamicImage::ImageRgb8(rgb).save(&img_path).unwrap();

    let ocr_engine =
        OcrSearchEngine::new(FakeOcrEngine::default(), InMemoryOcrStore::new()).unwrap();
    let mut server = McpServer::with_ocr(
        UnconfiguredEngineFactory,
        PrebuiltOcrEngineFactory::new(ocr_engine),
        LocalWorkspace,
    );

    let search_resp = call_tool(
        &mut server,
        1,
        "ocr_search",
        &json!({
            "query": "database timeout",
            "path": tmp.path().to_string_lossy()
        }),
    );
    assert_eq!(search_resp["result"]["isError"], false);
    let body = parse_tool_body(&search_resp);
    assert_eq!(body["returned"], 1);
    assert_eq!(body["matches"][0]["line_matches"][0]["line_number"], 2);

    let extract_resp = call_tool(
        &mut server,
        2,
        "extract_text",
        &json!({
            "paths": [img_path.to_string_lossy()]
        }),
    );
    assert_eq!(extract_resp["result"]["isError"], false);
    let extract_body = parse_tool_body(&extract_resp);
    assert_eq!(extract_body["results"][0]["cached"], true);
    assert_eq!(extract_body["results"][0]["line_count"], 3);
}
