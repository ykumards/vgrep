use std::cell::RefCell;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use flate2::read::ZlibDecoder;
use image::{Rgb, RgbImage};
use serde_json::Value;
use tempfile::TempDir;
use vgrep_cli::{
    CliAction, CliIo, ImageCodec, LocalImageCodec, LocalWalker, ModelFetcher, NoopModelFetcher,
    TerminalCaps, When, parse_args, run_with,
};
use vgrep_core::test_doubles::{FakeEmbedder, InMemoryStore};
use vgrep_core::{CachedEntry, DecodedImage, EmbeddingStore, Result, VERSION};

struct SharedStore {
    inner: Rc<RefCell<InMemoryStore>>,
}

impl SharedStore {
    fn new() -> Self {
        Self {
            inner: Rc::new(RefCell::new(InMemoryStore::new())),
        }
    }

    fn share(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }

    fn len(&self) -> usize {
        self.inner.borrow().len()
    }
}

impl EmbeddingStore for SharedStore {
    fn ensure_model(&mut self, model_id: &str, embedding_dim: usize) -> Result<()> {
        self.inner
            .borrow_mut()
            .ensure_model(model_id, embedding_dim)
    }

    fn get(&self, canonical_key: &str) -> Result<Option<CachedEntry>> {
        self.inner.borrow().get(canonical_key)
    }

    fn put_batch(&mut self, entries: &[(String, CachedEntry)]) -> Result<()> {
        self.inner.borrow_mut().put_batch(entries)
    }
}

struct CountingCodec {
    decode_calls: AtomicUsize,
}

impl CountingCodec {
    fn new() -> Self {
        Self {
            decode_calls: AtomicUsize::new(0),
        }
    }

    fn count(&self) -> usize {
        self.decode_calls.load(Ordering::SeqCst)
    }
}

impl ImageCodec for CountingCodec {
    fn decode_file(&self, path: &Path) -> std::result::Result<DecodedImage, String> {
        self.decode_calls.fetch_add(1, Ordering::SeqCst);
        LocalImageCodec.decode_file(path)
    }

    fn decode_bytes(&self, bytes: &[u8]) -> std::result::Result<DecodedImage, String> {
        LocalImageCodec.decode_bytes(bytes)
    }

    fn resize(
        &self,
        image: &DecodedImage,
        width: u32,
        height: u32,
    ) -> std::result::Result<DecodedImage, String> {
        LocalImageCodec.resize(image, width, height)
    }
}

struct RunOutput {
    code: ExitCode,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

impl RunOutput {
    fn stdout_str(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    fn stderr_str(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }

    fn lines(&self) -> Vec<String> {
        self.stdout_str().lines().map(str::to_owned).collect()
    }
}

fn write_solid_png(path: &Path, rgb: [u8; 3], width: u32, height: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    let img = RgbImage::from_pixel(width, height, Rgb(rgb));
    img.save(path).expect("save png");
}

fn write_noise_png(path: &Path, width: u32, height: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    let mut img = RgbImage::new(width, height);
    let mut state: u32 = 0x1234_5678;
    for (_, _, pixel) in img.enumerate_pixels_mut() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let r = (state >> 24) as u8;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let g = (state >> 24) as u8;
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let b = (state >> 24) as u8;
        *pixel = Rgb([r, g, b]);
    }
    img.save(path).expect("save noise png");
}

fn png_bytes(rgb: [u8; 3], width: u32, height: u32) -> Vec<u8> {
    let img = RgbImage::from_pixel(width, height, Rgb(rgb));
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, image::ImageFormat::Png)
        .expect("encode png");
    cursor.into_inner()
}

fn setup_fixture() -> TempDir {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_solid_png(&root.join("red.png"), [230, 15, 15], 32, 32);
    write_solid_png(&root.join("green.png"), [15, 220, 30], 32, 32);
    write_solid_png(&root.join("sub/blue.png"), [15, 30, 230], 32, 32);
    fs::write(root.join("notes.txt"), "not an image").expect("write notes");
    fs::write(root.join("broken.png"), b"\x89PNG\r\n\x1a\nnope").expect("write broken");
    dir
}

fn invoke_in_dir<S: EmbeddingStore, C: ImageCodec>(
    root: &Path,
    cli_flags: &[&str],
    store: S,
    codec: &C,
    stdin_bytes: &[u8],
    stdin_is_tty: bool,
    terminal_override: Option<TerminalCaps>,
) -> RunOutput {
    let mut full_args = vec!["vgrep"];
    full_args.extend_from_slice(cli_flags);
    let parsed = match parse_args(full_args) {
        Ok(CliAction::Run(args)) => args,
        Ok(_) => panic!("unexpected meta action in invoke_in_dir"),
        Err(err) => panic!("unexpected parse error: {err}"),
    };
    let mut stdin = Cursor::new(stdin_bytes);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let walker = LocalWalker::in_dir(root);
    let mut io = CliIo {
        stdin: &mut stdin,
        stdout: &mut stdout,
        stderr: &mut stderr,
        stdin_is_tty,
        stdout_is_tty: false,
        stderr_is_tty: false,
        terminal_override,
    };
    let code = run_with(
        &parsed,
        FakeEmbedder::default(),
        store,
        &walker,
        codec,
        &NoopModelFetcher,
        &mut io,
    );
    RunOutput {
        code,
        stdout,
        stderr,
    }
}

#[test]
fn recursive_ranking_negative_cache_and_mtime_invalidation() {
    let dir = setup_fixture();
    let root = dir.path();
    let store = SharedStore::new();
    let codec = CountingCodec::new();

    let first = invoke_in_dir(
        root,
        &["-rn", "--images=never", "a red square", "."],
        store.share(),
        &codec,
        &[],
        true,
        None,
    );
    assert_eq!(first.code, ExitCode::SUCCESS);
    let lines = first.lines();
    assert_ne!(lines, Vec::<String>::new());
    assert!(lines[0].starts_with("./red.png:"));
    assert!(first.stderr_str().contains("broken.png"));
    assert!(!first.stderr_str().contains("notes.txt"));
    assert_eq!(codec.count(), 4);
    assert_eq!(store.len(), 4);

    let second = invoke_in_dir(
        root,
        &["--index", "-r", "--json", "."],
        store.share(),
        &codec,
        &[],
        true,
        None,
    );
    assert_eq!(second.code, ExitCode::SUCCESS);
    assert_eq!(codec.count(), 4);
    let second_json: Value = serde_json::from_slice(&second.stdout).expect("json");
    assert_eq!(second_json["stats"]["cache_hits"], 4);
    assert_eq!(second_json["stats"]["newly_embedded"], 0);
    assert_eq!(second_json["stats"]["skipped_unreadable"], 1);

    let red_path = root.join("red.png");
    let file = fs::OpenOptions::new()
        .write(true)
        .open(&red_path)
        .expect("open red");
    let bumped = SystemTime::UNIX_EPOCH + Duration::from_secs(2_000_000_000);
    file.set_modified(bumped).expect("set_modified");
    drop(file);

    let third = invoke_in_dir(
        root,
        &["--index", "-r", "--json", "."],
        store.share(),
        &codec,
        &[],
        true,
        None,
    );
    assert_eq!(third.code, ExitCode::SUCCESS);
    assert_eq!(codec.count(), 5);
    let third_json: Value = serde_json::from_slice(&third.stdout).expect("json");
    assert_eq!(third_json["stats"]["cache_hits"], 3);
    assert_eq!(third_json["stats"]["newly_embedded"], 1);
}

#[test]
fn walk_errors_return_exit_2_and_respect_no_messages() {
    let dir = setup_fixture();
    let root = dir.path();

    let dir_err = invoke_in_dir(
        root,
        &["red", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(dir_err.code, ExitCode::from(2));
    assert!(dir_err.stderr_str().contains("Is a directory"));

    let missing_err = invoke_in_dir(
        root,
        &["red", "missing.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(missing_err.code, ExitCode::from(2));
    assert!(
        missing_err
            .stderr_str()
            .contains("No such file or directory")
    );

    let silent_err = invoke_in_dir(
        root,
        &["-s", "red", "missing.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(silent_err.code, ExitCode::from(2));
    assert_eq!(silent_err.stderr, b"");
}

#[cfg(unix)]
#[test]
fn recursive_symlink_and_dereference_loop_handling() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_solid_png(&root.join("real.png"), [240, 10, 10], 16, 16);
    fs::create_dir_all(root.join("sub")).expect("mkdir");
    symlink(root.join("real.png"), root.join("sub/link.png")).expect("symlink file");
    symlink(root, root.join("sub/loop")).expect("symlink loop");

    let non_deref = invoke_in_dir(
        root,
        &["-rl", "-t", "-1", "red", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(non_deref.code, ExitCode::SUCCESS);
    assert_eq!(non_deref.lines(), vec!["./real.png"]);

    let deref = invoke_in_dir(
        root,
        &["-Rl", "-t", "-1", "red", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(deref.code, ExitCode::from(2));
    assert!(deref.stderr_str().contains("recursive directory loop"));
    assert!(deref.lines().contains(&"./sub/link.png".to_owned()));
}

#[test]
fn output_modes_list_count_quiet_and_no_match() {
    let dir = setup_fixture();
    let root = dir.path();

    let list_one = invoke_in_dir(
        root,
        &[
            "-l",
            "-m",
            "1",
            "a blue square",
            "red.png",
            "green.png",
            "sub/blue.png",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(list_one.code, ExitCode::SUCCESS);
    assert_eq!(list_one.lines(), vec!["sub/blue.png"]);

    let list_nul = invoke_in_dir(
        root,
        &["-lZ", "-m2", "-t", "-1", "red", "red.png", "green.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(list_nul.code, ExitCode::SUCCESS);
    assert_eq!(list_nul.stdout, b"red.png\0green.png\0");

    let counted = invoke_in_dir(
        root,
        &[
            "-c",
            "-t",
            "-1",
            "anything",
            "red.png",
            "green.png",
            "sub/blue.png",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(counted.code, ExitCode::SUCCESS);
    assert_eq!(counted.stdout, b"3\n");

    let quiet_ok = invoke_in_dir(
        root,
        &["-q", "-t", "-1", "anything", "red.png", "missing.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(quiet_ok.code, ExitCode::SUCCESS);
    assert_eq!(quiet_ok.stdout, b"");

    let no_match = invoke_in_dir(
        root,
        &["-t", "1.01", "a red square", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(no_match.code, ExitCode::from(1));
    assert_eq!(no_match.stdout, b"");
}

#[test]
fn output_modes_invert_non_matches_score_only_and_max_zero() {
    let dir = setup_fixture();
    let root = dir.path();

    let inverted_bare = invoke_in_dir(
        root,
        &["-v", "-t", "1.01", "-r", "--sort=path", "a red square"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(inverted_bare.code, ExitCode::SUCCESS);
    assert_eq!(
        inverted_bare.lines(),
        vec!["green.png", "red.png", "sub/blue.png"]
    );

    let non_matches = invoke_in_dir(
        root,
        &["-L", "-t", "1.01", "a red square", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(non_matches.code, ExitCode::SUCCESS);
    assert_eq!(non_matches.lines(), vec!["red.png"]);

    let score_only = invoke_in_dir(
        root,
        &["-hn", "-t", "-1", "red", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(score_only.code, ExitCode::SUCCESS);
    let score_lines = score_only.lines();
    assert_eq!(score_lines.len(), 1);
    assert!(score_lines[0].parse::<f32>().is_ok());

    let max_zero = invoke_in_dir(
        root,
        &["-m", "0", "-t", "-1", "red", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(max_zero.code, ExitCode::from(1));
}

#[test]
fn multi_pattern_files_stdin_patterns_and_globs() {
    let dir = setup_fixture();
    let root = dir.path();

    let multi_e = invoke_in_dir(
        root,
        &[
            "-rn",
            "-e",
            "a green square",
            "-e",
            "a blue square",
            "-m",
            "2",
            ".",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(multi_e.code, ExitCode::SUCCESS);
    let mut matched_paths: Vec<String> = multi_e
        .lines()
        .into_iter()
        .map(|l| l.split(':').next().unwrap_or("").to_owned())
        .collect();
    matched_paths.sort();
    assert_eq!(matched_paths, vec!["./green.png", "./sub/blue.png"]);

    let pat_file = root.join("patterns.txt");
    fs::write(&pat_file, "a green square\r\n\r\na blue square\r\n").expect("write patterns");
    let pat_arg = pat_file.to_str().expect("utf8 path");
    let from_file = invoke_in_dir(
        root,
        &["-r", "-m2", "-f", pat_arg, "--sort=path", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(from_file.code, ExitCode::SUCCESS);
    assert_eq!(from_file.lines(), vec!["./green.png", "./sub/blue.png"]);

    let from_stdin = invoke_in_dir(
        root,
        &["-r", "-m2", "-f", "-", "--sort=path", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        b"a green square\n\na blue square\n",
        false,
        None,
    );
    assert_eq!(from_stdin.code, ExitCode::SUCCESS);
    assert_eq!(from_stdin.lines(), vec!["./green.png", "./sub/blue.png"]);

    let globbed = invoke_in_dir(
        root,
        &[
            "-r",
            "--include=*e*.png",
            "--exclude=g*",
            "--exclude-dir=sub",
            "-t",
            "-1",
            "anything",
            ".",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(globbed.code, ExitCode::SUCCESS);
    assert_eq!(globbed.lines(), vec!["./red.png"]);
}

#[test]
fn stdin_image_piping_and_explicit_dash_and_errors() {
    let dir = setup_fixture();
    let root = dir.path();
    let red_bytes = png_bytes([240, 10, 10], 16, 16);

    let piped = invoke_in_dir(
        root,
        &["-n", "a red square"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &red_bytes,
        false,
        None,
    );
    assert_eq!(piped.code, ExitCode::SUCCESS);
    assert!(piped.lines()[0].starts_with("(standard input):"));

    let dash = invoke_in_dir(
        root,
        &["-n", "a red square", "-"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &red_bytes,
        true,
        None,
    );
    assert_eq!(dash.code, ExitCode::SUCCESS);
    assert!(dash.lines()[0].starts_with("(standard input):"));

    let corrupt = invoke_in_dir(
        root,
        &["-n", "a red square"],
        InMemoryStore::new(),
        &LocalImageCodec,
        b"not an image",
        false,
        None,
    );
    assert_eq!(corrupt.code, ExitCode::from(2));
    assert!(corrupt.stderr_str().contains("(standard input):"));
}

#[test]
fn like_image_similarity_and_missing_and_stdin() {
    let dir = setup_fixture();
    let root = dir.path();
    let green_arg = root.join("green.png");
    let green_str = green_arg.to_str().expect("utf8");

    let sim = invoke_in_dir(
        root,
        &["--like", green_str, "-rn", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(sim.code, ExitCode::SUCCESS);
    assert!(sim.lines()[0].starts_with("./green.png:"));

    let missing = invoke_in_dir(
        root,
        &["--like", "no_such_image.png", "-r", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(missing.code, ExitCode::from(2));

    let green_bytes = png_bytes([15, 220, 30], 16, 16);
    let like_stdin = invoke_in_dir(
        root,
        &["--like", "-", "-rn", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &green_bytes,
        false,
        None,
    );
    assert_eq!(like_stdin.code, ExitCode::SUCCESS);
    assert!(like_stdin.lines()[0].starts_with("./green.png:"));
}

#[test]
fn json_output_is_valid_and_suppresses_terminal_escapes() {
    let dir = setup_fixture();
    let root = dir.path();

    let out = invoke_in_dir(
        root,
        &[
            "--json",
            "--images=always",
            "--color=always",
            "-r",
            "red",
            ".",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(out.code, ExitCode::SUCCESS);
    assert!(!out.stdout.contains(&0x1b));
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid json");
    assert_eq!(parsed["model"], "fake-embedder-v1");
    assert_eq!(parsed["query"]["type"], "text");
    assert_eq!(parsed["query"]["patterns"][0], "red");
    assert_eq!(parsed["invert"], false);
    assert_eq!(parsed["count"], 1);
    assert_eq!(parsed["matches"][0]["path"], "./red.png");
    assert_eq!(parsed["stats"]["total_candidates"], 4);
    assert_eq!(parsed["stats"]["skipped_unreadable"], 1);
    assert_eq!(parsed["warnings"].as_array().map(Vec::len), Some(1));

    let green_path = root.join("green.png");
    let like_json = invoke_in_dir(
        root,
        &[
            "--json",
            "--like",
            green_path.to_str().expect("utf8"),
            "-r",
            ".",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(like_json.code, ExitCode::SUCCESS);
    let like_parsed: Value = serde_json::from_slice(&like_json.stdout).expect("like json");
    assert_eq!(like_parsed["query"]["type"], "image");
}

#[test]
fn no_index_leaves_backing_store_untouched() {
    let dir = setup_fixture();
    let root = dir.path();
    let store = SharedStore::new();

    let out = invoke_in_dir(
        root,
        &["--no-index", "-t", "-1", "red", "green.png"],
        store.share(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(out.code, ExitCode::SUCCESS);
    assert_eq!(store.len(), 0);
}

#[test]
fn kitty_graphics_direct_multichunk_and_tmux_placeholders() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_solid_png(&root.join("red.png"), [240, 10, 10], 32, 32);
    write_noise_png(&root.join("noise.png"), 128, 128);

    let direct = invoke_in_dir(
        root,
        &[
            "--images=always",
            "--color=always",
            "-t",
            "-1",
            "red",
            "red.png",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(direct.code, ExitCode::SUCCESS);
    let direct_text = direct.stdout_str();
    assert!(direct_text.contains("\x1b_Ga=T,q=2,f=24,o=z,"));
    assert!(direct_text.contains(",C=1,m="));
    assert!(direct_text.contains("\x1b[35m"));

    let multichunk = invoke_in_dir(
        root,
        &[
            "--images=always",
            "--rows=8",
            "-t",
            "-1",
            "anything",
            "noise.png",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(multichunk.code, ExitCode::SUCCESS);
    let mc_text = multichunk.stdout_str();
    assert!(mc_text.contains("m=1;"));
    assert!(mc_text.contains("m=0;"));

    let mut b64_payload = String::new();
    let mut header_w = 0u32;
    let mut header_h = 0u32;
    for part in mc_text.split("\x1b_G").skip(1) {
        let body = part.split("\x1b\\").next().expect("apc terminator");
        let (meta, chunk_data) = body.split_once(';').expect("chunk separator");
        if header_w == 0 {
            for kv in meta.split(',') {
                if let Some(val) = kv.strip_prefix("s=") {
                    header_w = val.parse().expect("width");
                } else if let Some(val) = kv.strip_prefix("v=") {
                    header_h = val.parse().expect("height");
                }
            }
        }
        b64_payload.push_str(chunk_data);
    }
    assert!(b64_payload.len() > 4096);
    let compressed = STANDARD.decode(b64_payload.as_bytes()).expect("base64");
    let mut decoder = ZlibDecoder::new(compressed.as_slice());
    let mut inflated = Vec::new();
    decoder.read_to_end(&mut inflated).expect("zlib inflate");
    assert_eq!(inflated.len(), (header_w * header_h * 3) as usize);

    let tmux_caps = TerminalCaps {
        color: false,
        images: true,
        tmux: true,
        columns: 80,
        cell_width: 10,
        cell_height: 20,
        next_image_id: 41,
    };
    let tmux_out = invoke_in_dir(
        root,
        &["--images=always", "--rows=4", "-t", "-1", "red", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        Some(tmux_caps),
    );
    assert_eq!(tmux_out.code, ExitCode::SUCCESS);
    let tmux_bytes = &tmux_out.stdout;
    let tmux_str = tmux_out.stdout_str();
    assert!(tmux_str.contains("\x1bPtmux;\x1b\x1b_Ga=T,"));
    assert!(tmux_str.contains(",U=1,i="));
    assert!(
        tmux_bytes
            .windows(8)
            .any(|w| w == b"\xf4\x8e\xbb\xae\xcc\x8d\xcc\x90")
    );
}

#[test]
fn cli_parser_flags_conflicts_and_last_wins_precedence() {
    match parse_args(["vgrep", "-hn", "-lZ", "-m2", "-t", "-1", "cat", "a.png"]) {
        Ok(CliAction::Run(args)) => {
            assert!(!args.output.with_filename);
            assert!(args.output.show_score);
            assert!(args.output.null);
            assert_eq!(args.max_count, Some(2));
            assert_eq!(args.threshold, Some(-1.0));
            assert_eq!(args.patterns, vec!["cat"]);
            assert_eq!(args.paths, vec![PathBuf::from("a.png")]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    match parse_args([
        "vgrep", "-h", "-H", "-l", "-L", "--images", "--color", "red",
    ]) {
        Ok(CliAction::Run(args)) => {
            assert!(args.output.with_filename);
            assert_eq!(args.output.list_mode, vgrep_cli::ListMode::NonMatches);
            assert_eq!(args.output.images, When::Always);
            assert_eq!(args.output.color, When::Auto);
            assert_eq!(args.patterns, vec!["red"]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    assert!(parse_args(["vgrep", "-t", "nan", "red"]).is_err());
    assert!(parse_args(["vgrep", "-t", "inf", "red"]).is_err());
    assert!(parse_args(["vgrep", "--rows", "0", "red"]).is_err());
    assert!(parse_args(["vgrep", "-j", "0", "red"]).is_err());
    assert!(parse_args(["vgrep", "--like", "a.png", "-e", "red"]).is_err());
    assert!(parse_args(["vgrep", "--like", "a.png", "-f", "p.txt"]).is_err());
}

#[test]
fn compiled_binary_meta_and_usage_errors_and_unwired_exit_2() {
    let bin = env!("CARGO_BIN_EXE_vgrep");

    let help = Command::new(bin).arg("--help").output().expect("run help");
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: vgrep"));

    let version = Command::new(bin).arg("-V").output().expect("run version");
    assert_eq!(version.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&version.stdout),
        format!("vgrep {VERSION}\n")
    );

    let short_h = Command::new(bin).arg("-h").output().expect("run -h");
    assert_eq!(short_h.status.code(), Some(2));

    let bogus = Command::new(bin)
        .args(["--bogus", "x"])
        .output()
        .expect("run bogus");
    assert_eq!(bogus.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bogus.stderr).contains("Try 'vgrep --help'"));

    let empty = Command::new(bin).output().expect("run empty");
    assert_eq!(empty.status.code(), Some(2));

    let missing_val = Command::new(bin).arg("-m").output().expect("run -m");
    assert_eq!(missing_val.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&missing_val.stderr).contains("requires an argument"));

    let blocker_dir = TempDir::new().expect("tempdir");
    let blocker_file = blocker_dir.path().join("not_a_dir");
    fs::write(&blocker_file, b"x").expect("write blocker");
    let bad_home = Command::new(bin)
        .env("VGREP_HOME", &blocker_file)
        .env_remove("HOME")
        .env_remove("XDG_CACHE_HOME")
        .args(["--no-index", "red", "."])
        .output()
        .expect("run with invalid VGREP_HOME");
    assert_eq!(bad_home.status.code(), Some(2));
}

struct OkModelFetcher;

impl ModelFetcher for OkModelFetcher {
    fn fetch(&self, stderr: &mut dyn std::io::Write, _show_progress: bool) -> Result<()> {
        let _ = writeln!(stderr, "fetched");
        Ok(())
    }
}

#[test]
fn index_text_summary_fetch_model_and_stdin_conflicts() {
    let dir = setup_fixture();
    let root = dir.path();

    let indexed = invoke_in_dir(
        root,
        &["--index", "-r", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(indexed.code, ExitCode::SUCCESS);
    assert!(
        indexed
            .stderr_str()
            .contains("vgrep: 4 files, 3 newly indexed")
    );

    let index_dash = invoke_in_dir(
        root,
        &["--index", "-"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        false,
        None,
    );
    assert_eq!(index_dash.code, ExitCode::from(2));

    let patterns_no_path = invoke_in_dir(
        root,
        &["-f", "-", "--sort=path"],
        InMemoryStore::new(),
        &LocalImageCodec,
        b"a red square\n",
        false,
        None,
    );
    assert_eq!(patterns_no_path.code, ExitCode::SUCCESS);
    assert_eq!(patterns_no_path.lines(), vec!["red.png"]);

    let conflict_dash = invoke_in_dir(
        root,
        &["-f", "-", "-"],
        InMemoryStore::new(),
        &LocalImageCodec,
        b"red\n",
        false,
        None,
    );
    assert_eq!(conflict_dash.code, ExitCode::from(2));

    let parsed = match parse_args(["vgrep", "--fetch-model"]) {
        Ok(CliAction::Run(args)) => args,
        other => panic!("unexpected: {other:?}"),
    };
    let mut stdin = Cursor::new(&[][..]);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut io = CliIo {
        stdin: &mut stdin,
        stdout: &mut stdout,
        stderr: &mut stderr,
        stdin_is_tty: true,
        stdout_is_tty: false,
        stderr_is_tty: false,
        terminal_override: None,
    };
    let fetch_ok = run_with(
        &parsed,
        FakeEmbedder::default(),
        InMemoryStore::new(),
        &LocalWalker::in_dir(root),
        &LocalImageCodec,
        &OkModelFetcher,
        &mut io,
    );
    assert_eq!(fetch_ok, ExitCode::SUCCESS);
    assert_eq!(String::from_utf8_lossy(&stderr), "fetched\n");

    let mut stderr_fail = Vec::new();
    let mut io_fail = CliIo {
        stdin: &mut stdin,
        stdout: &mut stdout,
        stderr: &mut stderr_fail,
        stdin_is_tty: true,
        stdout_is_tty: false,
        stderr_is_tty: false,
        terminal_override: None,
    };
    let fetch_err = run_with(
        &parsed,
        FakeEmbedder::default(),
        InMemoryStore::new(),
        &LocalWalker::in_dir(root),
        &LocalImageCodec,
        &NoopModelFetcher,
        &mut io_fail,
    );
    assert_eq!(fetch_err, ExitCode::from(2));
}

#[test]
fn sort_orders_and_null_with_score_and_default_threshold() {
    let dir = setup_fixture();
    let root = dir.path();

    let null_score = invoke_in_dir(
        root,
        &["-nZ", "-t", "-1", "red", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(null_score.code, ExitCode::SUCCESS);
    assert!(null_score.stdout.starts_with(b"red.png\0"));
    assert!(null_score.stdout.ends_with(b"\n"));

    let invert_score_sort = invoke_in_dir(
        root,
        &[
            "-v",
            "-t",
            "1.01",
            "--sort=score",
            "a red square",
            "red.png",
            "sub/blue.png",
        ],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(invert_score_sort.code, ExitCode::SUCCESS);
    assert_eq!(invert_score_sort.lines(), vec!["sub/blue.png", "red.png"]);

    let json_default_thresh = invoke_in_dir(
        root,
        &["--json", "red", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(json_default_thresh.code, ExitCode::SUCCESS);
    let parsed: Value = serde_json::from_slice(&json_default_thresh.stdout).expect("json");
    let thresh = parsed["threshold"].as_f64().expect("threshold float");
    assert!((thresh - 0.7).abs() < 1e-5);
}

#[test]
fn repeated_non_append_flags_use_last_wins_primary_set() {
    match parse_args([
        "vgrep",
        "--sort=path",
        "--sort=none",
        "-t",
        "0.5",
        "-t",
        "0.8",
        "-m",
        "5",
        "-m",
        "2",
        "--color=always",
        "--color=never",
        "--images=always",
        "--images=never",
        "--rows=4",
        "--rows=8",
        "-j",
        "2",
        "-j",
        "4",
        "-r",
        "-r",
        "-R",
        "-R",
        "-H",
        "-H",
        "-l",
        "-l",
        "-n",
        "--score",
        "-v",
        "-v",
        "-i",
        "--no-ignore-case",
        "-c",
        "-c",
        "-q",
        "--silent",
        "-s",
        "-s",
        "-Z",
        "-Z",
        "--json",
        "--json",
        "--no-index",
        "--no-index",
        "red",
    ]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(args.output.sort, vgrep_core::SortOrder::None);
            assert_eq!(args.threshold, Some(0.8));
            assert_eq!(args.max_count, Some(2));
            assert_eq!(args.output.color, When::Never);
            assert_eq!(args.output.images, When::Never);
            assert_eq!(args.output.rows, 8);
            assert_eq!(args.threads, 4);
            assert!(args.walk.recursive);
            assert!(args.walk.dereference);
            assert!(args.output.with_filename);
            assert_eq!(args.output.list_mode, vgrep_cli::ListMode::Matches);
            assert!(args.output.show_score);
            assert!(args.invert);
            assert!(args.count);
            assert!(args.diagnostics.quiet);
            assert!(args.diagnostics.no_messages);
            assert!(args.output.null);
            assert!(args.diagnostics.json);
            assert!(args.no_index);
            assert_eq!(args.patterns, vec!["red"]);
        }
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn repeated_optional_value_and_toggle_flags_use_last_wins() {
    match parse_args([
        "vgrep",
        "-h",
        "-h",
        "-L",
        "-L",
        "--colour=always",
        "--colour=never",
        "--color",
        "--images=never",
        "--images",
        "--no-ignore-case",
        "-i",
        "--like",
        "a.png",
        "--like",
        "b.png",
    ]) {
        Ok(CliAction::Run(args)) => {
            assert!(!args.output.with_filename);
            assert_eq!(args.output.list_mode, vgrep_cli::ListMode::NonMatches);
            assert_eq!(args.output.color, When::Auto);
            assert_eq!(args.output.images, When::Always);
            assert_eq!(args.like, Some(PathBuf::from("b.png")));
        }
        other => panic!("unexpected: {other:?}"),
    }

    match parse_args([
        "vgrep",
        "--color",
        "--color=never",
        "--images",
        "--images=never",
        "red",
    ]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(args.output.color, When::Never);
            assert_eq!(args.output.images, When::Never);
            assert_eq!(args.patterns, vec!["red"]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    match parse_args(["vgrep", "--color=never", "--color", "red", "."]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(args.output.color, When::Auto);
            assert_eq!(args.patterns, vec!["red"]);
            assert_eq!(args.paths, vec![PathBuf::from(".")]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    match parse_args(["vgrep", "--images=never", "--images", "red", "."]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(args.output.images, When::Always);
            assert_eq!(args.patterns, vec!["red"]);
            assert_eq!(args.paths, vec![PathBuf::from(".")]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    assert!(matches!(
        parse_args(["vgrep", "--index", "--index", "."]),
        Ok(CliAction::Run(args)) if args.mode == vgrep_cli::ExecutionMode::Index
    ));
    assert!(matches!(
        parse_args(["vgrep", "--fetch-model", "--fetch-model"]),
        Ok(CliAction::Run(args)) if args.mode == vgrep_cli::ExecutionMode::FetchModel
    ));
    assert!(matches!(
        parse_args(["vgrep", "--help", "--help"]),
        Ok(CliAction::Help(_))
    ));
    assert!(matches!(
        parse_args(["vgrep", "-V", "--version"]),
        Ok(CliAction::Version(_))
    ));
}

#[test]
fn append_flags_accumulate_and_compiled_binary_accepts_repeated_flags() {
    match parse_args([
        "vgrep",
        "-e",
        "a",
        "-e",
        "b",
        "--include",
        "*.png",
        "--include",
        "*.jpg",
        "--exclude",
        "x*",
        "--exclude",
        "y*",
        "--exclude-dir",
        "d1",
        "--exclude-dir",
        "d2",
        ".",
    ]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(args.patterns, vec!["a", "b"]);
            assert_eq!(args.walk.include, vec!["*.png", "*.jpg"]);
            assert_eq!(args.walk.exclude, vec!["x*", "y*"]);
            assert_eq!(args.walk.exclude_dir, vec!["d1", "d2"]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    match parse_args(["vgrep", "-f", "a.txt", "-f", "b.txt", "."]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(
                args.pattern_files,
                vec![PathBuf::from("a.txt"), PathBuf::from("b.txt")]
            );
        }
        other => panic!("unexpected: {other:?}"),
    }

    let blocker_dir = TempDir::new().expect("tempdir");
    let blocker_file = blocker_dir.path().join("not_a_dir");
    fs::write(&blocker_file, b"x").expect("write blocker");
    let bin = env!("CARGO_BIN_EXE_vgrep");
    let repeated_bin = Command::new(bin)
        .env("VGREP_HOME", &blocker_file)
        .env_remove("HOME")
        .env_remove("XDG_CACHE_HOME")
        .args([
            "-t",
            "0.5",
            "-t",
            "0.8",
            "--color=always",
            "--color=never",
            "-m",
            "5",
            "-m",
            "2",
            "-r",
            "-r",
            "--sort=path",
            "--sort=score",
            "--rows=4",
            "--rows=8",
            "-j",
            "2",
            "-j",
            "4",
            "-v",
            "-v",
            "-i",
            "--no-ignore-case",
            "red",
            ".",
        ])
        .output()
        .expect("run repeated flags");
    let repeated_stderr = String::from_utf8_lossy(&repeated_bin.stderr);
    assert!(!repeated_stderr.contains("cannot be used multiple times"));
    assert!(!repeated_stderr.contains("Try 'vgrep --help'"));
    assert_eq!(repeated_bin.status.code(), Some(2));
}

#[test]
fn leading_hyphen_filenames_for_file_and_like() {
    match parse_args(["vgrep", "--like", "-weird.png", "."]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(args.like, Some(PathBuf::from("-weird.png")));
            assert_eq!(args.paths, vec![PathBuf::from(".")]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    match parse_args(["vgrep", "-f", "-weird.txt", "-f", "-more.txt", "."]) {
        Ok(CliAction::Run(args)) => {
            assert_eq!(
                args.pattern_files,
                vec![PathBuf::from("-weird.txt"), PathBuf::from("-more.txt")]
            );
            assert_eq!(args.paths, vec![PathBuf::from(".")]);
        }
        other => panic!("unexpected: {other:?}"),
    }

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();
    write_solid_png(&root.join("-weird.png"), [230, 15, 15], 16, 16);
    write_solid_png(&root.join("other.png"), [15, 30, 230], 16, 16);

    let matched = invoke_in_dir(
        root,
        &["-r", "a red square", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(matched.code, ExitCode::SUCCESS);
    assert_eq!(matched.lines(), vec!["./-weird.png"]);
}

#[test]
fn files_without_match_with_count_follows_count_exit_precedence() {
    let dir = setup_fixture();
    let root = dir.path();

    let zero_count = invoke_in_dir(
        root,
        &["-L", "-c", "-t", "1.01", "a red square", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(zero_count.stdout, b"0\n");
    assert_eq!(zero_count.code, ExitCode::from(1));

    let one_count = invoke_in_dir(
        root,
        &["-L", "-c", "-t", "-1", "a red square", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(one_count.stdout, b"1\n");
    assert_eq!(one_count.code, ExitCode::SUCCESS);

    let json_non_matches = invoke_in_dir(
        root,
        &["-L", "--json", "-t", "1.01", "a red square", "red.png"],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(json_non_matches.code, ExitCode::SUCCESS);
    let parsed: Value = serde_json::from_slice(&json_non_matches.stdout).expect("json");
    assert_eq!(parsed["non_matches"][0]["path"], "red.png");
}

#[test]
fn local_image_codec_supports_non_png_formats_and_colour_alias() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();

    let bmp_img = RgbImage::from_pixel(16, 16, Rgb([235, 10, 10]));
    let bmp_path = root.join("red.bmp");
    bmp_img
        .save_with_format(&bmp_path, image::ImageFormat::Bmp)
        .expect("save bmp");

    let mut gif_bytes = Cursor::new(Vec::new());
    bmp_img
        .write_to(&mut gif_bytes, image::ImageFormat::Gif)
        .expect("encode gif");
    let decoded_gif = LocalImageCodec
        .decode_bytes(&gif_bytes.into_inner())
        .expect("decode gif");
    assert_eq!(decoded_gif.width, 16);
    assert_eq!(decoded_gif.height, 16);

    let decoded_bmp = LocalImageCodec.decode_file(&bmp_path).expect("decode bmp");
    assert_eq!(decoded_bmp.width, 16);
    assert_eq!(decoded_bmp.height, 16);

    let coloured = invoke_in_dir(
        root,
        &["--colour=always", "-rn", "a red square", "."],
        InMemoryStore::new(),
        &LocalImageCodec,
        &[],
        true,
        None,
    );
    assert_eq!(coloured.code, ExitCode::SUCCESS);
    let out = coloured.stdout_str();
    assert!(out.contains("\x1b[35m\x1b[K./red.bmp\x1b[m\x1b[K"));
    assert!(out.contains("\x1b[32m"));
}

#[test]
fn ocr_mode_flags_json_fixed_strings_and_conflicts() {
    use vgrep_cli::{CliAction, CliIo, LocalWalker, NoopModelFetcher, parse_args, run_ocr_with};
    use vgrep_core::test_doubles::{FakeOcrEngine, InMemoryOcrStore, encode_fake_ocr_rgb};

    assert!(parse_args(["vgrep", "--ocr", "--like", "a.png"]).is_err());
    assert!(parse_args(["vgrep", "--ocr", "-t", "0.5", "err"]).is_err());

    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();

    let err_rgb = encode_fake_ocr_rgb("boot ok\nError: connection refused (code 502)\nretry");
    let err_img = RgbImage::from_raw(err_rgb.width, err_rgb.height, err_rgb.rgb).expect("rgb");
    err_img
        .save_with_format(root.join("term.png"), image::ImageFormat::Png)
        .expect("save term");

    let ok_rgb = encode_fake_ocr_rgb("all systems green");
    let ok_img = RgbImage::from_raw(ok_rgb.width, ok_rgb.height, ok_rgb.rgb).expect("rgb");
    ok_img
        .save_with_format(root.join("ok.png"), image::ImageFormat::Png)
        .expect("save ok");

    let run_case = |argv: &[&str]| -> (ExitCode, String) {
        let mut full = vec!["vgrep"];
        full.extend_from_slice(argv);
        let CliAction::Run(args) = parse_args(full).expect("parse") else {
            panic!("expected Run");
        };
        let mut stdin = Cursor::new(Vec::<u8>::new());
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let mut io = CliIo {
            stdin: &mut stdin,
            stdout: &mut stdout,
            stderr: &mut stderr,
            stdin_is_tty: true,
            stdout_is_tty: false,
            stderr_is_tty: false,
            terminal_override: None,
        };
        let code = run_ocr_with(
            &args,
            FakeOcrEngine::default(),
            InMemoryOcrStore::new(),
            &LocalWalker::in_dir(root),
            &LocalImageCodec,
            &NoopModelFetcher,
            &mut io,
        );
        (code, String::from_utf8(stdout).expect("utf8"))
    };

    let (code, out) = run_case(&["--ocr", "-rn", "connection refused", "."]);
    assert_eq!(code, ExitCode::SUCCESS);
    assert!(out.contains("./term.png:2:Error: connection refused (code 502)"));

    let (code_case, _) = run_case(&["--ocr", "-r", "--no-ignore-case", "error: connection", "."]);
    assert_eq!(code_case, ExitCode::from(1));

    let (code_fixed, out_fixed) = run_case(&["--ocr", "-rF", "--json", "(code 502)", "."]);
    assert_eq!(code_fixed, ExitCode::SUCCESS);
    let parsed: Value = serde_json::from_str(&out_fixed).expect("json");
    assert_eq!(parsed["mode"], "ocr");
    assert_eq!(parsed["count"], 1);
    assert_eq!(parsed["matches"][0]["line_matches"][0]["line_number"], 2);
}
