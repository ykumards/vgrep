use std::env;
use std::fs::File;
use std::io::{self, BufRead, Read};
use std::path::PathBuf;
use std::process::ExitCode;

use vgrep_core::{DecodedImage, Embedder, Siglip2Embedder, Tokenizer};

fn print_row(values: &[f32]) {
    for (idx, v) in values.iter().enumerate() {
        if idx > 0 {
            print!(" ");
        }
        print!("{v:.8}");
    }
    println!();
}

fn read_pixels_file(path: &str, count: usize, side: usize) -> Result<Vec<f32>, String> {
    let total_floats = count * 3 * side * side;
    let mut raw_bytes = vec![0_u8; total_floats * 4];
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    file.read_exact(&mut raw_bytes).map_err(|e| e.to_string())?;
    let mut pixels = Vec::with_capacity(total_floats);
    for chunk in raw_bytes.chunks_exact(4) {
        pixels.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(pixels)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err("usage: siglip2_probe DIR tokens|text|pixels|image|score ...".into());
    }
    let dir = PathBuf::from(&args[1]);
    let cmd = args[2].as_str();

    if cmd == "tokens" {
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line.map_err(|e| e.to_string())?;
            let ids = tokenizer.encode(&line).map_err(|e| e.to_string())?;
            for (idx, id) in ids.iter().enumerate() {
                if idx > 0 {
                    print!(" ");
                }
                print!("{id}");
            }
            println!();
        }
        return Ok(());
    }

    let embedder = Siglip2Embedder::load_from_dir(&dir).map_err(|e| e.to_string())?;

    match cmd {
        "text" => {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.map_err(|e| e.to_string())?;
                let emb = embedder.embed_text(&line).map_err(|e| e.to_string())?;
                print_row(&emb);
            }
        }
        "pixels" => {
            if args.len() != 5 {
                return Err("usage: siglip2_probe DIR pixels FILE N".into());
            }
            let count: usize = args[4]
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let side = embedder.model_info().image_size as usize;
            let pixels = read_pixels_file(&args[3], count, side)?;
            let embeddings = embedder
                .embed_preprocessed_pixels(&pixels, count)
                .map_err(|e| e.to_string())?;
            for emb in embeddings {
                print_row(&emb);
            }
        }
        "image" => {
            if args.len() < 4 {
                return Err("usage: siglip2_probe DIR image PATH...".into());
            }
            for path_str in &args[3..] {
                let img = image::open(path_str)
                    .map_err(|e| format!("{path_str}: {e}"))?
                    .to_rgb8();
                let (width, height) = img.dimensions();
                let decoded = DecodedImage::new(width, height, img.into_raw())
                    .ok_or_else(|| format!("{path_str}: invalid decoded dimensions"))?;
                let embeddings = embedder
                    .embed_images(&[decoded])
                    .map_err(|e| e.to_string())?;
                print_row(&embeddings[0]);
            }
        }
        "score" => {
            if args.len() < 5 {
                return Err("usage: siglip2_probe DIR score PIXELS_FILE QUERY...".into());
            }
            let side = embedder.model_info().image_size as usize;
            let pixels = read_pixels_file(&args[3], 1, side)?;
            let img_embs = embedder
                .embed_preprocessed_pixels(&pixels, 1)
                .map_err(|e| e.to_string())?;
            for query in &args[4..] {
                let text_emb = embedder.embed_text(query).map_err(|e| e.to_string())?;
                let prob = embedder.score(&text_emb, &img_embs[0]);
                println!("{prob:.8}");
            }
        }
        _ => return Err(format!("unknown probe command: {cmd}")),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("siglip2_probe: {msg}");
            ExitCode::FAILURE
        }
    }
}
