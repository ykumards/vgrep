import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModel, AutoProcessor, AutoTokenizer

MODEL_SUBDIR = "models/siglip2-base-patch16-224"

TEXTS = [
    "a photo of a dog",
    "A Photo Of A DOG",
    "  lots   of\tspace  ",
    "the dog's toys aren't here, we'll see; they'd've gone",
    "numbers 2024 and 3.14159 and 1,000,000",
    "punctuation!!! ?? (parens) [brackets] {braces} --- ...",
    "naïve café résumé Ünïcödé",
    "Ελληνικά and Русский текст",
    "東京タワーの夜景",
    "emoji 🐶🐱 and symbols ©®™ → ≥",
    "hyphen-ated snake_case camelCase URL http://example.com/a?b=c",
    "",
    "!",
    "x" * 300,
    " ".join(["word"] * 100),
]


def default_model_dir():
    home = os.environ.get("VGREP_HOME")
    if not home:
        cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        home = str(Path(cache) / "vgrep")
    return Path(home) / MODEL_SUBDIR


def l2_normalize(features):
    return torch.nn.functional.normalize(features, dim=-1).numpy()


def text_features(model, ids):
    with torch.no_grad():
        output = model.text_model(input_ids=torch.tensor([ids]))
        return l2_normalize(output.pooler_output)[0]


def image_features(model, pixels):
    with torch.no_grad():
        output = model.vision_model(pixel_values=pixels)
        return l2_normalize(output.pooler_output)


def probe(binary, directory, *args, text=None):
    result = subprocess.run(
        [binary, str(directory), *args],
        input=text,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise SystemExit(f"probe {args[0]} failed: {result.stderr}")
    return result.stdout.splitlines()


def parse_rows(lines):
    return np.array([[float(v) for v in line.split()] for line in lines], dtype=np.float32)


def generate_test_images(directory):
    specs = [
        ("landscape.png", 640, 480),
        ("portrait.png", 300, 900),
        ("square.png", 224, 224),
        ("tiny.png", 97, 53),
        ("wide.jpg", 1200, 300),
        ("photo.jpg", 4032, 3024),
        ("large.png", 2000, 1400),
        ("tall.jpg", 1080, 1920),
    ]
    paths = []
    for index, (name, width, height) in enumerate(specs):
        x = np.linspace(0, 1, width)[None, :, None]
        y = np.linspace(0, 1, height)[:, None, None]
        base = np.concatenate(
            [
                x * np.ones_like(y),
                y * np.ones_like(x),
                (1 - x) * (1 - y) * np.ones((1, 1, 1)),
            ],
            axis=2,
        )
        image = Image.fromarray((base * 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        draw.ellipse(
            [width * 0.2, height * 0.2, width * 0.6, height * 0.7],
            fill=(200, 40 + 40 * index, 30),
        )
        draw.rectangle(
            [width * 0.55, height * 0.5, width * 0.9, height * 0.9],
            fill=(20, 60, 180),
        )
        path = directory / name
        if name.endswith(".jpg"):
            image.save(path, quality=95)
        else:
            image.save(path)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", default="target/release/examples/siglip2_probe")
    parser.add_argument("--model-dir", type=Path, default=default_model_dir())
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True).eval()

    failures = 0

    def check(label, ok, detail):
        nonlocal failures
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {label}: {detail}")
        if not ok:
            failures += 1

    tok_lines = probe(args.probe, args.model_dir, "tokens", text="\n".join(TEXTS) + "\n")
    for text, line in zip(TEXTS, tok_lines):
        got = [int(v) for v in line.split()]
        want = tokenizer(text, padding="max_length", max_length=64, truncation=True)["input_ids"]
        label = repr(text[:36])
        check(f"tokens {label}", got == want, f"len={len(got)}/{len(want)}")

    text_lines = probe(args.probe, args.model_dir, "text", text="\n".join(TEXTS) + "\n")
    got_texts = parse_rows(text_lines)
    max_text_err = 0.0
    for text, got in zip(TEXTS, got_texts):
        ids = tokenizer(text, padding="max_length", max_length=64, truncation=True)["input_ids"]
        want = text_features(model, ids)
        err = float(np.abs(want - got).max())
        max_text_err = max(max_text_err, err)
        check(f"text {repr(text[:36])}", err <= 1e-5, f"max |Δ| {err:.2e}")

    generator = torch.Generator().manual_seed(7)
    pixels = torch.randn(3, 3, 224, 224, generator=generator)
    with tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch) / "pixels.f32"
        raw.write_bytes(pixels.numpy().astype("<f4").tobytes())
        got_pixels = parse_rows(probe(args.probe, args.model_dir, "pixels", str(raw), "3"))
        want_pixels = image_features(model, pixels)
        vision_err = float(np.abs(want_pixels - got_pixels).max())
        check("vision tower, batch of 3", vision_err <= 1e-5, f"max |Δ| {vision_err:.2e}")

        single_raw = Path(scratch) / "single_pixel.f32"
        single_pixel = pixels[0:1]
        single_raw.write_bytes(single_pixel.numpy().astype("<f4").tobytes())
        score_queries = ["a photo of a dog", "gradient shapes", ""]
        got_scores = [
            float(line)
            for line in probe(
                args.probe, args.model_dir, "score", str(single_raw), *score_queries
            )
        ]
        with torch.no_grad():
            inputs = tokenizer(
                score_queries,
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            outputs = model(input_ids=inputs["input_ids"], pixel_values=single_pixel)
            want_scores = torch.sigmoid(outputs.logits_per_text[:, 0]).numpy().tolist()
        for q, got_s, want_s in zip(score_queries, got_scores, want_scores):
            err = abs(got_s - want_s)
            check(f"sigmoid score {repr(q)}", err <= 1e-5, f"got={got_s:.7f} want={want_s:.7f} |Δ|={err:.2e}")

        paths = generate_test_images(Path(scratch))
        got_imgs = parse_rows(probe(args.probe, args.model_dir, "image", *map(str, paths)))
        for path, embedding in zip(paths, got_imgs):
            inputs = processor(images=Image.open(path).convert("RGB"), return_tensors="pt")
            want = image_features(model, inputs["pixel_values"])[0]
            similarity = float(want @ embedding)
            check(f"preprocess {path.name}", similarity > 0.995, f"cosine {similarity:.5f}")

    print(f"Summary: {failures} failure(s), max text |Δ|={max_text_err:.2e}, vision |Δ|={vision_err:.2e}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
