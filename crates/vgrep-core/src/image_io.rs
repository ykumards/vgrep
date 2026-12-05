use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Seek};
use std::path::Path;

use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageBuffer, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb};

use crate::error::{Result, VgrepError};
use crate::types::DecodedImage;

pub const SIGLIP2_IMAGE_SIZE: u32 = 224;
const MAX_IMAGE_SIDE: u32 = 32_768;
const MAX_IMAGE_ALLOC_BYTES: u64 = 512 * 1024 * 1024;
const MAX_IMAGE_INPUT_BYTES: usize = 512 * 1024 * 1024;

pub fn decode_image_file(path: &Path) -> Result<DecodedImage> {
    let file = File::open(path).map_err(|err| VgrepError::io(path, err))?;
    let mut reader = ImageReader::new(BufReader::new(file));
    if let Ok(fmt) = ImageFormat::from_path(path) {
        reader.set_format(fmt);
    }
    let guessed = reader
        .with_guessed_format()
        .map_err(|err| VgrepError::io(path, err))?;
    decode_from_reader(guessed, Some(path))
}

pub fn decode_image_bytes(bytes: &[u8]) -> Result<DecodedImage> {
    if bytes.is_empty() {
        return Err(VgrepError::Image {
            path: None,
            message: "empty image buffer".into(),
        });
    }
    if bytes.len() > MAX_IMAGE_INPUT_BYTES {
        return Err(VgrepError::Image {
            path: None,
            message: "image buffer exceeds maximum supported size".into(),
        });
    }
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|err| VgrepError::Image {
            path: None,
            message: err.to_string(),
        })?;
    decode_from_reader(reader, None)
}

fn decode_from_reader<R: BufRead + Seek>(
    mut reader: ImageReader<R>,
    path: Option<&Path>,
) -> Result<DecodedImage> {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC_BYTES);
    reader.limits(limits);

    let mut decoder = reader
        .into_decoder()
        .map_err(|err| image_err(path, err.to_string()))?;

    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 || width > MAX_IMAGE_SIDE || height > MAX_IMAGE_SIDE {
        return Err(image_err(
            path,
            format!("invalid image dimensions: {width}x{height}"),
        ));
    }

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dynamic =
        DynamicImage::from_decoder(decoder).map_err(|err| image_err(path, err.to_string()))?;
    dynamic.apply_orientation(orientation);

    let rgb = dynamic.into_rgb8();
    let (out_w, out_h) = rgb.dimensions();
    DecodedImage::new(out_w, out_h, rgb.into_raw())
        .ok_or_else(|| image_err(path, "decoded RGB buffer dimensions mismatch"))
}

pub fn resize_rgb(image: &DecodedImage, width: u32, height: u32) -> Result<DecodedImage> {
    if width == 0 || height == 0 {
        return Err(VgrepError::InvalidInput(
            "target width and height must be positive".into(),
        ));
    }
    let expected = expected_rgb_len(image.width, image.height)?;
    if image.rgb.len() != expected {
        return Err(VgrepError::Image {
            path: None,
            message: format!(
                "invalid RGB buffer length: expected {expected}, got {}",
                image.rgb.len()
            ),
        });
    }
    if image.width == width && image.height == height {
        return Ok(image.clone());
    }

    let buffer = ImageBuffer::<Rgb<u8>, &[u8]>::from_raw(image.width, image.height, &image.rgb)
        .ok_or_else(|| VgrepError::Image {
            path: None,
            message: "failed to construct RGB image buffer".into(),
        })?;
    let resized = image::imageops::resize(&buffer, width, height, FilterType::Triangle);
    DecodedImage::new(width, height, resized.into_raw()).ok_or_else(|| VgrepError::Image {
        path: None,
        message: "resized RGB buffer dimensions mismatch".into(),
    })
}

pub fn resize_thumbnail(image: &DecodedImage, max_side: u32) -> Result<DecodedImage> {
    if max_side == 0 {
        return Err(VgrepError::InvalidInput(
            "thumbnail max_side must be positive".into(),
        ));
    }
    let expected = expected_rgb_len(image.width, image.height)?;
    if image.rgb.len() != expected {
        return Err(VgrepError::Image {
            path: None,
            message: "invalid RGB buffer length".into(),
        });
    }
    if image.width <= max_side && image.height <= max_side {
        return Ok(image.clone());
    }
    let longest = u64::from(image.width.max(image.height));
    let target_max = u64::from(max_side);
    let new_w = u32::try_from((u64::from(image.width) * target_max / longest).max(1))
        .map_err(|_| VgrepError::InvalidInput("thumbnail width overflow".into()))?;
    let new_h = u32::try_from((u64::from(image.height) * target_max / longest).max(1))
        .map_err(|_| VgrepError::InvalidInput("thumbnail height overflow".into()))?;
    resize_rgb(image, new_w, new_h)
}

pub fn preprocess_siglip2(image: &DecodedImage, target_size: u32) -> Result<Vec<f32>> {
    if target_size == 0 {
        return Err(VgrepError::InvalidInput(
            "SigLIP 2 target_size must be positive".into(),
        ));
    }
    let resized = resize_rgb(image, target_size, target_size)?;
    let side = usize::try_from(target_size)
        .map_err(|_| VgrepError::InvalidInput("target_size exceeds usize".into()))?;
    let plane_len = side
        .checked_mul(side)
        .ok_or_else(|| VgrepError::InvalidInput("target_size area overflow".into()))?;
    let total_len = plane_len
        .checked_mul(3)
        .ok_or_else(|| VgrepError::InvalidInput("SigLIP 2 tensor size overflow".into()))?;

    let mut out = vec![0.0_f32; total_len];
    let (r_plane, rest) = out.split_at_mut(plane_len);
    let (g_plane, b_plane) = rest.split_at_mut(plane_len);

    for (idx, px) in resized.rgb.chunks_exact(3).enumerate() {
        r_plane[idx] = normalize_channel(px[0]);
        g_plane[idx] = normalize_channel(px[1]);
        b_plane[idx] = normalize_channel(px[2]);
    }
    Ok(out)
}

fn normalize_channel(byte: u8) -> f32 {
    (f32::from(byte) * (1.0_f32 / 255.0_f32) - 0.5_f32) / 0.5_f32
}

fn expected_rgb_len(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(VgrepError::Image {
            path: None,
            message: format!("invalid image dimensions: {width}x{height}"),
        });
    }
    let w = usize::try_from(width).map_err(|_| VgrepError::Image {
        path: None,
        message: "image width exceeds usize".into(),
    })?;
    let h = usize::try_from(height).map_err(|_| VgrepError::Image {
        path: None,
        message: "image height exceeds usize".into(),
    })?;
    w.checked_mul(h)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| VgrepError::Image {
            path: None,
            message: "image byte size overflow".into(),
        })
}

fn image_err(path: Option<&Path>, message: impl Into<String>) -> VgrepError {
    VgrepError::Image {
        path: path.map(Path::to_path_buf),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::ImageFormat;
    use tempfile::TempDir;

    use super::*;

    fn sample_rgb(width: u32, height: u32) -> DecodedImage {
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.push(((x * 60) % 256) as u8);
                rgb.push(((y * 80) % 256) as u8);
                rgb.push(128);
            }
        }
        DecodedImage::new(width, height, rgb).expect("valid rgb")
    }

    fn encode_format(img: &DecodedImage, fmt: ImageFormat) -> Vec<u8> {
        let buf = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(img.width, img.height, img.rgb.clone())
            .expect("buffer");
        let dyn_img = DynamicImage::ImageRgb8(buf);
        let mut bytes = Vec::new();
        dyn_img
            .write_to(&mut Cursor::new(&mut bytes), fmt)
            .expect("encode");
        bytes
    }

    fn jpeg_with_exif_orientation(jpeg_bytes: &[u8], orientation: u16) -> Vec<u8> {
        assert_eq!(&jpeg_bytes[0..2], &[0xFF, 0xD8]);
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"Exif\0\0");
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42_u16.to_le_bytes());
        tiff.extend_from_slice(&8_u32.to_le_bytes());
        tiff.extend_from_slice(&1_u16.to_le_bytes());
        tiff.extend_from_slice(&0x0112_u16.to_le_bytes());
        tiff.extend_from_slice(&3_u16.to_le_bytes());
        tiff.extend_from_slice(&1_u32.to_le_bytes());
        tiff.extend_from_slice(&orientation.to_le_bytes());
        tiff.extend_from_slice(&0_u16.to_le_bytes());
        tiff.extend_from_slice(&0_u32.to_le_bytes());

        let app1_len = u16::try_from(tiff.len() + 2).expect("len");
        let mut out = Vec::with_capacity(jpeg_bytes.len() + tiff.len() + 4);
        out.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE1]);
        out.extend_from_slice(&app1_len.to_be_bytes());
        out.extend_from_slice(&tiff);
        out.extend_from_slice(&jpeg_bytes[2..]);
        out
    }

    #[test]
    fn decodes_all_six_formats_and_sniffs_magic_bytes() {
        let img = sample_rgb(8, 6);
        let formats = [
            ImageFormat::Jpeg,
            ImageFormat::Png,
            ImageFormat::WebP,
            ImageFormat::Gif,
            ImageFormat::Bmp,
            ImageFormat::Tiff,
        ];
        let tmp = TempDir::new().expect("tempdir");

        for (idx, fmt) in formats.into_iter().enumerate() {
            let bytes = encode_format(&img, fmt);
            let decoded = decode_image_bytes(&bytes).expect("decode bytes");
            assert_eq!((decoded.width, decoded.height), (8, 6));

            let misnamed = tmp.path().join(format!("img_{idx}.unknown"));
            std::fs::write(&misnamed, &bytes).expect("write file");
            let from_file = decode_image_file(&misnamed).expect("decode file");
            assert_eq!((from_file.width, from_file.height), (8, 6));
        }
    }

    fn pixel_at(img: &DecodedImage, x: u32, y: u32) -> [u8; 3] {
        let idx = ((y * img.width + x) * 3) as usize;
        [img.rgb[idx], img.rgb[idx + 1], img.rgb[idx + 2]]
    }

    fn classify_corner(px: [u8; 3]) -> &'static str {
        let r = px[0] > 170;
        let g = px[1] > 170;
        let b = px[2] > 170;
        match (r, g, b) {
            (true, false, false) => "red",
            (false, true, false) => "green",
            (false, false, true) => "blue",
            (true, true, false) => "yellow",
            _ => "other",
        }
    }

    #[test]
    fn exif_orientations_one_through_eight_transform_dimensions_and_pixels() {
        let width = 32_u32;
        let height = 16_u32;
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                let px = match (x < 16, y < 8) {
                    (true, true) => [245, 15, 15],
                    (false, true) => [15, 245, 15],
                    (true, false) => [15, 15, 245],
                    (false, false) => [245, 245, 15],
                };
                rgb.extend_from_slice(&px);
            }
        }
        let raw = DecodedImage::new(width, height, rgb).expect("32x16");
        let base_jpeg = encode_format(&raw, ImageFormat::Jpeg);

        let expected = [
            (1_u16, 32_u32, 16_u32, ["red", "green", "blue", "yellow"]),
            (2, 32, 16, ["green", "red", "yellow", "blue"]),
            (3, 32, 16, ["yellow", "blue", "green", "red"]),
            (4, 32, 16, ["blue", "yellow", "red", "green"]),
            (5, 16, 32, ["red", "blue", "green", "yellow"]),
            (6, 16, 32, ["blue", "red", "yellow", "green"]),
            (7, 16, 32, ["yellow", "green", "blue", "red"]),
            (8, 16, 32, ["green", "yellow", "red", "blue"]),
        ];

        for (orientation, exp_w, exp_h, corners) in expected {
            let with_exif = jpeg_with_exif_orientation(&base_jpeg, orientation);
            let decoded = decode_image_bytes(&with_exif).expect("decode exif jpeg");
            assert_eq!((decoded.width, decoded.height), (exp_w, exp_h));

            let actual = [
                classify_corner(pixel_at(&decoded, 3, 2)),
                classify_corner(pixel_at(&decoded, exp_w - 4, 2)),
                classify_corner(pixel_at(&decoded, 3, exp_h - 3)),
                classify_corner(pixel_at(&decoded, exp_w - 4, exp_h - 3)),
            ];
            assert_eq!(actual, corners, "orientation {orientation}");
        }
    }

    #[test]
    fn preprocess_siglip2_outputs_chw_normalized_values() {
        let img = DecodedImage::new(2, 2, [0, 128, 255].repeat(4)).expect("2x2");
        let tensor = preprocess_siglip2(&img, SIGLIP2_IMAGE_SIZE).expect("preprocess");
        let plane = (SIGLIP2_IMAGE_SIZE * SIGLIP2_IMAGE_SIZE) as usize;
        assert_eq!(tensor.len(), 3 * plane);
        assert!((tensor[0] + 1.0).abs() < 1e-6);
        assert!((tensor[plane] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-5);
        assert!((tensor[2 * plane] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn resize_thumbnail_preserves_aspect_ratio_and_rejects_corrupt_bytes() {
        let img = sample_rgb(200, 100);
        let thumb = resize_thumbnail(&img, 50).expect("thumb");
        assert_eq!((thumb.width, thumb.height), (50, 25));

        let small = sample_rgb(20, 10);
        let unchanged = resize_thumbnail(&small, 50).expect("unchanged");
        assert_eq!(unchanged, small);

        let err = decode_image_bytes(b"not an image").expect_err("corrupt");
        assert!(matches!(err, VgrepError::Image { .. }));
    }
}
