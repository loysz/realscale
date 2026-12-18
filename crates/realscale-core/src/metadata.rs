use crate::config::{ExportConfig, OutputFormat};
use crate::error::{RealscaleError, Result};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::codecs::tiff::TiffEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ColorType, DynamicImage, ImageDecoder, ImageEncoder, ImageReader, RgbImage, RgbaImage};
use img_parts::jpeg::Jpeg;
use img_parts::png::Png;
use img_parts::webp::WebP;
use img_parts::{Bytes, DynImage, ImageEXIF, ImageICC};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;

/// Source color profile (ICC) and EXIF metadata extracted prior to processing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageMetadata {
    pub icc_profile: Option<Vec<u8>>,
    pub exif: Option<Vec<u8>>,
}

/// Extract ICC profile and EXIF bytes from JPEG, PNG, WebP, or TIFF files.
/// Never fails hard on unsupported containers; returns empty fields if unavailable.
pub fn extract_metadata(path: &Path) -> ImageMetadata {
    let mut meta = ImageMetadata::default();

    if let Ok(raw) = fs::read(path)
        && let Ok(Some(dyn_img)) = DynImage::from_bytes(Bytes::from(raw))
    {
        meta.icc_profile = dyn_img.icc_profile().map(|b| b.to_vec());
        meta.exif = dyn_img.exif().map(|b| b.to_vec());
        if meta.icc_profile.is_some() || meta.exif.is_some() {
            return meta;
        }
    }

    // Fallback for TIFF (and other containers where `image` decoder surfaces ICC).
    if let Ok(reader) = ImageReader::open(path)
        && let Ok(mut decoder) = reader.into_decoder()
        && let Ok(Some(icc)) = decoder.icc_profile()
    {
        meta.icc_profile = Some(icc);
    }

    meta
}

/// Returns true if any pixel has non-opaque alpha (`a < 255`).
pub fn has_transparency(img: &DynamicImage) -> bool {
    if !img.color().has_alpha() {
        return false;
    }
    let rgba = img.to_rgba8();
    rgba.pixels().any(|p| p.0[3] < 255)
}

/// Save an `RgbaImage` to disk in the requested format, optionally injecting ICC & EXIF metadata.
pub fn save_image_with_metadata(
    img: &RgbaImage,
    keep_alpha: bool,
    metadata: &ImageMetadata,
    export: &ExportConfig,
    output_path: &Path,
) -> Result<()> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    match export.format {
        OutputFormat::Png => {
            let mut encoded = Vec::new();
            let encoder =
                PngEncoder::new_with_quality(&mut encoded, CompressionType::Default, PngFilter::Adaptive);
            if keep_alpha {
                encoder.write_image(img.as_raw(), img.width(), img.height(), ColorType::Rgba8.into())?;
            } else {
                let rgb = rgba_to_rgb(img);
                encoder.write_image(rgb.as_raw(), rgb.width(), rgb.height(), ColorType::Rgb8.into())?;
            }

            if export.preserve_metadata && (metadata.icc_profile.is_some() || metadata.exif.is_some()) {
                let mut png = Png::from_bytes(Bytes::from(encoded))
                    .map_err(|e| RealscaleError::Metadata(format!("PNG container parse error: {e}")))?;
                if let Some(icc) = &metadata.icc_profile {
                    png.set_icc_profile(Some(Bytes::from(icc.clone())));
                }
                if let Some(exif) = &metadata.exif {
                    png.set_exif(Some(Bytes::from(exif.clone())));
                }
                let file = BufWriter::new(File::create(output_path)?);
                png.encoder()
                    .write_to(file)
                    .map_err(|e| RealscaleError::Metadata(format!("PNG metadata write error: {e}")))?;
            } else {
                fs::write(output_path, &encoded)?;
            }
        }
        OutputFormat::Jpeg => {
            let rgb = rgba_to_rgb(img);
            let quality = export.jpeg_quality.clamp(1, 100);
            let mut encoded = Vec::new();
            let mut encoder = JpegEncoder::new_with_quality(&mut encoded, quality);
            encoder.encode(rgb.as_raw(), rgb.width(), rgb.height(), ColorType::Rgb8.into())?;

            if export.preserve_metadata && (metadata.icc_profile.is_some() || metadata.exif.is_some()) {
                let mut jpeg = Jpeg::from_bytes(Bytes::from(encoded))
                    .map_err(|e| RealscaleError::Metadata(format!("JPEG container parse error: {e}")))?;
                if let Some(icc) = &metadata.icc_profile {
                    jpeg.set_icc_profile(Some(Bytes::from(icc.clone())));
                }
                if let Some(exif) = &metadata.exif {
                    jpeg.set_exif(Some(Bytes::from(exif.clone())));
                }
                let file = BufWriter::new(File::create(output_path)?);
                jpeg.encoder()
                    .write_to(file)
                    .map_err(|e| RealscaleError::Metadata(format!("JPEG metadata write error: {e}")))?;
            } else {
                fs::write(output_path, &encoded)?;
            }
        }
        OutputFormat::Webp => {
            let mut encoded = Vec::new();
            let encoder = WebPEncoder::new_lossless(&mut encoded);
            if keep_alpha {
                encoder.write_image(img.as_raw(), img.width(), img.height(), ColorType::Rgba8.into())?;
            } else {
                let rgb = rgba_to_rgb(img);
                encoder.write_image(rgb.as_raw(), rgb.width(), rgb.height(), ColorType::Rgb8.into())?;
            }

            if export.preserve_metadata && (metadata.icc_profile.is_some() || metadata.exif.is_some()) {
                let mut webp = WebP::from_bytes(Bytes::from(encoded))
                    .map_err(|e| RealscaleError::Metadata(format!("WebP container parse error: {e}")))?;
                if let Some(icc) = &metadata.icc_profile {
                    webp.set_icc_profile(Some(Bytes::from(icc.clone())));
                }
                if let Some(exif) = &metadata.exif {
                    webp.set_exif(Some(Bytes::from(exif.clone())));
                }
                let file = BufWriter::new(File::create(output_path)?);
                webp.encoder()
                    .write_to(file)
                    .map_err(|e| RealscaleError::Metadata(format!("WebP metadata write error: {e}")))?;
            } else {
                fs::write(output_path, &encoded)?;
            }
        }
        OutputFormat::Tiff16 => {
            let file = BufWriter::new(File::create(output_path)?);
            let encoder = TiffEncoder::new(file);
            if keep_alpha {
                let raw16: Vec<u16> = img.as_raw().iter().map(|&v| (v as u16) * 257).collect();
                let bytes: &[u8] = bytemuck_u16_as_u8(&raw16);
                encoder.write_image(bytes, img.width(), img.height(), ColorType::Rgba16.into())?;
            } else {
                let rgb = rgba_to_rgb(img);
                let raw16: Vec<u16> = rgb.as_raw().iter().map(|&v| (v as u16) * 257).collect();
                let bytes: &[u8] = bytemuck_u16_as_u8(&raw16);
                encoder.write_image(bytes, rgb.width(), rgb.height(), ColorType::Rgb16.into())?;
            }
        }
    }

    Ok(())
}

fn rgba_to_rgb(img: &RgbaImage) -> RgbImage {
    let mut rgb = RgbImage::new(img.width(), img.height());
    for (src, dst) in img.pixels().zip(rgb.pixels_mut()) {
        dst.0 = [src.0[0], src.0[1], src.0[2]];
    }
    rgb
}

fn bytemuck_u16_as_u8(slice: &[u16]) -> &[u8] {
    // Safe: u16 alignment >= u8 alignment, valid native-endian slice for image crate's TiffEncoder.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}
