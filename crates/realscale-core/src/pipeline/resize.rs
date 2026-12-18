use crate::config::ResizeFilter;
use crate::error::{RealscaleError, Result};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer, create_srgb_mapper,
};
use image::RgbaImage;

/// Resize an `RgbaImage` in linear sRGB color space using SIMD + Rayon via `fast_image_resize`.
///
/// Converting sRGB `u8` -> linear `u16` before convolution and back afterward eliminates dark
/// gamma-space halos around high-contrast edges and preserves true luminance energy.
pub fn resize_linear_srgb(
    src: &RgbaImage,
    dst_w: u32,
    dst_h: u32,
    filter: ResizeFilter,
) -> Result<RgbaImage> {
    if dst_w == 0 || dst_h == 0 {
        return Err(RealscaleError::InvalidConfig(
            "Target resize dimensions must be non-zero".to_string(),
        ));
    }

    if src.width() == dst_w && src.height() == dst_h {
        return Ok(src.clone());
    }

    let src_view = ImageRef::new(src.width(), src.height(), src.as_raw(), PixelType::U8x4)
        .map_err(|e| RealscaleError::Resize(e.to_string()))?;

    let srgb_mapper = create_srgb_mapper();

    // Forward map 8-bit sRGB -> 16-bit linear RGB (alpha remains linear).
    let mut linear_src = Image::new(src.width(), src.height(), PixelType::U16x4);
    srgb_mapper
        .forward_map(&src_view, &mut linear_src)
        .map_err(|e| RealscaleError::Resize(e.to_string()))?;

    let filter_type = match filter {
        ResizeFilter::Lanczos3 => FilterType::Lanczos3,
        ResizeFilter::Mitchell => FilterType::Mitchell,
    };

    let options = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(filter_type))
        .use_alpha(true);

    let mut linear_dst = Image::new(dst_w, dst_h, PixelType::U16x4);
    let mut resizer = Resizer::new();
    resizer
        .resize(&linear_src, &mut linear_dst, Some(&options))
        .map_err(|e| RealscaleError::Resize(e.to_string()))?;

    let mut dst_srgb = Image::new(dst_w, dst_h, PixelType::U8x4);
    srgb_mapper
        .backward_map(&linear_dst, &mut dst_srgb)
        .map_err(|e| RealscaleError::Resize(e.to_string()))?;

    RgbaImage::from_raw(dst_w, dst_h, dst_srgb.into_vec()).ok_or_else(|| {
        RealscaleError::Resize("Failed to construct RgbaImage from resized buffer".to_string())
    })
}
