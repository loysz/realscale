use crate::error::{RealscaleError, Result};
use image::RgbaImage;
use rayon::prelude::*;
use std::sync::OnceLock;

static SRGB_TO_LINEAR_LUT: OnceLock<[f32; 256]> = OnceLock::new();

fn srgb_to_linear_lut() -> &'static [f32; 256] {
    SRGB_TO_LINEAR_LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        lut
    })
}

#[inline]
fn linear_to_srgb_u8(lin: f32) -> u8 {
    let clamped = lin.clamp(0.0, 1.0);
    let srgb = if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Blend a classic Lanczos3 image and an AI-upscaled image in linear light.
///
/// `ai_percent` is clamped to `0.0..=100.0`:
/// - `0.0` returns an exact clone of `classic`.
/// - `100.0` returns an exact clone of `ai`.
/// - Values in between mix `classic * (1 - t) + ai * t` in linear RGB space.
pub fn blend_linear_srgb(
    classic: &RgbaImage,
    ai: &RgbaImage,
    ai_percent: f32,
) -> Result<RgbaImage> {
    if classic.dimensions() != ai.dimensions() {
        return Err(RealscaleError::InvalidConfig(format!(
            "Cannot blend mismatched dimensions: classic {:?} vs AI {:?}",
            classic.dimensions(),
            ai.dimensions()
        )));
    }

    let pct = ai_percent.clamp(0.0, 100.0);
    if pct <= 0.0 {
        return Ok(classic.clone());
    }
    if pct >= 100.0 {
        return Ok(ai.clone());
    }

    let t = pct / 100.0;
    let inv_t = 1.0 - t;
    let lut = srgb_to_linear_lut();

    let (w, h) = classic.dimensions();
    let classic_raw = classic.as_raw();
    let ai_raw = ai.as_raw();
    let mut out_raw = vec![0u8; classic_raw.len()];

    out_raw
        .par_chunks_exact_mut(4)
        .zip(classic_raw.par_chunks_exact(4))
        .zip(ai_raw.par_chunks_exact(4))
        .for_each(|((dst, c), a)| {
            let r_lin = lut[c[0] as usize] * inv_t + lut[a[0] as usize] * t;
            let g_lin = lut[c[1] as usize] * inv_t + lut[a[1] as usize] * t;
            let b_lin = lut[c[2] as usize] * inv_t + lut[a[2] as usize] * t;

            dst[0] = linear_to_srgb_u8(r_lin);
            dst[1] = linear_to_srgb_u8(g_lin);
            dst[2] = linear_to_srgb_u8(b_lin);
            dst[3] = ((c[3] as f32 * inv_t) + (a[3] as f32 * t))
                .round()
                .clamp(0.0, 255.0) as u8;
        });

    RgbaImage::from_raw(w, h, out_raw).ok_or_else(|| {
        RealscaleError::Resize("Failed to construct blended RgbaImage".to_string())
    })
}
