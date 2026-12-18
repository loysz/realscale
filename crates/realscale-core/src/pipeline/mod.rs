pub mod blend;
pub mod grain;
pub mod resize;
pub mod sharpen;

use crate::backend::{CancelToken, ProgressCallback, ProgressUpdate, UpscaleBackend};
use crate::config::{InferenceConfig, PostProcessConfig};
use crate::error::{RealscaleError, Result};
use crate::metadata::{ImageMetadata, extract_metadata, has_transparency};
use crate::models::ModelInfo;
use image::{DynamicImage, GenericImageView, ImageReader, RgbaImage};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

pub use blend::blend_linear_srgb;
pub use grain::apply_monochrome_grain;
pub use resize::resize_linear_srgb;
pub use sharpen::apply_unsharp_mask;

/// RAM-cached intermediate output containing both the classic linear Lanczos3 target and the
/// AI-upscaled target at identical dimensions.
///
/// Re-running `apply_post_process` on this struct takes milliseconds and requires zero AI re-inference,
/// powering instant live slider updates in the GUI.
#[derive(Debug, Clone)]
pub struct PreparedUpscale {
    pub original_dims: (u32, u32),
    pub target_dims: (u32, u32),
    pub has_alpha: bool,
    pub classic_target: Arc<RgbaImage>,
    pub ai_target: Arc<RgbaImage>,
    pub metadata: ImageMetadata,
}

/// Compute target dimensions from original dimensions, model scale, and optional custom `outscale`.
pub fn compute_target_dims(
    orig_w: u32,
    orig_h: u32,
    native_scale: u32,
    outscale: Option<f32>,
) -> Result<(u32, u32)> {
    let scale = match outscale {
        Some(s) => {
            if !s.is_finite() || s <= 0.0 {
                return Err(RealscaleError::InvalidConfig(format!(
                    "Invalid outscale value: {s}"
                )));
            }
            s
        }
        None => native_scale as f32,
    };

    let dst_w = ((orig_w as f32) * scale).round().max(1.0) as u32;
    let dst_h = ((orig_h as f32) * scale).round().max(1.0) as u32;
    Ok((dst_w, dst_h))
}

/// Load an image from disk, extract metadata, run AI backend inference, and prepare both
/// the AI target and linear-space classic target buffers.
pub fn prepare_upscale_from_file(
    input_path: &Path,
    backend: &dyn UpscaleBackend,
    model: &ModelInfo,
    inference_cfg: &InferenceConfig,
    post_cfg: &PostProcessConfig,
    cancel: &CancelToken,
    progress: Option<&ProgressCallback>,
) -> Result<(DynamicImage, PreparedUpscale)> {
    if cancel.load(Ordering::Relaxed) {
        return Err(RealscaleError::Cancelled);
    }

    if let Some(cb) = progress {
        cb(ProgressUpdate {
            fraction: 0.02,
            message: "Loading image & metadata...".to_string(),
        });
    }

    let metadata = extract_metadata(input_path);
    let reader = ImageReader::open(input_path)?
        .with_guessed_format()
        .map_err(RealscaleError::Io)?;
    let input_img = reader.decode()?;

    let prepared = prepare_upscale(
        &input_img,
        metadata,
        backend,
        model,
        inference_cfg,
        post_cfg,
        cancel,
        progress,
    )?;

    Ok((input_img, prepared))
}

/// Run AI inference + linear-space classic reference generation on an in-memory `DynamicImage`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_upscale(
    input_img: &DynamicImage,
    metadata: ImageMetadata,
    backend: &dyn UpscaleBackend,
    model: &ModelInfo,
    inference_cfg: &InferenceConfig,
    post_cfg: &PostProcessConfig,
    cancel: &CancelToken,
    progress: Option<&ProgressCallback>,
) -> Result<PreparedUpscale> {
    if cancel.load(Ordering::Relaxed) {
        return Err(RealscaleError::Cancelled);
    }

    let (orig_w, orig_h) = input_img.dimensions();
    let has_alpha = has_transparency(input_img);
    let model_scale = inference_cfg.scale_override.unwrap_or(model.inferred_scale);

    // Run AI backend.
    let ai_native = backend.upscale(input_img, model, inference_cfg, cancel, progress)?;

    if cancel.load(Ordering::Relaxed) {
        return Err(RealscaleError::Cancelled);
    }

    if let Some(cb) = progress {
        cb(ProgressUpdate {
            fraction: 0.90,
            message: "Running linear-space SIMD Lanczos3 reference...".to_string(),
        });
    }

    let (target_w, target_h) = if let Some(outscale) = post_cfg.outscale {
        compute_target_dims(orig_w, orig_h, model_scale, Some(outscale))?
    } else {
        ai_native.dimensions()
    };

    let ai_target = if ai_native.dimensions() == (target_w, target_h) {
        ai_native
    } else {
        resize_linear_srgb(&ai_native, target_w, target_h, post_cfg.classic_filter)?
    };

    let orig_rgba = input_img.to_rgba8();
    let classic_target =
        resize_linear_srgb(&orig_rgba, target_w, target_h, post_cfg.classic_filter)?;

    if let Some(cb) = progress {
        cb(ProgressUpdate {
            fraction: 0.96,
            message: "Applying Realism Blend & film grain...".to_string(),
        });
    }

    Ok(PreparedUpscale {
        original_dims: (orig_w, orig_h),
        target_dims: (target_w, target_h),
        has_alpha,
        classic_target: Arc::new(classic_target),
        ai_target: Arc::new(ai_target),
        metadata,
    })
}

/// Apply Realism Blend, optional unsharp mask, and monochrome film grain in RAM.
pub fn apply_post_process(
    prepared: &PreparedUpscale,
    cfg: &PostProcessConfig,
) -> Result<RgbaImage> {
    let blended = blend_linear_srgb(
        &prepared.classic_target,
        &prepared.ai_target,
        cfg.realism_blend,
    )?;
    let sharpened = apply_unsharp_mask(&blended, cfg.unsharp_amount);
    let grained = apply_monochrome_grain(&sharpened, cfg.film_grain, cfg.grain_seed);
    Ok(grained)
}
