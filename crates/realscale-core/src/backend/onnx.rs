use crate::backend::{CancelToken, ProgressCallback, ProgressUpdate, UpscaleBackend};
use crate::config::{InferenceConfig, OnnxProvider, ResizeFilter};
use crate::error::{RealscaleError, Result};
use crate::models::{ModelFormat, ModelInfo};
use crate::pipeline::resize_linear_srgb;
use image::{DynamicImage, GenericImageView, RgbaImage};
use ndarray::Array4;
use ort::environment::Environment;
use ort::ep::{self, ExecutionProviderDispatch};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

fn get_ort_env() -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("realscale")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))
    });
    res.as_ref()
        .map_err(|msg| RealscaleError::OnnxRuntime(msg.clone()))
}

/// A planned rectangular tile in source image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub has_left_overlap: bool,
    pub has_top_overlap: bool,
    pub has_right_overlap: bool,
    pub has_bottom_overlap: bool,
}

/// Compute overlapping tiles covering `(img_w, img_h)`.
///
/// Guarantees full coverage with `overlap` pixels shared between adjacent interior tiles so
/// feathered blending eliminates grid seams.
pub fn plan_tiles(img_w: u32, img_h: u32, tile_size: u32, overlap: u32) -> Vec<TileRect> {
    if img_w == 0 || img_h == 0 {
        return Vec::new();
    }

    let tile_w = tile_size.max(32).min(img_w);
    let tile_h = tile_size.max(32).min(img_h);
    let eff_overlap_x = overlap.min(tile_w / 3);
    let eff_overlap_y = overlap.min(tile_h / 3);

    let xs = axis_positions(img_w, tile_w, eff_overlap_x);
    let ys = axis_positions(img_h, tile_h, eff_overlap_y);

    let mut tiles = Vec::with_capacity(xs.len() * ys.len());
    for (iy, &(y, h)) in ys.iter().enumerate() {
        for (ix, &(x, w)) in xs.iter().enumerate() {
            tiles.push(TileRect {
                x,
                y,
                w,
                h,
                has_left_overlap: ix > 0,
                has_top_overlap: iy > 0,
                has_right_overlap: ix + 1 < xs.len(),
                has_bottom_overlap: iy + 1 < ys.len(),
            });
        }
    }
    tiles
}

fn axis_positions(total: u32, tile: u32, overlap: u32) -> Vec<(u32, u32)> {
    if tile >= total {
        return vec![(0, total)];
    }

    let stride = (tile.saturating_sub(overlap)).max(1);
    let mut positions = Vec::new();
    let mut pos = 0u32;

    loop {
        if pos + tile >= total {
            let start = total - tile;
            if positions.last().copied() != Some((start, tile)) {
                positions.push((start, tile));
            }
            break;
        }
        positions.push((pos, tile));
        pos += stride;
    }

    positions
}

/// Smooth raised-cosine feather ramp `[0.0, 1.0]` for blending overlapping tile borders.
#[inline]
fn feather_weight_1d(idx: u32, len: u32, feather: u32, fade_start: bool, fade_end: bool) -> f32 {
    if feather == 0 || len == 0 {
        return 1.0;
    }
    let mut w = 1.0f32;
    if fade_start && idx < feather {
        let t = (idx as f32 + 0.5) / feather as f32;
        w = w.min(0.5 - 0.5 * (std::f32::consts::PI * t.clamp(0.0, 1.0)).cos());
    }
    if fade_end && idx + feather >= len {
        let dist = (len - 1 - idx) as f32 + 0.5;
        let t = dist / feather as f32;
        w = w.min(0.5 - 0.5 * (std::f32::consts::PI * t.clamp(0.0, 1.0)).cos());
    }
    w.max(1e-4)
}

/// Native ONNX Runtime super-resolution backend (`pykeio/ort` v2) with CUDA/DirectML/CPU EPs
/// and feathered tiled inference.
#[derive(Debug, Default, Clone)]
pub struct OnnxBackend;

impl OnnxBackend {
    pub fn new() -> Self {
        Self
    }
}

fn build_ep_list(provider: OnnxProvider, gpu_id: Option<&str>) -> Vec<ExecutionProviderDispatch> {
    let device_id = gpu_id
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);

    let mut eps = Vec::new();
    match provider {
        OnnxProvider::Auto => {
            eps.push(ep::CUDA::default().with_device_id(device_id).build());
            #[cfg(target_os = "windows")]
            eps.push(ep::DirectML::default().with_device_id(device_id).build());
            eps.push(ep::CPU::default().build());
        }
        OnnxProvider::Cuda => {
            eps.push(ep::CUDA::default().with_device_id(device_id).build());
            eps.push(ep::CPU::default().build());
        }
        OnnxProvider::DirectMl => {
            #[cfg(target_os = "windows")]
            eps.push(ep::DirectML::default().with_device_id(device_id).build());
            eps.push(ep::CPU::default().build());
        }
        OnnxProvider::Cpu => {
            eps.push(ep::CPU::default().build());
        }
    }
    eps
}

impl UpscaleBackend for OnnxBackend {
    fn name(&self) -> &'static str {
        "ONNX Runtime (Native)"
    }

    fn upscale(
        &self,
        input: &DynamicImage,
        model: &ModelInfo,
        config: &InferenceConfig,
        cancel: &CancelToken,
        progress: Option<&ProgressCallback>,
    ) -> Result<RgbaImage> {
        if model.format != ModelFormat::Onnx {
            return Err(RealscaleError::InvalidConfig(format!(
                "ONNX backend requires a .onnx model, got '{}'",
                model.path.display()
            )));
        }
        if !model.path.is_file() {
            return Err(RealscaleError::ModelNotFound(model.path.clone()));
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(RealscaleError::Cancelled);
        }

        if let Some(cb) = progress {
            cb(ProgressUpdate {
                fraction: 0.04,
                message: "Initializing ONNX Runtime session...".to_string(),
            });
        }

        let env = get_ort_env()?;
        let eps = build_ep_list(config.onnx_provider, config.gpu_id.as_deref());

        let mut session = Session::builder(env)
            .map_err(|e| RealscaleError::OnnxRuntime(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| RealscaleError::OnnxRuntime(e.to_string()))?
            .with_execution_providers(eps)
            .map_err(|e| RealscaleError::OnnxRuntime(e.to_string()))?
            .commit_from_file(&model.path)
            .map_err(|e| RealscaleError::OnnxRuntime(format!("Failed to load '{}': {e}", model.path.display())))?;

        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| RealscaleError::OnnxRuntime("ONNX model has no inputs".to_string()))?
            .name()
            .to_string();
        let output_name = session
            .outputs()
            .first()
            .ok_or_else(|| RealscaleError::OnnxRuntime("ONNX model has no outputs".to_string()))?
            .name()
            .to_string();

        let (img_w, img_h) = input.dimensions();
        let rgba = input.to_rgba8();
        let tile_size = if config.tile_size == 0 {
            256
        } else {
            config.tile_size.max(64)
        };
        let overlap = config.tile_overlap.min(tile_size / 3);
        let tiles = plan_tiles(img_w, img_h, tile_size, overlap);
        let total_tiles = tiles.len().max(1);

        let fallback_scale = config.scale_override.unwrap_or(model.inferred_scale).max(1);
        let mut detected_scale: Option<u32> = None;
        let mut accum_rgb: Vec<f32> = Vec::new();
        let mut accum_w: Vec<f32> = Vec::new();
        let mut out_w_full = 0u32;
        let mut out_h_full = 0u32;

        for (idx, tile) in tiles.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(RealscaleError::Cancelled);
            }

            let tw = tile.w as usize;
            let th = tile.h as usize;
            let mut tensor_data = Array4::<f32>::zeros((1, 3, th, tw));

            for ty in 0..th {
                let sy = tile.y + ty as u32;
                for tx in 0..tw {
                    let sx = tile.x + tx as u32;
                    let px = rgba.get_pixel(sx, sy).0;
                    tensor_data[[0, 0, ty, tx]] = px[0] as f32 / 255.0;
                    tensor_data[[0, 1, ty, tx]] = px[1] as f32 / 255.0;
                    tensor_data[[0, 2, ty, tx]] = px[2] as f32 / 255.0;
                }
            }

            let input_val = TensorRef::from_array_view(tensor_data.view())
                .map_err(|e| RealscaleError::OnnxRuntime(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![input_name.as_str() => input_val])
                .map_err(|e| RealscaleError::OnnxRuntime(format!("Tile inference failed: {e}")))?;

            let out_view = outputs[output_name.as_str()]
                .try_extract_array::<f32>()
                .map_err(|e| {
                    RealscaleError::OnnxRuntime(format!(
                        "Failed to extract f32 output tensor: {e}"
                    ))
                })?;

            let shape = out_view.shape();
            if shape.len() != 4 || shape[1] != 3 {
                return Err(RealscaleError::OnnxRuntime(format!(
                    "Expected NCHW (1, 3, H, W) output tensor, got shape {shape:?}"
                )));
            }

            let out_th = shape[2] as u32;
            let out_tw = shape[3] as u32;
            let scale = *detected_scale.get_or_insert_with(|| {
                let s = (out_tw / tile.w.max(1)).max(1);
                if s == 0 { fallback_scale } else { s }
            });

            if accum_rgb.is_empty() {
                out_w_full = img_w * scale;
                out_h_full = img_h * scale;
                let total_px = (out_w_full as usize) * (out_h_full as usize);
                accum_rgb = vec![0.0f32; total_px * 3];
                accum_w = vec![0.0f32; total_px];
            }

            let out_feather = overlap * scale;
            let out_x0 = tile.x * scale;
            let out_y0 = tile.y * scale;

            for oy in 0..out_th {
                let wy = feather_weight_1d(
                    oy,
                    out_th,
                    out_feather,
                    tile.has_top_overlap,
                    tile.has_bottom_overlap,
                );
                let dst_y = out_y0 + oy;
                if dst_y >= out_h_full {
                    continue;
                }
                for ox in 0..out_tw {
                    let wx = feather_weight_1d(
                        ox,
                        out_tw,
                        out_feather,
                        tile.has_left_overlap,
                        tile.has_right_overlap,
                    );
                    let dst_x = out_x0 + ox;
                    if dst_x >= out_w_full {
                        continue;
                    }
                    let weight = wx * wy;
                    let dst_idx = (dst_y as usize) * (out_w_full as usize) + (dst_x as usize);

                    accum_rgb[dst_idx * 3] += out_view[[0, 0, oy as usize, ox as usize]] * weight;
                    accum_rgb[dst_idx * 3 + 1] +=
                        out_view[[0, 1, oy as usize, ox as usize]] * weight;
                    accum_rgb[dst_idx * 3 + 2] +=
                        out_view[[0, 2, oy as usize, ox as usize]] * weight;
                    accum_w[dst_idx] += weight;
                }
            }

            if let Some(cb) = progress {
                let frac = (idx + 1) as f32 / total_tiles as f32;
                cb(ProgressUpdate {
                    fraction: 0.08 + frac * 0.80,
                    message: format!("ONNX tile {}/{}...", idx + 1, total_tiles),
                });
            }
        }

        let mut out_img = RgbaImage::new(out_w_full, out_h_full);
        for y in 0..out_h_full {
            for x in 0..out_w_full {
                let idx = (y as usize) * (out_w_full as usize) + (x as usize);
                let w = accum_w[idx].max(1e-6);
                let r = ((accum_rgb[idx * 3] / w).clamp(0.0, 1.0) * 255.0).round() as u8;
                let g = ((accum_rgb[idx * 3 + 1] / w).clamp(0.0, 1.0) * 255.0).round() as u8;
                let b = ((accum_rgb[idx * 3 + 2] / w).clamp(0.0, 1.0) * 255.0).round() as u8;
                out_img.put_pixel(x, y, image::Rgba([r, g, b, 255]));
            }
        }

        // Preserve alpha channel cleanly if source has transparency.
        if input.color().has_alpha() && rgba.pixels().any(|p| p.0[3] < 255) {
            let alpha_resized =
                resize_linear_srgb(&rgba, out_w_full, out_h_full, ResizeFilter::Lanczos3)?;
            for (dst, src) in out_img.pixels_mut().zip(alpha_resized.pixels()) {
                dst.0[3] = src.0[3];
            }
        }

        Ok(out_img)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_tiles_coverage_and_overlap() {
        let tiles = plan_tiles(600, 450, 256, 24);
        assert!(tiles.len() >= 4);

        // Verify every pixel in (600, 450) is covered by at least one tile.
        let mut covered = vec![false; 600 * 450];
        for t in &tiles {
            for y in t.y..(t.y + t.h) {
                for x in t.x..(t.x + t.w) {
                    covered[(y as usize) * 600 + (x as usize)] = true;
                }
            }
        }
        assert!(covered.into_iter().all(|c| c));
    }

    #[test]
    fn test_feather_weight_continuity() {
        let edge = feather_weight_1d(0, 256, 24, true, true);
        let mid = feather_weight_1d(128, 256, 24, true, true);
        let outer = feather_weight_1d(0, 256, 24, false, true);
        assert!(edge < 0.05);
        assert!((mid - 1.0).abs() < 1e-6);
        assert!((outer - 1.0).abs() < 1e-6);
    }
}
