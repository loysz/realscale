pub mod backend;
pub mod config;
pub mod error;
pub mod metadata;
pub mod models;
pub mod pipeline;

pub use backend::{
    CancelToken, NcnnVulkanBackend, ProgressCallback, ProgressUpdate, UpscaleBackend,
    create_backend, find_ncnn_binary, is_onnx_compiled, parse_ncnn_progress,
};
#[cfg(feature = "onnx")]
pub use backend::OnnxBackend;
pub use config::{
    BackendKind, ExportConfig, InferenceConfig, OnnxProvider, OutputFormat, PostProcessConfig,
    PostProcessPreset, ResizeFilter,
};
pub use error::{RealscaleError, Result};
pub use metadata::{ImageMetadata, extract_metadata, has_transparency, save_image_with_metadata};
pub use models::{
    ModelFormat, ModelInfo, default_models_dir, infer_scale_from_name, resolve_model,
    scan_models_dir,
};
pub use pipeline::{
    PreparedUpscale, apply_monochrome_grain, apply_post_process, apply_unsharp_mask,
    blend_linear_srgb, compute_target_dims, prepare_upscale, prepare_upscale_from_file,
    resize_linear_srgb,
};

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba, RgbaImage};
    use img_parts::png::Png;
    use img_parts::{Bytes, ImageEXIF, ImageICC};
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn test_infer_scale_from_name() {
        assert_eq!(infer_scale_from_name("4xNomos8kSC"), Some(4));
        assert_eq!(infer_scale_from_name("4x_NMKD-Superscale-SP_178000_G"), Some(4));
        assert_eq!(infer_scale_from_name("4xLSDIRCompactC3"), Some(4));
        assert_eq!(infer_scale_from_name("RealESRGAN_x2plus"), Some(2));
        assert_eq!(infer_scale_from_name("realesrgan-x4plus"), Some(4));
        assert_eq!(infer_scale_from_name("model_3x_sharp"), Some(3));
        assert_eq!(infer_scale_from_name("span_x4"), Some(4));
        assert_eq!(infer_scale_from_name("my_model_8k"), None);
        assert_eq!(infer_scale_from_name("unknown_model"), None);
    }

    #[test]
    fn test_ncnn_progress_parser() {
        assert!((parse_ncnn_progress("12.50%").unwrap() - 0.125).abs() < 1e-5);
        assert!((parse_ncnn_progress("  100.00%  ").unwrap() - 1.0).abs() < 1e-5);
        assert!((parse_ncnn_progress("0.00%").unwrap() - 0.0).abs() < 1e-5);
        assert!(parse_ncnn_progress("[0 NVIDIA GeForce RTX 4090] queueC=0").is_none());
    }

    #[test]
    fn test_resize_linear_srgb_dimensions() {
        let img = RgbaImage::from_pixel(16, 12, Rgba([120, 180, 210, 255]));
        let up = resize_linear_srgb(&img, 64, 48, ResizeFilter::Lanczos3).unwrap();
        assert_eq!(up.dimensions(), (64, 48));
        // Uniform color should remain uniform across center pixels.
        let center = up.get_pixel(32, 24);
        assert!((center[0] as i32 - 120).abs() <= 1);
        assert!((center[1] as i32 - 180).abs() <= 1);
        assert!((center[2] as i32 - 210).abs() <= 1);

        let down = resize_linear_srgb(&up, 32, 24, ResizeFilter::Mitchell).unwrap();
        assert_eq!(down.dimensions(), (32, 24));
    }

    #[test]
    fn test_blend_math_endpoints_and_linear_midpoint() {
        let classic = RgbaImage::from_pixel(8, 8, Rgba([0, 0, 0, 255]));
        let ai = RgbaImage::from_pixel(8, 8, Rgba([255, 255, 255, 255]));

        // 0% AI == bit-exact classic.
        let p0 = blend_linear_srgb(&classic, &ai, 0.0).unwrap();
        assert_eq!(p0.as_raw(), classic.as_raw());

        // 100% AI == bit-exact AI.
        let p100 = blend_linear_srgb(&classic, &ai, 100.0).unwrap();
        assert_eq!(p100.as_raw(), ai.as_raw());

        // 50% linear blend between black (0.0) and white (1.0) is 0.5 linear -> ~188 sRGB (NOT 128).
        let p50 = blend_linear_srgb(&classic, &ai, 50.0).unwrap();
        let px = p50.get_pixel(0, 0);
        assert!(
            (185..=190).contains(&px[0]),
            "expected ~188 in linear sRGB midpoint, got {}",
            px[0]
        );
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
        assert_eq!(px[3], 255);
    }

    #[test]
    fn test_monochrome_grain_bounds_and_determinism() {
        let img = RgbaImage::from_pixel(32, 32, Rgba([128, 128, 128, 200]));

        // 0% grain is a bit-exact no-op.
        let g0 = apply_monochrome_grain(&img, 0.0, 42);
        assert_eq!(g0.as_raw(), img.as_raw());

        let g1 = apply_monochrome_grain(&img, 3.0, 42);
        let g2 = apply_monochrome_grain(&img, 3.0, 42);
        assert_eq!(g1.as_raw(), g2.as_raw(), "grain must be deterministic");

        // Verify monochrome property (R == G == B on neutral gray) and alpha preservation.
        let mut saw_variation = false;
        for px in g1.pixels() {
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
            assert_eq!(px[3], 200);
            if px[0] != 128 {
                saw_variation = true;
            }
            assert!((110..=146).contains(&px[0]));
        }
        assert!(saw_variation, "expected grain variation on midtone gray");
    }

    #[test]
    fn test_unsharp_mask_zero_noop_and_edge_boost() {
        let mut img: RgbaImage = ImageBuffer::from_pixel(16, 16, Rgba([100, 100, 100, 255]));
        for y in 0..16 {
            for x in 8..16 {
                img.put_pixel(x, y, Rgba([150, 150, 150, 255]));
            }
        }

        let u0 = apply_unsharp_mask(&img, 0.0);
        assert_eq!(u0.as_raw(), img.as_raw());

        let u50 = apply_unsharp_mask(&img, 50.0);
        // Dark side of edge should darken slightly; bright side should brighten slightly.
        assert!(u50.get_pixel(7, 8)[0] < 100);
        assert!(u50.get_pixel(8, 8)[0] > 150);
    }

    #[test]
    fn test_model_scanner_pairs_ncnn_and_onnx() {
        let dir = TempDir::new().unwrap();
        let sub = dir.path().join("photoreal");
        fs::create_dir_all(&sub).unwrap();

        // Valid NCNN pair.
        fs::write(sub.join("4xNomos8kSC.param"), b"7767517\n").unwrap();
        fs::write(sub.join("4xNomos8kSC.bin"), b"weights").unwrap();

        // Orphan .param without .bin must be ignored.
        fs::write(dir.path().join("orphan.param"), b"7767517\n").unwrap();

        // Valid ONNX model.
        fs::write(dir.path().join("2x_SPAN.onnx"), b"onnx").unwrap();

        let found = scan_models_dir(dir.path());
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].name, "2x_SPAN");
        assert_eq!(found[0].format, ModelFormat::Onnx);
        assert_eq!(found[0].inferred_scale, 2);

        assert_eq!(found[1].name, "4xNomos8kSC");
        assert_eq!(found[1].format, ModelFormat::Ncnn);
        assert_eq!(found[1].inferred_scale, 4);
        assert!(found[1].bin_path.is_some());
    }

    #[test]
    fn test_metadata_roundtrip_png_and_jpeg() {
        let dir = TempDir::new().unwrap();
        let src_png = dir.path().join("src.png");
        let out_png = dir.path().join("out.png");
        let out_jpg = dir.path().join("out.jpg");

        let img = RgbaImage::from_pixel(8, 8, Rgba([60, 120, 180, 255]));
        img.save(&src_png).unwrap();

        // Inject synthetic ICC + EXIF chunks into src.png.
        let raw = fs::read(&src_png).unwrap();
        let mut png = Png::from_bytes(Bytes::from(raw)).unwrap();
        let dummy_icc = b"TEST_ICC_PROFILE_BYTES".to_vec();
        let dummy_exif = b"Exif\0\0TEST_EXIF".to_vec();
        png.set_icc_profile(Some(Bytes::from(dummy_icc.clone())));
        png.set_exif(Some(Bytes::from(dummy_exif.clone())));
        png.encoder()
            .write_to(fs::File::create(&src_png).unwrap())
            .unwrap();

        let extracted = extract_metadata(&src_png);
        assert_eq!(extracted.icc_profile.as_deref(), Some(dummy_icc.as_slice()));
        assert_eq!(extracted.exif.as_deref(), Some(dummy_exif.as_slice()));

        let export_png = ExportConfig {
            format: OutputFormat::Png,
            jpeg_quality: 95,
            preserve_metadata: true,
        };
        save_image_with_metadata(&img, false, &extracted, &export_png, &out_png).unwrap();
        let reloaded_png = extract_metadata(&out_png);
        assert_eq!(
            reloaded_png.icc_profile.as_deref(),
            Some(dummy_icc.as_slice())
        );
        assert_eq!(reloaded_png.exif.as_deref(), Some(dummy_exif.as_slice()));

        let export_jpg = ExportConfig {
            format: OutputFormat::Jpeg,
            jpeg_quality: 92,
            preserve_metadata: true,
        };
        save_image_with_metadata(&img, false, &extracted, &export_jpg, &out_jpg).unwrap();
        let reloaded_jpg = extract_metadata(&out_jpg);
        assert_eq!(
            reloaded_jpg.icc_profile.as_deref(),
            Some(dummy_icc.as_slice())
        );
        assert_eq!(reloaded_jpg.exif.as_deref(), Some(dummy_exif.as_slice()));
    }

    #[test]
    fn test_default_models_dir_ends_with_models() {
        let dir = default_models_dir();
        assert_eq!(dir.file_name().and_then(|n| n.to_str()), Some("models"));
    }

    #[test]
    fn test_post_process_presets() {
        for preset in PostProcessPreset::ALL {
            let cfg = preset.to_config(Some(2.0));
            assert_eq!(cfg.outscale, Some(2.0));
            assert!(preset.matches(
                cfg.realism_blend,
                cfg.film_grain,
                cfg.unsharp_amount,
                cfg.classic_filter
            ));
        }
        assert!(PostProcessPreset::NaturalPhoto.matches(75.0, 1.5, 0.0, ResizeFilter::Lanczos3));
        assert!(!PostProcessPreset::NaturalPhoto.matches(60.0, 2.2, 0.0, ResizeFilter::Mitchell));
    }
}
