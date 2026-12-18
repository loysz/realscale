use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Supported AI inference backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BackendKind {
    #[default]
    NcnnVulkan,
    Onnx,
}

impl BackendKind {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::NcnnVulkan => "NCNN Vulkan (realesrgan-ncnn-vulkan)",
            Self::Onnx => "ONNX Runtime (Native)",
        }
    }
}

/// Hardware execution provider for the ONNX Runtime backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OnnxProvider {
    #[default]
    Auto,
    Cuda,
    DirectMl,
    Cpu,
}

impl OnnxProvider {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Auto => "Auto (CUDA -> DirectML -> CPU)",
            Self::Cuda => "CUDA (NVIDIA)",
            Self::DirectMl => "DirectML (Windows GPU)",
            Self::Cpu => "CPU",
        }
    }
}

/// Classic linear-space resampling filter used for Realism Blend and target outscale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ResizeFilter {
    #[default]
    Lanczos3,
    Mitchell,
}

impl ResizeFilter {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Lanczos3 => "Lanczos3 (Crisp)",
            Self::Mitchell => "Mitchell (Balanced)",
        }
    }
}

/// Output image file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OutputFormat {
    #[default]
    Png,
    Jpeg,
    Webp,
    Tiff16,
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
            Self::Tiff16 => "tif",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Png => "PNG (Lossless 8-bit)",
            Self::Jpeg => "JPEG (High Quality)",
            Self::Webp => "WebP (Lossless)",
            Self::Tiff16 => "TIFF (16-bit Lossless)",
        }
    }
}

/// Configuration for running an AI super-resolution backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    pub backend: BackendKind,
    pub model_path: PathBuf,
    /// Optional manual model scale factor override (2, 3, or 4). If `None`, uses inferred scale.
    pub scale_override: Option<u32>,
    /// Tile size in pixels. For NCNN, `0` = auto. For ONNX, `0` defaults to 256.
    pub tile_size: u32,
    /// Tile overlap in pixels for ONNX feathered blending (recommended 16-32).
    pub tile_overlap: u32,
    /// GPU index string passed to `realesrgan-ncnn-vulkan -g` (e.g. `"0"` or `"0,1"`).
    pub gpu_id: Option<String>,
    /// Enable test-time augmentation (`-x`) in NCNN backend.
    pub tta: bool,
    /// Thread count spec passed to `realesrgan-ncnn-vulkan -j` (e.g. `"1:2:2"`).
    pub threads: Option<String>,
    /// Optional explicit path to the `realesrgan-ncnn-vulkan` executable.
    pub ncnn_bin: Option<PathBuf>,
    /// Execution provider preference for ONNX backend.
    pub onnx_provider: OnnxProvider,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            backend: BackendKind::NcnnVulkan,
            model_path: PathBuf::new(),
            scale_override: None,
            tile_size: 0,
            tile_overlap: 24,
            gpu_id: None,
            tta: false,
            threads: None,
            ncnn_bin: None,
            onnx_provider: OnnxProvider::Auto,
        }
    }
}

/// One-click photography presets for the Anti-AI-Slop post-processing pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostProcessPreset {
    /// Balanced natural photography (75% AI, 1.5% grain, Lanczos3).
    NaturalPhoto,
    /// Preserves skin pores & film texture (60% AI, 2.2% grain, Mitchell).
    SoftPortrait,
    /// Crisp edges for architecture, products & landscapes (85% AI, 0.8% grain, 20% sharpen, Lanczos3).
    CrispDetail,
    /// Pure neural output without classic blend or grain (100% AI, 0% grain).
    CleanAi,
}

impl PostProcessPreset {
    pub const ALL: [Self; 4] = [
        Self::NaturalPhoto,
        Self::SoftPortrait,
        Self::CrispDetail,
        Self::CleanAi,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::NaturalPhoto => "Natural Photo",
            Self::SoftPortrait => "Soft Portrait",
            Self::CrispDetail => "Crisp Detail",
            Self::CleanAi => "Clean AI",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::NaturalPhoto => "75% AI / 25% Lanczos3, 1.5% grain — everyday natural photography",
            Self::SoftPortrait => "60% AI / 40% Mitchell, 2.2% grain — natural skin & analog texture",
            Self::CrispDetail => "85% AI / 15% Lanczos3, 0.8% grain, 20% sharpen — crisp architecture & products",
            Self::CleanAi => "100% AI, 0% grain — pure neural output for artwork or comparison",
        }
    }

    pub fn to_config(self, outscale: Option<f32>) -> PostProcessConfig {
        match self {
            Self::NaturalPhoto => PostProcessConfig {
                outscale,
                classic_filter: ResizeFilter::Lanczos3,
                realism_blend: 75.0,
                film_grain: 1.5,
                grain_seed: 42,
                unsharp_amount: 0.0,
            },
            Self::SoftPortrait => PostProcessConfig {
                outscale,
                classic_filter: ResizeFilter::Mitchell,
                realism_blend: 60.0,
                film_grain: 2.2,
                grain_seed: 42,
                unsharp_amount: 0.0,
            },
            Self::CrispDetail => PostProcessConfig {
                outscale,
                classic_filter: ResizeFilter::Lanczos3,
                realism_blend: 85.0,
                film_grain: 0.8,
                grain_seed: 42,
                unsharp_amount: 20.0,
            },
            Self::CleanAi => PostProcessConfig {
                outscale,
                classic_filter: ResizeFilter::Lanczos3,
                realism_blend: 100.0,
                film_grain: 0.0,
                grain_seed: 42,
                unsharp_amount: 0.0,
            },
        }
    }

    pub fn matches(self, blend: f32, grain: f32, sharpen: f32, filter: ResizeFilter) -> bool {
        let cfg = self.to_config(None);
        (blend - cfg.realism_blend).abs() < 0.05
            && (grain - cfg.film_grain).abs() < 0.05
            && (sharpen - cfg.unsharp_amount).abs() < 0.05
            && filter == cfg.classic_filter
    }
}

/// Anti-AI-Slop post-processing parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostProcessConfig {
    /// Optional final scale relative to the original image (e.g., `Some(2.0)` downscales a 4x output to 2x).
    pub outscale: Option<f32>,
    /// Resampling kernel used in linear sRGB space.
    pub classic_filter: ResizeFilter,
    /// Percentage of AI output vs classic Lanczos3 (`0.0` = pure classic, `100.0` = pure AI).
    pub realism_blend: f32,
    /// Monochrome luminance-weighted film grain strength (`0.0..=10.0`).
    pub film_grain: f32,
    /// Deterministic PRNG seed for film grain.
    pub grain_seed: u64,
    /// Optional gentle unsharp mask strength (`0.0..=100.0`).
    pub unsharp_amount: f32,
}

impl Default for PostProcessConfig {
    fn default() -> Self {
        Self {
            outscale: None,
            classic_filter: ResizeFilter::Lanczos3,
            realism_blend: 75.0,
            film_grain: 1.5,
            grain_seed: 42,
            unsharp_amount: 0.0,
        }
    }
}

/// File export configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportConfig {
    pub format: OutputFormat,
    /// JPEG encoder quality (`1..=100`).
    pub jpeg_quality: u8,
    /// Copy source ICC color profile and EXIF metadata when supported.
    pub preserve_metadata: bool,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            format: OutputFormat::Png,
            jpeg_quality: 95,
            preserve_metadata: true,
        }
    }
}
