use crate::error::{RealscaleError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// On-disk format of a super-resolution model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFormat {
    /// NCNN `.param` + `.bin` pair for `realesrgan-ncnn-vulkan`.
    Ncnn,
    /// Single `.onnx` graph for ONNX Runtime.
    Onnx,
}

impl ModelFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ncnn => "NCNN",
            Self::Onnx => "ONNX",
        }
    }
}

/// Discovered super-resolution model metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub format: ModelFormat,
    /// Primary model file: `.param` for NCNN, `.onnx` for ONNX.
    pub path: PathBuf,
    /// Associated `.bin` weights path for NCNN models.
    pub bin_path: Option<PathBuf>,
    /// Scale factor inferred from filename (defaults to `4` if unknown).
    pub inferred_scale: u32,
}

/// Infer an integer scale factor (`2`, `3`, or `4`) from a model filename or stem.
///
/// Recognizes community naming patterns such as:
/// - `4xNomos8kSC`, `4x_NMKD-Superscale-SP_178000_G`, `2x-AnimeSharp`
/// - `realesrgan-x4plus`, `RealESRGAN_x2plus`, `span_x4`, `model_3x`
///
/// Avoids false positives on resolutions or iteration counts like `8k` or `178000`.
pub fn infer_scale_from_name(name: &str) -> Option<u32> {
    let lower = name.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let len = bytes.len();

    for i in 0..len {
        let ch = bytes[i];
        if !matches!(ch, b'2' | b'3' | b'4') {
            continue;
        }
        let scale = (ch - b'0') as u32;

        // Pattern A: `<d>x...` (e.g. `4xNomos8kSC`, `4x_NMKD`, `model_3x`, `2x`)
        let next_is_x = i + 1 < len && bytes[i + 1] == b'x';
        let prev_boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if next_is_x && prev_boundary {
            let after_x_ok = i + 2 >= len || !bytes[i + 2].is_ascii_digit();
            if after_x_ok {
                return Some(scale);
            }
        }

        // Pattern B: `...x<d>...` (e.g. `realesrgan-x4plus`, `x2plus`, `model_x4`)
        let prev_is_x = i > 0 && bytes[i - 1] == b'x';
        if prev_is_x {
            let before_x_boundary = i == 1 || !bytes[i - 2].is_ascii_alphanumeric();
            let after_d_ok = i + 1 >= len || !bytes[i + 1].is_ascii_digit();
            if before_x_boundary && after_d_ok {
                return Some(scale);
            }
        }
    }

    None
}

/// Scan a directory (up to depth 3) for valid NCNN (`.param` + `.bin`) pairs and `.onnx` files.
pub fn scan_models_dir(dir: &Path) -> Vec<ModelInfo> {
    if !dir.is_dir() {
        return Vec::new();
    }

    let mut models = Vec::new();
    let mut seen_paths = HashSet::new();

    for entry in WalkDir::new(dir)
        .max_depth(3)
        .follow_links(true)
        .into_iter()
        .filter_map(std::result::Result::ok)
    {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }

        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };

        let ext_lower = ext.to_ascii_lowercase();
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };

        match ext_lower.as_str() {
            "param" => {
                let bin_candidate = path.with_extension("bin");
                if bin_candidate.is_file() && seen_paths.insert(path.to_path_buf()) {
                    let inferred_scale = infer_scale_from_name(stem).unwrap_or(4);
                    models.push(ModelInfo {
                        name: stem.to_string(),
                        format: ModelFormat::Ncnn,
                        path: path.to_path_buf(),
                        bin_path: Some(bin_candidate),
                        inferred_scale,
                    });
                }
            }
            "onnx" if seen_paths.insert(path.to_path_buf()) => {
                let inferred_scale = infer_scale_from_name(stem).unwrap_or(4);
                models.push(ModelInfo {
                    name: stem.to_string(),
                    format: ModelFormat::Onnx,
                    path: path.to_path_buf(),
                    bin_path: None,
                    inferred_scale,
                });
            }
            _ => {}
        }
    }

    models.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    models
}

/// Resolve a model either from an explicit file path (`.param` or `.onnx`) or by name inside `models_dir`.
pub fn resolve_model(models_dir: &Path, query: &str) -> Result<ModelInfo> {
    let as_path = PathBuf::from(query);
    if as_path.is_file() {
        let ext = as_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let stem = as_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let inferred_scale = infer_scale_from_name(&stem).unwrap_or(4);

        return match ext.as_str() {
            "param" => {
                let bin = as_path.with_extension("bin");
                if !bin.is_file() {
                    return Err(RealscaleError::ModelNotFound(bin));
                }
                Ok(ModelInfo {
                    name: stem,
                    format: ModelFormat::Ncnn,
                    path: as_path,
                    bin_path: Some(bin),
                    inferred_scale,
                })
            }
            "onnx" => Ok(ModelInfo {
                name: stem,
                format: ModelFormat::Onnx,
                path: as_path,
                bin_path: None,
                inferred_scale,
            }),
            _ => Err(RealscaleError::InvalidConfig(format!(
                "Unsupported model extension for '{}'; expected .param or .onnx",
                as_path.display()
            ))),
        };
    }

    let models = scan_models_dir(models_dir);
    let query_lower = query.to_ascii_lowercase();

    // Prefer exact case-insensitive name match first.
    if let Some(found) = models
        .iter()
        .find(|m| m.name.to_ascii_lowercase() == query_lower)
    {
        return Ok(found.clone());
    }

    // Fallback to unique prefix/substring match.
    let partial: Vec<&ModelInfo> = models
        .iter()
        .filter(|m| m.name.to_ascii_lowercase().contains(&query_lower))
        .collect();
    if partial.len() == 1 {
        return Ok(partial[0].clone());
    }

    Err(RealscaleError::ModelNotFound(PathBuf::from(query)))
}

/// Resolve the default `models` directory in portable exe-relative order:
/// 1. `<exe_dir>/models` if it exists
/// 2. `./models` (current working directory) if it exists
/// 3. `<exe_dir>/models` (falling back to `./models` if `current_exe()` is unavailable)
pub fn default_models_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        let exe_models = exe_dir.join("models");
        if exe_models.is_dir() {
            return exe_models;
        }
        let cwd_models = PathBuf::from("models");
        if cwd_models.is_dir() {
            return cwd_models;
        }
        return exe_models;
    }

    PathBuf::from("models")
}
