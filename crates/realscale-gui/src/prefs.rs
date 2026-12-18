use directories::ProjectDirs;
use realscale_core::{
    BackendKind, OnnxProvider, OutputFormat, ResizeFilter, default_models_dir,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OutscaleMode {
    #[default]
    Native,
    Half2x,
    Custom,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPrefs {
    pub models_dir: PathBuf,
    pub output_dir: PathBuf,
    pub last_model: Option<String>,
    pub backend: BackendKind,
    pub onnx_provider: OnnxProvider,
    pub scale_override: Option<u32>,
    pub outscale_mode: OutscaleMode,
    pub custom_outscale: f32,
    pub classic_filter: ResizeFilter,
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub gpu_id: String,
    pub tta: bool,
    pub realism_blend: f32,
    pub film_grain: f32,
    pub unsharp_amount: f32,
    pub output_format: OutputFormat,
    pub jpeg_quality: u8,
    pub preserve_metadata: bool,
}

fn default_output_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        return exe_dir.join("output");
    }
    PathBuf::from("output")
}

impl Default for UserPrefs {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            output_dir: default_output_dir(),
            last_model: None,
            backend: BackendKind::NcnnVulkan,
            onnx_provider: OnnxProvider::Auto,
            scale_override: None,
            outscale_mode: OutscaleMode::Native,
            custom_outscale: 2.0,
            classic_filter: ResizeFilter::Lanczos3,
            tile_size: 0,
            tile_overlap: 24,
            gpu_id: String::new(),
            tta: false,
            realism_blend: 75.0,
            film_grain: 1.5,
            unsharp_amount: 0.0,
            output_format: OutputFormat::Png,
            jpeg_quality: 95,
            preserve_metadata: true,
        }
    }
}

pub fn prefs_file_path() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("io", "realscale", "RealScale") {
        return proj.config_dir().join("prefs.toml");
    }
    PathBuf::from("realscale_prefs.toml")
}

pub fn load_prefs() -> UserPrefs {
    let path = prefs_file_path();
    if let Ok(text) = fs::read_to_string(&path)
        && let Ok(mut parsed) = toml::from_str::<UserPrefs>(&text)
    {
        if parsed.backend == BackendKind::Onnx && !realscale_core::is_onnx_compiled() {
            parsed.backend = BackendKind::NcnnVulkan;
        }
        if !parsed.models_dir.is_dir() {
            let fallback = default_models_dir();
            if fallback.is_dir() {
                parsed.models_dir = fallback;
            }
        }
        return parsed;
    }
    UserPrefs::default()
}

pub fn save_prefs(prefs: &UserPrefs) {
    let path = prefs_file_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(serialized) = toml::to_string_pretty(prefs) {
        let _ = fs::write(&path, serialized);
    }
}
