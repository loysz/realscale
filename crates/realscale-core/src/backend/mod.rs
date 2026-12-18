pub mod ncnn;
#[cfg(feature = "onnx")]
pub mod onnx;

use crate::config::{BackendKind, InferenceConfig};
use crate::error::Result;
use crate::models::ModelInfo;
use image::{DynamicImage, RgbaImage};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub use ncnn::{NcnnVulkanBackend, find_ncnn_binary, parse_ncnn_progress};
#[cfg(feature = "onnx")]
pub use onnx::OnnxBackend;

/// Shared cooperative cancellation flag.
pub type CancelToken = Arc<AtomicBool>;

/// Progress update emitted during inference and post-processing.
#[derive(Debug, Clone)]
pub struct ProgressUpdate {
    /// Normalized progress in `0.0..=1.0`.
    pub fraction: f32,
    pub message: String,
}

/// Thread-safe progress listener.
pub type ProgressCallback = Arc<dyn Fn(ProgressUpdate) + Send + Sync>;

/// Hot-swappable super-resolution inference backend abstraction.
pub trait UpscaleBackend: Send + Sync {
    fn name(&self) -> &'static str;

    fn upscale(
        &self,
        input: &DynamicImage,
        model: &ModelInfo,
        config: &InferenceConfig,
        cancel: &CancelToken,
        progress: Option<&ProgressCallback>,
    ) -> Result<RgbaImage>;
}

/// Returns `true` when `realscale-core` was compiled with the `onnx` feature.
pub const fn is_onnx_compiled() -> bool {
    cfg!(feature = "onnx")
}

/// Construct a concrete backend instance for the given `BackendKind`.
pub fn create_backend(kind: BackendKind) -> Result<Box<dyn UpscaleBackend>> {
    match kind {
        BackendKind::NcnnVulkan => Ok(Box::new(NcnnVulkanBackend::new())),
        BackendKind::Onnx => {
            #[cfg(feature = "onnx")]
            {
                Ok(Box::new(OnnxBackend::new()))
            }
            #[cfg(not(feature = "onnx"))]
            {
                Err(crate::error::RealscaleError::OnnxUnavailable)
            }
        }
    }
}
