use std::path::PathBuf;
use thiserror::Error;

/// Unified error type for `realscale-core`.
#[derive(Debug, Error)]
pub enum RealscaleError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Image decode/encode error: {0}")]
    Image(#[from] image::ImageError),

    #[error("Image resize error: {0}")]
    Resize(String),

    #[error("Required inference binary not found: {0}")]
    BinaryNotFound(String),

    #[error("Model not found: {0}")]
    ModelNotFound(PathBuf),

    #[error("Backend execution failed: {0}")]
    BackendExecution(String),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Upscale job cancelled by user")]
    Cancelled,

    #[error("Metadata preservation error: {0}")]
    Metadata(String),

    #[error("ONNX backend unavailable: rebuild with `--features onnx` to enable native ONNX Runtime")]
    OnnxUnavailable,

    #[error("ONNX Runtime error: {0}")]
    OnnxRuntime(String),
}

pub type Result<T> = std::result::Result<T, RealscaleError>;
