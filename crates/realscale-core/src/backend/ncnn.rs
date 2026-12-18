use crate::backend::{CancelToken, ProgressCallback, ProgressUpdate, UpscaleBackend};
use crate::config::InferenceConfig;
use crate::error::{RealscaleError, Result};
use crate::models::{ModelFormat, ModelInfo};
use image::{DynamicImage, ImageFormat, ImageReader, RgbaImage};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use tempfile::TempDir;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

/// Windows `CREATE_NO_WINDOW` process creation flag so GUI subprocesses do not flash a console.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Backend wrapping `realesrgan-ncnn-vulkan` for Vulkan-accelerated NCNN `.param`/`.bin` inference.
#[derive(Debug, Default, Clone)]
pub struct NcnnVulkanBackend;

impl NcnnVulkanBackend {
    pub fn new() -> Self {
        Self
    }
}

/// Locate the `realesrgan-ncnn-vulkan` binary in portable exe-relative order:
/// 1. Explicit override path (if provided)
/// 2. `<exe_dir>/bin/realesrgan-ncnn-vulkan[.exe]`
/// 3. `<exe_dir>/realesrgan-ncnn-vulkan[.exe]`
/// 4. `./bin/realesrgan-ncnn-vulkan[.exe]` (current working directory)
/// 5. `./realesrgan-ncnn-vulkan[.exe]` (current working directory)
/// 6. System `PATH`
pub fn find_ncnn_binary(override_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = override_path
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }

    let bin_name = if cfg!(windows) {
        "realesrgan-ncnn-vulkan.exe"
    } else {
        "realesrgan-ncnn-vulkan"
    };

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        let exe_bin_sub = exe_dir.join("bin").join(bin_name);
        if exe_bin_sub.is_file() {
            return Some(exe_bin_sub);
        }
        let exe_bin_direct = exe_dir.join(bin_name);
        if exe_bin_direct.is_file() {
            return Some(exe_bin_direct);
        }
    }

    let cwd_bin = PathBuf::from("bin").join(bin_name);
    if cwd_bin.is_file() {
        return Some(cwd_bin);
    }

    let cwd_direct = PathBuf::from(bin_name);
    if cwd_direct.is_file() {
        return Some(cwd_direct);
    }

    which::which("realesrgan-ncnn-vulkan").ok()
}

/// Parse progress percentage from `realesrgan-ncnn-vulkan` stderr output (e.g. `"12.50%"` -> `0.125`).
pub fn parse_ncnn_progress(line: &str) -> Option<f32> {
    let trimmed = line.trim();
    let pct_idx = trimmed.rfind('%')?;
    let prefix = &trimmed[..pct_idx];
    let num_str = prefix
        .rsplit(|c: char| !c.is_ascii_digit() && c != '.')
        .next()?;
    if num_str.is_empty() {
        return None;
    }
    let val: f32 = num_str.parse().ok()?;
    if (0.0..=100.0).contains(&val) {
        Some((val / 100.0).clamp(0.0, 1.0))
    } else {
        None
    }
}

impl UpscaleBackend for NcnnVulkanBackend {
    fn name(&self) -> &'static str {
        "NCNN Vulkan (realesrgan-ncnn-vulkan)"
    }

    fn upscale(
        &self,
        input: &DynamicImage,
        model: &ModelInfo,
        config: &InferenceConfig,
        cancel: &CancelToken,
        progress: Option<&ProgressCallback>,
    ) -> Result<RgbaImage> {
        if model.format != ModelFormat::Ncnn {
            return Err(RealscaleError::InvalidConfig(format!(
                "NCNN backend requires a .param/.bin model, got '{}'",
                model.path.display()
            )));
        }
        if !model.path.is_file() {
            return Err(RealscaleError::ModelNotFound(model.path.clone()));
        }
        let bin_file = model
            .bin_path
            .as_ref()
            .filter(|p| p.is_file())
            .ok_or_else(|| RealscaleError::ModelNotFound(model.path.with_extension("bin")))?;
        let _ = bin_file;

        let exe_path = find_ncnn_binary(config.ncnn_bin.as_deref()).ok_or_else(|| {
            RealscaleError::BinaryNotFound(
                "Could not find realesrgan-ncnn-vulkan in ./bin/, app directory, or PATH"
                    .to_string(),
            )
        })?;

        let model_dir = model.path.parent().unwrap_or_else(|| Path::new("."));
        let model_stem = model
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| RealscaleError::InvalidConfig("Invalid model filename".to_string()))?;

        let scale = config.scale_override.unwrap_or(model.inferred_scale);
        if !matches!(scale, 2..=4) {
            return Err(RealscaleError::InvalidConfig(format!(
                "realesrgan-ncnn-vulkan supports scale 2, 3, or 4 (got {scale})"
            )));
        }

        let tmp = TempDir::new()?;
        let in_path = tmp.path().join("input.png");
        let out_path = tmp.path().join("output.png");

        if cancel.load(Ordering::Relaxed) {
            return Err(RealscaleError::Cancelled);
        }

        if let Some(cb) = progress {
            cb(ProgressUpdate {
                fraction: 0.05,
                message: "Preparing input frame for NCNN Vulkan...".to_string(),
            });
        }

        input.save_with_format(&in_path, ImageFormat::Png)?;

        let mut cmd = Command::new(&exe_path);
        cmd.arg("-i")
            .arg(&in_path)
            .arg("-o")
            .arg(&out_path)
            .arg("-m")
            .arg(model_dir)
            .arg("-n")
            .arg(model_stem)
            .arg("-s")
            .arg(scale.to_string())
            .arg("-t")
            .arg(config.tile_size.to_string())
            .arg("-f")
            .arg("png")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        if let Some(gpu) = config.gpu_id.as_deref().filter(|s| !s.trim().is_empty()) {
            cmd.arg("-g").arg(gpu.trim());
        }
        if let Some(threads) = config.threads.as_deref().filter(|s| !s.trim().is_empty()) {
            cmd.arg("-j").arg(threads.trim());
        }
        if config.tta {
            cmd.arg("-x");
        }

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd.spawn().map_err(|e| {
            RealscaleError::BackendExecution(format!(
                "Failed to launch '{}': {e}",
                exe_path.display()
            ))
        })?;

        let stderr_logs = Arc::new(Mutex::new(Vec::<String>::new()));
        let stderr_reader_handle = child.stderr.take().map(|mut stderr| {
            let logs = Arc::clone(&stderr_logs);
            let cb_opt = progress.cloned();
            thread::spawn(move || {
                let mut buf = [0u8; 512];
                let mut acc = String::new();
                loop {
                    match stderr.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            let chunk = String::from_utf8_lossy(&buf[..n]);
                            acc.push_str(&chunk);
                            while let Some(pos) = acc.find(['\r', '\n']) {
                                let line = acc[..pos].trim().to_string();
                                acc.drain(..=pos);
                                if line.is_empty() {
                                    continue;
                                }
                                if let Some(frac) = parse_ncnn_progress(&line) {
                                    if let Some(cb) = &cb_opt {
                                        cb(ProgressUpdate {
                                            fraction: 0.08 + frac * 0.80,
                                            message: format!(
                                                "NCNN Vulkan inference ({:.0}%)...",
                                                frac * 100.0
                                            ),
                                        });
                                    }
                                } else if let Ok(mut guard) = logs.lock() {
                                    if guard.len() >= 40 {
                                        guard.remove(0);
                                    }
                                    guard.push(line);
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let rem = acc.trim();
                if !rem.is_empty()
                    && parse_ncnn_progress(rem).is_none()
                    && let Ok(mut guard) = logs.lock()
                {
                    guard.push(rem.to_string());
                }
            })
        });

        let status = loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(handle) = stderr_reader_handle {
                    let _ = handle.join();
                }
                return Err(RealscaleError::Cancelled);
            }

            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => thread::sleep(Duration::from_millis(30)),
                Err(e) => {
                    let _ = child.kill();
                    if let Some(handle) = stderr_reader_handle {
                        let _ = handle.join();
                    }
                    return Err(RealscaleError::BackendExecution(format!(
                        "Error waiting for NCNN process: {e}"
                    )));
                }
            }
        };

        if let Some(handle) = stderr_reader_handle {
            let _ = handle.join();
        }

        if !status.success() {
            let details = stderr_logs
                .lock()
                .map(|g| g.join(" | "))
                .unwrap_or_default();
            return Err(RealscaleError::BackendExecution(format!(
                "realesrgan-ncnn-vulkan exited with status {status}. Details: {details}"
            )));
        }

        if !out_path.is_file() {
            let details = stderr_logs
                .lock()
                .map(|g| g.join(" | "))
                .unwrap_or_default();
            return Err(RealscaleError::BackendExecution(format!(
                "NCNN completed without producing output image. Details: {details}"
            )));
        }

        let decoded = ImageReader::open(&out_path)?
            .with_guessed_format()
            .map_err(RealscaleError::Io)?
            .decode()?;

        Ok(decoded.to_rgba8())
    }
}
