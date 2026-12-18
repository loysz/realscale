use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use indicatif::{ProgressBar, ProgressStyle};
use realscale_core::{
    BackendKind, ExportConfig, InferenceConfig, ModelFormat, ModelInfo, OnnxProvider,
    OutputFormat, PostProcessPreset, ProgressCallback, ProgressUpdate, ResizeFilter,
    apply_post_process, create_backend, default_models_dir, find_ncnn_binary, is_onnx_compiled,
    prepare_upscale_from_file, resolve_model, save_image_with_metadata, scan_models_dir,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use walkdir::WalkDir;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
    Ncnn,
    Onnx,
}

impl From<CliBackend> for BackendKind {
    fn from(value: CliBackend) -> Self {
        match value {
            CliBackend::Ncnn => BackendKind::NcnnVulkan,
            CliBackend::Onnx => BackendKind::Onnx,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliOnnxProvider {
    Auto,
    Cuda,
    Directml,
    Cpu,
}

impl From<CliOnnxProvider> for OnnxProvider {
    fn from(value: CliOnnxProvider) -> Self {
        match value {
            CliOnnxProvider::Auto => OnnxProvider::Auto,
            CliOnnxProvider::Cuda => OnnxProvider::Cuda,
            CliOnnxProvider::Directml => OnnxProvider::DirectMl,
            CliOnnxProvider::Cpu => OnnxProvider::Cpu,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreset {
    NaturalPhoto,
    SoftPortrait,
    CrispDetail,
    CleanAi,
}

impl From<CliPreset> for PostProcessPreset {
    fn from(value: CliPreset) -> Self {
        match value {
            CliPreset::NaturalPhoto => PostProcessPreset::NaturalPhoto,
            CliPreset::SoftPortrait => PostProcessPreset::SoftPortrait,
            CliPreset::CrispDetail => PostProcessPreset::CrispDetail,
            CliPreset::CleanAi => PostProcessPreset::CleanAi,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFilter {
    Lanczos3,
    Mitchell,
}

impl From<CliFilter> for ResizeFilter {
    fn from(value: CliFilter) -> Self {
        match value {
            CliFilter::Lanczos3 => ResizeFilter::Lanczos3,
            CliFilter::Mitchell => ResizeFilter::Mitchell,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFormat {
    Png,
    Jpeg,
    Jpg,
    Webp,
    Tiff,
}

impl From<CliFormat> for OutputFormat {
    fn from(value: CliFormat) -> Self {
        match value {
            CliFormat::Png => OutputFormat::Png,
            CliFormat::Jpeg | CliFormat::Jpg => OutputFormat::Jpeg,
            CliFormat::Webp => OutputFormat::Webp,
            CliFormat::Tiff => OutputFormat::Tiff16,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "realscale-cli",
    version,
    about = "Photography-grade AI image upscaler with Anti-AI-Slop linear-space Realism Blend & grain"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Input image file or directory
    #[arg(value_name = "INPUT")]
    input: Option<PathBuf>,

    /// Output file (for single image) or output directory (for batch)
    #[arg(short, long, value_name = "PATH")]
    output: Option<PathBuf>,

    /// Inference backend
    #[arg(long, value_enum, default_value_t = CliBackend::Ncnn)]
    backend: CliBackend,

    /// Model name (from --models-dir) or path to .param / .onnx
    #[arg(short, long, value_name = "NAME_OR_PATH")]
    model: Option<String>,

    /// Directory containing NCNN (.param/.bin) or .onnx models (defaults to <exe_dir>/models)
    #[arg(long, value_name = "DIR")]
    models_dir: Option<PathBuf>,

    /// Override model native scale factor (2, 3, or 4)
    #[arg(short, long, value_name = "SCALE")]
    scale: Option<u32>,

    /// Optional final scale relative to original (e.g. 2.0 to downscale 4x output to 2x)
    #[arg(long, value_name = "FACTOR")]
    outscale: Option<f32>,

    /// Tile size in pixels (0 = auto for NCNN, 256 default for ONNX)
    #[arg(short, long, default_value_t = 0, value_name = "PX")]
    tile: u32,

    /// Tile overlap in pixels for ONNX feathered blending
    #[arg(long, default_value_t = 24, value_name = "PX")]
    overlap: u32,

    /// Anti-AI-Slop post-processing preset (individual flags override preset values)
    #[arg(long, value_enum)]
    preset: Option<CliPreset>,

    /// Realism Blend: 0 = pure linear Lanczos3, 100 = pure AI (default 75)
    #[arg(long, value_name = "PERCENT")]
    blend: Option<f32>,

    /// Subtle monochrome luminance-weighted film grain (0.0 - 10.0)
    #[arg(long, value_name = "PERCENT")]
    grain: Option<f32>,

    /// Optional gentle unsharp mask after blending (0 - 100)
    #[arg(long, value_name = "PERCENT")]
    sharpen: Option<f32>,

    /// Linear-space classic resampling filter
    #[arg(long, value_enum)]
    filter: Option<CliFilter>,

    /// Output file format
    #[arg(short, long, value_enum, default_value_t = CliFormat::Png)]
    format: CliFormat,

    /// JPEG quality (1 - 100)
    #[arg(long, default_value_t = 95)]
    quality: u8,

    /// Do not copy ICC color profiles or EXIF metadata
    #[arg(long)]
    no_metadata: bool,

    /// GPU index for NCNN Vulkan (-g), e.g. 0
    #[arg(long, value_name = "ID")]
    gpu: Option<String>,

    /// Enable NCNN test-time augmentation (-x)
    #[arg(long)]
    tta: bool,

    /// NCNN thread config (-j load:proc:save), e.g. 1:2:2
    #[arg(long, value_name = "LOAD:PROC:SAVE")]
    threads: Option<String>,

    /// Explicit path to realesrgan-ncnn-vulkan executable
    #[arg(long, value_name = "PATH")]
    ncnn_bin: Option<PathBuf>,

    /// Execution provider preference for ONNX backend
    #[arg(long, value_enum, default_value_t = CliOnnxProvider::Auto)]
    onnx_provider: CliOnnxProvider,

    /// Recursively process subdirectories when INPUT is a directory
    #[arg(short, long)]
    recursive: bool,

    /// Print resolved files, model, and settings without running inference
    #[arg(long)]
    dry_run: bool,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Scan and list available NCNN and ONNX models
    ListModels {
        /// Directory to scan for models (defaults to <exe_dir>/models)
        #[arg(long, value_name = "DIR")]
        models_dir: Option<PathBuf>,
    },
}

fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "tif" | "tiff" | "bmp"
    )
}

fn collect_inputs(input: &Path, recursive: bool) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        bail!("Input path does not exist: {}", input.display());
    }

    let max_depth = if recursive { usize::MAX } else { 1 };
    let mut files: Vec<PathBuf> = WalkDir::new(input)
        .max_depth(max_depth)
        .into_iter()
        .filter_map(std::result::Result::ok)
        .filter(|e| e.path().is_file() && is_supported_image(e.path()))
        .map(|e| e.path().to_path_buf())
        .collect();
    files.sort();
    Ok(files)
}

fn pick_model(models_dir: &Path, query: Option<&str>, backend: BackendKind) -> Result<ModelInfo> {
    if let Some(q) = query {
        return resolve_model(models_dir, q).with_context(|| {
            format!(
                "Could not resolve model '{q}' in '{}'. Run `realscale list-models` to inspect available models.",
                models_dir.display()
            )
        });
    }

    let models = scan_models_dir(models_dir);
    let matching: Vec<ModelInfo> = models
        .into_iter()
        .filter(|m| match backend {
            BackendKind::NcnnVulkan => m.format == ModelFormat::Ncnn,
            BackendKind::Onnx => m.format == ModelFormat::Onnx,
        })
        .collect();

    if matching.is_empty() {
        bail!(
            "No compatible {} models found in '{}'. Place models in '{}' or pass --model <PATH>.",
            backend.display_name(),
            models_dir.display(),
            models_dir.display()
        );
    }

    Ok(matching.into_iter().next().expect("checked non-empty"))
}

fn print_models(models_dir: &Path) {
    let models = scan_models_dir(models_dir);
    println!("Models directory: {}", models_dir.display());
    if let Some(bin) = find_ncnn_binary(None) {
        println!("NCNN binary:      {}", bin.display());
    } else {
        println!("NCNN binary:      NOT FOUND (place realesrgan-ncnn-vulkan in ./bin/)");
    }
    println!(
        "ONNX support:     {}",
        if is_onnx_compiled() {
            "compiled (--features onnx)"
        } else {
            "disabled (rebuild with --features onnx)"
        }
    );
    println!();

    if models.is_empty() {
        println!("No models found.");
        return;
    }

    println!("{:<36} {:<8} {:<7} PATH", "NAME", "FORMAT", "SCALE",);
    println!("{}", "-".repeat(80));
    for m in models {
        println!(
            "{:<36} {:<8} {:<7} {}",
            m.name,
            m.format.label(),
            format!("{}x", m.inferred_scale),
            m.path.display()
        );
    }
}

fn build_output_path(
    input_file: &Path,
    input_root: &Path,
    is_batch: bool,
    output_arg: Option<&Path>,
    format: OutputFormat,
) -> PathBuf {
    let ext = format.extension();
    let stem = input_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");

    if !is_batch {
        if let Some(out) = output_arg {
            if out.is_dir() {
                return out.join(format!("{stem}_realscale.{ext}"));
            }
            return out.to_path_buf();
        }
        return input_file.with_file_name(format!("{stem}_realscale.{ext}"));
    }

    let out_dir = output_arg
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("output"));
    let rel = input_file
        .strip_prefix(input_root)
        .unwrap_or_else(|_| Path::new(input_file.file_name().unwrap_or_default()));
    let mut target = out_dir.join(rel);
    target.set_file_name(format!("{stem}_realscale.{ext}"));
    target
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(Commands::ListModels { models_dir }) = &cli.command {
        let resolved_dir = models_dir.clone().unwrap_or_else(default_models_dir);
        print_models(&resolved_dir);
        return Ok(());
    }

    let Some(input_path) = cli.input.as_deref() else {
        use clap::CommandFactory;
        Cli::command().print_help()?;
        println!();
        return Ok(());
    };

    let backend_kind: BackendKind = cli.backend.into();
    let files = collect_inputs(input_path, cli.recursive)?;
    if files.is_empty() {
        bail!("No supported images found at '{}'", input_path.display());
    }
    let is_batch = input_path.is_dir() || files.len() > 1;

    let models_dir = cli.models_dir.clone().unwrap_or_else(default_models_dir);
    let model = pick_model(&models_dir, cli.model.as_deref(), backend_kind)?;
    let out_format: OutputFormat = cli.format.into();

    let inference_cfg = InferenceConfig {
        backend: backend_kind,
        model_path: model.path.clone(),
        scale_override: cli.scale,
        tile_size: cli.tile,
        tile_overlap: cli.overlap,
        gpu_id: cli.gpu.clone(),
        tta: cli.tta,
        threads: cli.threads.clone(),
        ncnn_bin: cli.ncnn_bin.clone(),
        onnx_provider: cli.onnx_provider.into(),
    };

    let mut post_cfg = cli
        .preset
        .map(Into::into)
        .unwrap_or(PostProcessPreset::NaturalPhoto)
        .to_config(cli.outscale);
    if let Some(blend) = cli.blend {
        post_cfg.realism_blend = blend.clamp(0.0, 100.0);
    }
    if let Some(grain) = cli.grain {
        post_cfg.film_grain = grain.clamp(0.0, 10.0);
    }
    if let Some(sharpen) = cli.sharpen {
        post_cfg.unsharp_amount = sharpen.clamp(0.0, 100.0);
    }
    if let Some(filter) = cli.filter {
        post_cfg.classic_filter = filter.into();
    }

    let export_cfg = ExportConfig {
        format: out_format,
        jpeg_quality: cli.quality.clamp(1, 100),
        preserve_metadata: !cli.no_metadata,
    };

    if cli.dry_run {
        println!("Dry Run Summary:");
        println!("  Backend:   {}", backend_kind.display_name());
        println!(
            "  Model:     {} ({}, {}x)",
            model.name,
            model.format.label(),
            cli.scale.unwrap_or(model.inferred_scale)
        );
        println!(
            "  Outscale:  {}",
            post_cfg
                .outscale
                .map(|s| format!("{s}x"))
                .unwrap_or_else(|| "Native".to_string())
        );
        println!(
            "  Post:      {:.0}% AI blend, {:.1}% grain, {:.0}% sharpen ({})",
            post_cfg.realism_blend,
            post_cfg.film_grain,
            post_cfg.unsharp_amount,
            post_cfg.classic_filter.display_name()
        );
        println!("  Format:    {}", export_cfg.format.display_name());
        println!("  Files ({}):", files.len());
        for f in &files {
            let out_p =
                build_output_path(f, input_path, is_batch, cli.output.as_deref(), out_format);
            println!("    {} -> {}", f.display(), out_p.display());
        }
        return Ok(());
    }

    let backend = create_backend(backend_kind)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let total_start = Instant::now();

    println!(
        "RealScale | {} | Model: {} ({}x) | Blend: {:.0}% AI | Grain: {:.1}%",
        backend.name(),
        model.name,
        cli.scale.unwrap_or(model.inferred_scale),
        post_cfg.realism_blend,
        post_cfg.film_grain
    );

    let total = files.len();
    for (idx, file) in files.iter().enumerate() {
        let out_path =
            build_output_path(file, input_path, is_batch, cli.output.as_deref(), out_format);
        let pb = ProgressBar::new(100);
        pb.set_style(
            ProgressStyle::with_template(
                "[{pos:>3}%] {bar:28.cyan/blue} {msg}",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("=> "),
        );
        let file_label = file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        pb.set_message(format!("[{}/{}] {}", idx + 1, total, file_label));

        let pb_clone = pb.clone();
        let label_clone = file_label.clone();
        let cb: ProgressCallback = Arc::new(move |upd: ProgressUpdate| {
            let pct = (upd.fraction * 100.0).round().clamp(0.0, 100.0) as u64;
            pb_clone.set_position(pct);
            pb_clone.set_message(format!("{label_clone}: {}", upd.message));
        });

        let item_start = Instant::now();
        let (_orig, prepared) = prepare_upscale_from_file(
            file,
            backend.as_ref(),
            &model,
            &inference_cfg,
            &post_cfg,
            &cancel,
            Some(&cb),
        )?;

        let final_img = apply_post_process(&prepared, &post_cfg)?;
        save_image_with_metadata(
            &final_img,
            prepared.has_alpha,
            &prepared.metadata,
            &export_cfg,
            &out_path,
        )?;

        pb.finish_with_message(format!(
            "[{}/{}] {} ({}x{} -> {}x{}) in {:.2}s -> {}",
            idx + 1,
            total,
            file_label,
            prepared.original_dims.0,
            prepared.original_dims.1,
            prepared.target_dims.0,
            prepared.target_dims.1,
            item_start.elapsed().as_secs_f32(),
            out_path.display()
        ));
    }

    println!(
        "Completed {} image(s) in {:.2}s.",
        total,
        total_start.elapsed().as_secs_f32()
    );
    Ok(())
}
