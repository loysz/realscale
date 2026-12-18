use crate::prefs::{OutscaleMode, UserPrefs, load_prefs, save_prefs};
use crate::viewer::SplitViewerState;
use crate::worker::{BatchJob, InferenceCommand, PostCommand, WorkerBridge, WorkerEvent};
use eframe::egui::{self, Color32, ColorImage, CornerRadius, RichText, Stroke, TextureHandle, TextureOptions};
use image::ImageReader;
use realscale_core::{
    BackendKind, CancelToken, ExportConfig, InferenceConfig, ModelFormat, ModelInfo, OnnxProvider,
    OutputFormat, PostProcessConfig, PostProcessPreset, PreparedUpscale, ResizeFilter,
    find_ncnn_binary, is_onnx_compiled, scan_models_dir,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use walkdir::WalkDir;

#[derive(Debug, Clone, PartialEq)]
enum QueueStatus {
    Queued,
    Processing { fraction: f32, message: String },
    Done { elapsed_secs: f32, output_path: PathBuf },
    Failed(String),
    Cancelled,
}

struct QueueItem {
    id: u64,
    input_path: PathBuf,
    output_path: PathBuf,
    status: QueueStatus,
}

pub struct RealscaleApp {
    prefs: UserPrefs,
    prefs_dirty: bool,
    models: Vec<ModelInfo>,
    ncnn_bin_path: Option<PathBuf>,

    worker: WorkerBridge,
    is_running: bool,
    cancel_token: Option<CancelToken>,
    next_job_id: u64,
    queue: Vec<QueueItem>,

    viewer: SplitViewerState,
    before_tex: Option<TextureHandle>,
    after_tex: Option<TextureHandle>,
    current_prepared: Option<Arc<PreparedUpscale>>,
    current_input_path: Option<PathBuf>,
    preview_generation: u64,
    status_banner: String,
}

impl RealscaleApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        configure_darkroom_theme(&cc.egui_ctx);
        let prefs = load_prefs();
        let models = scan_models_dir(&prefs.models_dir);
        let ncnn_bin_path = find_ncnn_binary(None);
        let worker = WorkerBridge::spawn(cc.egui_ctx.clone());

        let mut app = Self {
            prefs,
            prefs_dirty: false,
            models,
            ncnn_bin_path,
            worker,
            is_running: false,
            cancel_token: None,
            next_job_id: 1,
            queue: Vec::new(),
            viewer: SplitViewerState::default(),
            before_tex: None,
            after_tex: None,
            current_prepared: None,
            current_input_path: None,
            preview_generation: 0,
            status_banner: "Ready — drop images or folders to begin".to_string(),
        };
        app.ensure_valid_model_selection();
        app
    }

    fn ensure_valid_model_selection(&mut self) {
        let compat = self.compatible_models();
        if let Some(last) = &self.prefs.last_model
            && compat.iter().any(|m| &m.name == last)
        {
            return;
        }
        let preferred = ["nomos8ksc", "nmkd", "lsdir"]
            .iter()
            .find_map(|kw| {
                compat
                    .iter()
                    .find(|m| m.name.to_ascii_lowercase().contains(kw))
                    .copied()
            })
            .or_else(|| compat.first().copied());

        if let Some(model) = preferred {
            self.prefs.last_model = Some(model.name.clone());
            self.prefs_dirty = true;
        } else {
            self.prefs.last_model = None;
        }
    }

    fn compatible_models(&self) -> Vec<&ModelInfo> {
        self.models
            .iter()
            .filter(|m| match self.prefs.backend {
                BackendKind::NcnnVulkan => m.format == ModelFormat::Ncnn,
                BackendKind::Onnx => m.format == ModelFormat::Onnx,
            })
            .collect()
    }

    fn rescan_environment(&mut self) {
        self.models = scan_models_dir(&self.prefs.models_dir);
        self.ncnn_bin_path = find_ncnn_binary(None);
        self.ensure_valid_model_selection();
    }

    fn post_process_config(&self) -> PostProcessConfig {
        let outscale = match self.prefs.outscale_mode {
            OutscaleMode::Native => None,
            OutscaleMode::Half2x => Some(2.0),
            OutscaleMode::Custom => Some(self.prefs.custom_outscale.clamp(0.25, 16.0)),
        };
        PostProcessConfig {
            outscale,
            classic_filter: self.prefs.classic_filter,
            realism_blend: self.prefs.realism_blend.clamp(0.0, 100.0),
            film_grain: self.prefs.film_grain.clamp(0.0, 10.0),
            grain_seed: 42,
            unsharp_amount: self.prefs.unsharp_amount.clamp(0.0, 100.0),
        }
    }

    fn export_config(&self) -> ExportConfig {
        ExportConfig {
            format: self.prefs.output_format,
            jpeg_quality: self.prefs.jpeg_quality.clamp(1, 100),
            preserve_metadata: self.prefs.preserve_metadata,
        }
    }

    fn trigger_live_reprocess(&mut self) {
        if let Some(prepared) = &self.current_prepared {
            self.preview_generation = self.preview_generation.wrapping_add(1);
            let _ = self.worker.post_tx.send(PostCommand::ReprocessPreview {
                prepared: Arc::clone(prepared),
                post_cfg: self.post_process_config(),
                generation: self.preview_generation,
            });
        }
    }

    fn enqueue_paths(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        let mut added = 0usize;
        let mut first_new: Option<PathBuf> = None;

        for p in paths {
            if p.is_dir() {
                for entry in WalkDir::new(&p)
                    .into_iter()
                    .filter_map(std::result::Result::ok)
                    .filter(|e| e.path().is_file() && is_supported_image(e.path()))
                {
                    let img_path = entry.path().to_path_buf();
                    if first_new.is_none() {
                        first_new = Some(img_path.clone());
                    }
                    self.push_queue_item(img_path);
                    added += 1;
                }
            } else if p.is_file() && is_supported_image(&p) {
                if first_new.is_none() {
                    first_new = Some(p.clone());
                }
                self.push_queue_item(p);
                added += 1;
            }
        }

        if added > 0 {
            self.status_banner = format!("Added {added} image(s) to queue");
            if let Some(first) = first_new
                && !self.is_running
            {
                self.load_before_preview(&first, ctx);
            }
        }
    }

    fn push_queue_item(&mut self, input_path: PathBuf) {
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("image");
        let ext = self.prefs.output_format.extension();
        let output_path = self.prefs.output_dir.join(format!("{stem}_realscale.{ext}"));
        let id = self.next_job_id;
        self.next_job_id += 1;
        self.queue.push(QueueItem {
            id,
            input_path,
            output_path,
            status: QueueStatus::Queued,
        });
    }

    fn load_before_preview(&mut self, path: &Path, ctx: &egui::Context) {
        if let Ok(reader) = ImageReader::open(path)
            && let Ok(reader) = reader.with_guessed_format()
            && let Ok(img) = reader.decode()
        {
            let rgba = img.to_rgba8();
            let dims = rgba.dimensions();
            self.before_tex = Some(load_rgba_texture(
                ctx,
                "before_preview",
                dims,
                rgba.as_raw(),
            ));
            self.after_tex = None;
            self.current_prepared = None;
            self.current_input_path = Some(path.to_path_buf());
            self.viewer.reset_fit();
        }
    }

    fn start_batch(&mut self) {
        let Some(model_name) = self.prefs.last_model.clone() else {
            self.status_banner = "Select a model before starting.".to_string();
            return;
        };

        // Collect pending items; if all queued items are already Done, re-run all of them
        // so the user can test a different model, outscale, or format without re-opening files.
        let rerun_all = self.queue.iter().all(|item| {
            !matches!(
                item.status,
                QueueStatus::Queued | QueueStatus::Cancelled | QueueStatus::Failed(_)
            )
        });

        let ext = self.prefs.output_format.extension();
        let mut jobs = Vec::new();
        for item in &mut self.queue {
            if rerun_all
                || matches!(
                    item.status,
                    QueueStatus::Queued | QueueStatus::Cancelled | QueueStatus::Failed(_)
                )
            {
                let stem = item
                    .input_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image");
                item.output_path = self.prefs.output_dir.join(format!("{stem}_realscale.{ext}"));
                item.status = QueueStatus::Queued;
                jobs.push(BatchJob {
                    id: item.id,
                    input_path: item.input_path.clone(),
                    output_path: item.output_path.clone(),
                });
            }
        }

        if jobs.is_empty() {
            self.status_banner = "No queued images to process.".to_string();
            return;
        }

        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel_token = Some(Arc::clone(&cancel));
        self.is_running = true;
        self.status_banner = format!("Processing {} image(s)...", jobs.len());

        let inference_cfg = InferenceConfig {
            backend: self.prefs.backend,
            model_path: PathBuf::new(),
            scale_override: self.prefs.scale_override,
            tile_size: self.prefs.tile_size,
            tile_overlap: self.prefs.tile_overlap,
            gpu_id: if self.prefs.gpu_id.trim().is_empty() {
                None
            } else {
                Some(self.prefs.gpu_id.trim().to_string())
            },
            tta: self.prefs.tta,
            threads: None,
            ncnn_bin: self.ncnn_bin_path.clone(),
            onnx_provider: self.prefs.onnx_provider,
        };

        let _ = self.worker.inference_tx.send(InferenceCommand::RunBatch {
            jobs,
            models_dir: self.prefs.models_dir.clone(),
            model_query: model_name,
            inference_cfg,
            post_cfg: self.post_process_config(),
            export_cfg: self.export_config(),
            cancel,
        });
    }

    fn cancel_batch(&mut self) {
        if let Some(token) = &self.cancel_token {
            token.store(true, Ordering::Relaxed);
            self.status_banner = "Cancelling active job...".to_string();
        }
    }

    fn poll_worker_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.worker.events_rx.try_recv() {
            match ev {
                WorkerEvent::JobStarted {
                    id,
                    before_dims,
                    before_rgba,
                } => {
                    if let Some(item) = self.queue.iter_mut().find(|q| q.id == id) {
                        item.status = QueueStatus::Processing {
                            fraction: 0.02,
                            message: "Starting...".to_string(),
                        };
                        self.current_input_path = Some(item.input_path.clone());
                    }
                    if let (Some(dims), Some(rgba)) = (before_dims, before_rgba) {
                        self.before_tex =
                            Some(load_rgba_texture(ctx, "before_preview", dims, &rgba));
                        self.after_tex = None;
                        self.current_prepared = None;
                    }
                }
                WorkerEvent::JobProgress {
                    id,
                    fraction,
                    message,
                } => {
                    if let Some(item) = self.queue.iter_mut().find(|q| q.id == id) {
                        item.status = QueueStatus::Processing {
                            fraction,
                            message: message.clone(),
                        };
                    }
                    self.status_banner = message;
                }
                WorkerEvent::JobCompleted {
                    id,
                    prepared,
                    after_dims,
                    after_rgba,
                    elapsed_secs,
                    output_path,
                } => {
                    if let Some(item) = self.queue.iter_mut().find(|q| q.id == id) {
                        item.status = QueueStatus::Done {
                            elapsed_secs,
                            output_path: output_path.clone(),
                        };
                    }
                    self.current_prepared = Some(prepared);
                    self.after_tex = Some(load_rgba_texture(
                        ctx,
                        "after_preview",
                        after_dims,
                        &after_rgba,
                    ));
                    self.status_banner = format!(
                        "Completed in {:.2}s -> {}",
                        elapsed_secs,
                        output_path.display()
                    );
                }
                WorkerEvent::JobFailed { id, error } => {
                    if let Some(item) = self.queue.iter_mut().find(|q| q.id == id) {
                        item.status = QueueStatus::Failed(error.clone());
                    }
                    self.status_banner = format!("Error: {error}");
                }
                WorkerEvent::JobCancelled { id } => {
                    if let Some(item) = self.queue.iter_mut().find(|q| q.id == id) {
                        item.status = QueueStatus::Cancelled;
                    }
                    self.status_banner = "Cancelled".to_string();
                }
                WorkerEvent::BatchFinished => {
                    self.is_running = false;
                    self.cancel_token = None;
                }
                WorkerEvent::PreviewReady {
                    generation,
                    dims,
                    rgba,
                } => {
                    if generation >= self.preview_generation {
                        self.after_tex =
                            Some(load_rgba_texture(ctx, "after_preview", dims, &rgba));
                    }
                }
                WorkerEvent::SaveCompleted { output_path } => {
                    self.status_banner = format!("Saved updated output -> {}", output_path.display());
                }
                WorkerEvent::SaveFailed { error } => {
                    self.status_banner = format!("Save failed: {error}");
                }
            }
        }
    }

    fn draw_setup_banner(&mut self, ui: &mut egui::Ui) {
        let missing_bin =
            self.prefs.backend == BackendKind::NcnnVulkan && self.ncnn_bin_path.is_none();
        let compat_empty = self.compatible_models().is_empty();

        if !missing_bin && !compat_empty {
            return;
        }

        egui::Frame::new()
            .fill(Color32::from_rgb(44, 34, 24))
            .stroke(Stroke::new(1.0, Color32::from_rgb(175, 120, 48)))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(10.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Setup Required:")
                            .strong()
                            .color(Color32::from_rgb(255, 204, 128)),
                    );
                    if missing_bin {
                        ui.label("Place `realesrgan-ncnn-vulkan.exe` in `./bin/` (or run `scripts/setup-ncnn.ps1`).");
                        ui.hyperlink_to(
                            "Download Binary",
                            "https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases",
                        );
                    }
                    if compat_empty {
                        ui.label(format!(
                            "Place `.param`/`.bin` (or `.onnx`) models in `{}`.",
                            self.prefs.models_dir.display()
                        ));
                        ui.hyperlink_to("Browse OpenModelDB", "https://openmodeldb.info/");
                    }
                    if ui.button("Rescan").clicked() {
                        self.rescan_environment();
                    }
                });
            });
    }
}

impl eframe::App for RealscaleApp {
    fn on_exit(&mut self) {
        save_prefs(&self.prefs);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker_events(&ctx);

        // Handle drag-and-drop files/folders.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if !dropped.is_empty() {
            self.enqueue_paths(dropped, &ctx);
        }

        // Top toolbar.
        egui::Panel::top("top_toolbar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("REALSCALE")
                        .strong()
                        .size(15.0)
                        .color(Color32::from_rgb(230, 236, 245)),
                );
                ui.separator();

                if ui.button("Open Image(s)").clicked()
                    && let Some(files) = rfd::FileDialog::new()
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"])
                        .pick_files()
                {
                    self.enqueue_paths(files, &ctx);
                }

                if ui.button("Open Folder").clicked()
                    && let Some(folder) = rfd::FileDialog::new().pick_folder()
                {
                    self.enqueue_paths(vec![folder], &ctx);
                }

                ui.separator();
                if ui.button("Fit").clicked() {
                    self.viewer.reset_fit();
                }
                if ui.button("100%").clicked() {
                    self.viewer.set_pixel_zoom(1.0);
                }
                if ui.button("200%").clicked() {
                    self.viewer.set_pixel_zoom(2.0);
                }
                if ui.button("400%").clicked() {
                    self.viewer.set_pixel_zoom(4.0);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new("Hold [Space] = Original")
                            .small()
                            .color(Color32::from_rgb(140, 148, 162)),
                    );
                });
            });
            ui.add_space(2.0);
        });

        // Left sidebar controls.
        egui::Panel::left("sidebar_controls")
            .resizable(true)
            .default_size(310.0)
            .min_size(270.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(6.0);
                    ui.heading("Model & Backend");
                    ui.separator();

                    ui.horizontal(|ui| {
                        ui.label("Backend:");
                        if is_onnx_compiled() {
                            let prev = self.prefs.backend;
                            egui::ComboBox::from_id_salt("backend_combo")
                                .selected_text(match self.prefs.backend {
                                    BackendKind::NcnnVulkan => "NCNN Vulkan",
                                    BackendKind::Onnx => "ONNX Runtime",
                                })
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.prefs.backend,
                                        BackendKind::NcnnVulkan,
                                        "NCNN Vulkan",
                                    );
                                    ui.selectable_value(
                                        &mut self.prefs.backend,
                                        BackendKind::Onnx,
                                        "ONNX Runtime",
                                    );
                                });
                            if self.prefs.backend != prev {
                                self.ensure_valid_model_selection();
                                self.prefs_dirty = true;
                            }
                        } else {
                            if self.prefs.backend != BackendKind::NcnnVulkan {
                                self.prefs.backend = BackendKind::NcnnVulkan;
                                self.ensure_valid_model_selection();
                                self.prefs_dirty = true;
                            }
                            ui.label(
                                RichText::new("NCNN Vulkan (GPU — Ready)")
                                    .color(Color32::from_rgb(130, 210, 155)),
                            );
                        }
                    });

                    if self.prefs.backend == BackendKind::Onnx {
                        ui.horizontal(|ui| {
                            ui.label("EP:");
                            egui::ComboBox::from_id_salt("onnx_ep_combo")
                                .selected_text(self.prefs.onnx_provider.display_name())
                                .show_ui(ui, |ui| {
                                    for ep in [
                                        OnnxProvider::Auto,
                                        OnnxProvider::Cuda,
                                        OnnxProvider::DirectMl,
                                        OnnxProvider::Cpu,
                                    ] {
                                        if ui
                                            .selectable_value(
                                                &mut self.prefs.onnx_provider,
                                                ep,
                                                ep.display_name(),
                                            )
                                            .changed()
                                        {
                                            self.prefs_dirty = true;
                                        }
                                    }
                                });
                        });
                    }

                    // Model picker + folder.
                    let compat: Vec<ModelInfo> =
                        self.compatible_models().into_iter().cloned().collect();
                    let selected_label = self
                        .prefs
                        .last_model
                        .clone()
                        .unwrap_or_else(|| "(none found)".to_string());
                    let mut rescan_clicked = false;

                    ui.horizontal(|ui| {
                        ui.label("Model:");
                        egui::ComboBox::from_id_salt("model_combo")
                            .selected_text(&selected_label)
                            .width(170.0)
                            .show_ui(ui, |ui| {
                                for m in &compat {
                                    let label = format!("{} ({}x)", m.name, m.inferred_scale);
                                    if ui
                                        .selectable_value(
                                            &mut self.prefs.last_model,
                                            Some(m.name.clone()),
                                            label,
                                        )
                                        .changed()
                                    {
                                        self.prefs_dirty = true;
                                    }
                                }
                            });
                        if ui.button("↻").on_hover_text("Rescan models folder").clicked() {
                            rescan_clicked = true;
                        }
                    });
                    if rescan_clicked {
                        self.rescan_environment();
                    }

                    ui.horizontal(|ui| {
                        ui.label("Models dir:");
                        ui.label(
                            RichText::new(self.prefs.models_dir.display().to_string())
                                .small()
                                .monospace(),
                        );
                        if ui.button("...").clicked()
                            && let Some(dir) = rfd::FileDialog::new().pick_folder()
                        {
                            self.prefs.models_dir = dir;
                            self.prefs_dirty = true;
                            self.rescan_environment();
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Outscale:");
                        let prev = self.prefs.outscale_mode;
                        egui::ComboBox::from_id_salt("outscale_combo")
                            .selected_text(match self.prefs.outscale_mode {
                                OutscaleMode::Native => "Native (Model)",
                                OutscaleMode::Half2x => "Downscale to 2x",
                                OutscaleMode::Custom => "Custom",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.prefs.outscale_mode,
                                    OutscaleMode::Native,
                                    "Native (Model)",
                                );
                                ui.selectable_value(
                                    &mut self.prefs.outscale_mode,
                                    OutscaleMode::Half2x,
                                    "Downscale to 2x",
                                );
                                ui.selectable_value(
                                    &mut self.prefs.outscale_mode,
                                    OutscaleMode::Custom,
                                    "Custom",
                                );
                            });
                        if self.prefs.outscale_mode != prev {
                            self.prefs_dirty = true;
                        }
                    });

                    if self.prefs.outscale_mode == OutscaleMode::Custom {
                        ui.horizontal(|ui| {
                            ui.label("Custom scale:");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut self.prefs.custom_outscale)
                                        .speed(0.05)
                                        .range(0.5..=8.0)
                                        .suffix("x"),
                                )
                                .changed()
                            {
                                self.prefs_dirty = true;
                            }
                        });
                    }

                    ui.horizontal(|ui| {
                        ui.label("Tile size:");
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.prefs.tile_size)
                                    .speed(16)
                                    .range(0..=1024)
                                    .suffix(" px"),
                            )
                            .on_hover_text("0 = auto for NCNN, 256 default for ONNX")
                            .changed()
                        {
                            self.prefs_dirty = true;
                        }
                        if self.prefs.backend == BackendKind::NcnnVulkan
                            && ui.checkbox(&mut self.prefs.tta, "TTA").changed()
                        {
                            self.prefs_dirty = true;
                        }
                    });

                    ui.add_space(10.0);
                    ui.heading("Anti-AI Slop Pipeline");
                    ui.label(
                        RichText::new("Live preview — sliders update instantly without re-running AI")
                            .small()
                            .color(Color32::from_rgb(145, 155, 170)),
                    );
                    ui.separator();

                    let mut live_dirty = false;

                    ui.label("Quick Presets:");
                    egui::Grid::new("preset_grid")
                        .num_columns(2)
                        .spacing([6.0, 6.0])
                        .show(ui, |ui| {
                            for (idx, preset) in PostProcessPreset::ALL.iter().enumerate() {
                                let is_active = preset.matches(
                                    self.prefs.realism_blend,
                                    self.prefs.film_grain,
                                    self.prefs.unsharp_amount,
                                    self.prefs.classic_filter,
                                );
                                let mut btn = egui::Button::new(preset.label())
                                    .min_size(egui::vec2(126.0, 26.0));
                                if is_active {
                                    btn = btn.fill(Color32::from_rgb(56, 112, 204));
                                }
                                if ui
                                    .add(btn)
                                    .on_hover_text(preset.description())
                                    .clicked()
                                {
                                    let cfg = preset.to_config(None);
                                    self.prefs.realism_blend = cfg.realism_blend;
                                    self.prefs.film_grain = cfg.film_grain;
                                    self.prefs.unsharp_amount = cfg.unsharp_amount;
                                    self.prefs.classic_filter = cfg.classic_filter;
                                    live_dirty = true;
                                    self.prefs_dirty = true;
                                    self.status_banner =
                                        format!("Applied preset: {}", preset.label());
                                }
                                if idx % 2 == 1 {
                                    ui.end_row();
                                }
                            }
                        });
                    ui.add_space(6.0);

                    ui.label("Realism Blend (0% Lanczos3 <-> 100% AI)");
                    if ui
                        .add(
                            egui::Slider::new(&mut self.prefs.realism_blend, 0.0..=100.0)
                                .suffix("%")
                                .fixed_decimals(0),
                        )
                        .changed()
                    {
                        live_dirty = true;
                        self.prefs_dirty = true;
                    }

                    ui.label("Subtle Monochrome Film Grain");
                    if ui
                        .add(
                            egui::Slider::new(&mut self.prefs.film_grain, 0.0..=10.0)
                                .suffix("%")
                                .fixed_decimals(1),
                        )
                        .changed()
                    {
                        live_dirty = true;
                        self.prefs_dirty = true;
                    }

                    ui.label("Micro-Contrast (Unsharp Mask)");
                    if ui
                        .add(
                            egui::Slider::new(&mut self.prefs.unsharp_amount, 0.0..=100.0)
                                .suffix("%")
                                .fixed_decimals(0),
                        )
                        .changed()
                    {
                        live_dirty = true;
                        self.prefs_dirty = true;
                    }

                    ui.horizontal(|ui| {
                        ui.label("Classic Filter:");
                        egui::ComboBox::from_id_salt("filter_combo")
                            .selected_text(self.prefs.classic_filter.display_name())
                            .show_ui(ui, |ui| {
                                for f in [ResizeFilter::Lanczos3, ResizeFilter::Mitchell] {
                                    if ui
                                        .selectable_value(
                                            &mut self.prefs.classic_filter,
                                            f,
                                            f.display_name(),
                                        )
                                        .changed()
                                    {
                                        self.prefs_dirty = true;
                                    }
                                }
                            });
                    });

                    if live_dirty {
                        self.trigger_live_reprocess();
                    }

                    ui.add_space(10.0);
                    ui.heading("Export & Metadata");
                    ui.separator();

                    ui.horizontal(|ui| {
                        ui.label("Format:");
                        egui::ComboBox::from_id_salt("fmt_combo")
                            .selected_text(self.prefs.output_format.display_name())
                            .show_ui(ui, |ui| {
                                for fmt in [
                                    OutputFormat::Png,
                                    OutputFormat::Jpeg,
                                    OutputFormat::Webp,
                                    OutputFormat::Tiff16,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut self.prefs.output_format,
                                            fmt,
                                            fmt.display_name(),
                                        )
                                        .changed()
                                    {
                                        self.prefs_dirty = true;
                                    }
                                }
                            });
                    });

                    if self.prefs.output_format == OutputFormat::Jpeg {
                        ui.horizontal(|ui| {
                            ui.label("JPEG Quality:");
                            if ui
                                .add(egui::Slider::new(&mut self.prefs.jpeg_quality, 50..=100))
                                .changed()
                            {
                                self.prefs_dirty = true;
                            }
                        });
                    }

                    if ui
                        .checkbox(
                            &mut self.prefs.preserve_metadata,
                            "Preserve ICC & EXIF Metadata",
                        )
                        .changed()
                    {
                        self.prefs_dirty = true;
                    }

                    ui.horizontal(|ui| {
                        ui.label("Output dir:");
                        ui.label(
                            RichText::new(self.prefs.output_dir.display().to_string())
                                .small()
                                .monospace(),
                        );
                        if ui.button("...").clicked()
                            && let Some(dir) = rfd::FileDialog::new().pick_folder()
                        {
                            self.prefs.output_dir = dir;
                            self.prefs_dirty = true;
                        }
                        if ui
                            .button("Open")
                            .on_hover_text("Open output folder in File Explorer")
                            .clicked()
                        {
                            open_folder_in_explorer(&self.prefs.output_dir);
                        }
                    });

                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        let has_pending = self.queue.iter().any(|item| {
                            !matches!(
                                item.status,
                                QueueStatus::Done { .. } | QueueStatus::Processing { .. }
                            )
                        });
                        let primary_label = if !self.queue.is_empty() && !has_pending {
                            "Re-run Upscale"
                        } else {
                            "Upscale Queue"
                        };
                        let start_enabled = !self.is_running
                            && !self.queue.is_empty()
                            && self.prefs.last_model.is_some();
                        if ui
                            .add_enabled(
                                start_enabled,
                                egui::Button::new(RichText::new(primary_label).strong())
                                    .min_size(egui::vec2(140.0, 32.0)),
                            )
                            .clicked()
                        {
                            self.start_batch();
                        }

                        if self.is_running
                            && ui
                                .add(
                                    egui::Button::new("Cancel")
                                        .fill(Color32::from_rgb(135, 45, 45))
                                        .min_size(egui::vec2(80.0, 32.0)),
                                )
                                .clicked()
                        {
                            self.cancel_batch();
                        }
                    });

                    if let Some(prepared) = &self.current_prepared {
                        ui.add_space(6.0);
                        let default_name = self
                            .current_input_path
                            .as_ref()
                            .and_then(|p| p.file_stem())
                            .and_then(|s| s.to_str())
                            .map(|s| {
                                format!(
                                    "{s}_realscale.{}",
                                    self.prefs.output_format.extension()
                                )
                            })
                            .unwrap_or_else(|| {
                                format!("upscaled.{}", self.prefs.output_format.extension())
                            });

                        ui.horizontal(|ui| {
                            if ui
                                .button("Save Output")
                                .on_hover_text("Save current live Blend/Grain result directly to Output dir without re-running AI")
                                .clicked()
                            {
                                let _ = fs::create_dir_all(&self.prefs.output_dir);
                                let out_path = self.prefs.output_dir.join(&default_name);
                                let _ = self.worker.post_tx.send(PostCommand::SaveCurrent {
                                    prepared: Arc::clone(prepared),
                                    post_cfg: self.post_process_config(),
                                    export_cfg: self.export_config(),
                                    output_path: out_path,
                                });
                            }

                            if ui
                                .button("Save As...")
                                .on_hover_text(
                                    "Choose custom filename/folder for current Realism Blend + Grain result",
                                )
                                .clicked()
                                && let Some(path) = rfd::FileDialog::new()
                                    .set_directory(&self.prefs.output_dir)
                                    .set_file_name(&default_name)
                                    .save_file()
                            {
                                let _ = self.worker.post_tx.send(PostCommand::SaveCurrent {
                                    prepared: Arc::clone(prepared),
                                    post_cfg: self.post_process_config(),
                                    export_cfg: self.export_config(),
                                    output_path: path,
                                });
                            }
                        });
                    }
                });
            });

        // Bottom batch queue panel.
        egui::Panel::bottom("batch_queue_panel")
            .resizable(true)
            .default_size(135.0)
            .show(ui, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Batch Queue").strong());
                    ui.separator();
                    ui.label(
                        RichText::new(&self.status_banner)
                            .small()
                            .color(Color32::from_rgb(175, 182, 195)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !self.is_running
                            && !self.queue.is_empty()
                            && ui.button("Clear Queue").clicked()
                        {
                            self.queue.clear();
                        }
                    });
                });
                ui.separator();

                egui::ScrollArea::vertical().show(ui, |ui| {
                    for item in &self.queue {
                        let name = item
                            .input_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("image");
                        ui.horizontal(|ui| {
                            ui.label(name);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| match &item.status {
                                    QueueStatus::Queued => {
                                        ui.label(
                                            RichText::new("Queued")
                                                .color(Color32::from_rgb(155, 160, 170)),
                                        );
                                    }
                                    QueueStatus::Processing { fraction, message } => {
                                        ui.add(
                                            egui::ProgressBar::new(*fraction)
                                                .desired_width(180.0)
                                                .text(message),
                                        );
                                    }
                                    QueueStatus::Done { elapsed_secs, .. } => {
                                        ui.label(
                                            RichText::new(format!("Done ({elapsed_secs:.2}s)"))
                                                .color(Color32::from_rgb(115, 210, 140)),
                                        );
                                    }
                                    QueueStatus::Failed(err) => {
                                        ui.label(
                                            RichText::new(format!("Failed: {err}"))
                                                .color(Color32::from_rgb(235, 110, 110)),
                                        );
                                    }
                                    QueueStatus::Cancelled => {
                                        ui.label(
                                            RichText::new("Cancelled")
                                                .color(Color32::from_rgb(230, 180, 95)),
                                        );
                                    }
                                },
                            );
                        });
                    }
                });
            });

        // Central split viewer + setup banner.
        egui::CentralPanel::default().show(ui, |ui| {
            self.draw_setup_banner(ui);

            let hold_space =
                !ctx.egui_wants_keyboard_input() && ctx.input(|i| i.key_down(egui::Key::Space));
            let orig_dims = self.current_prepared.as_ref().map(|p| p.original_dims);
            let target_dims = self.current_prepared.as_ref().map(|p| p.target_dims);
            let after_label = format!(
                "AFTER ({:.0}% AI • {:.1}% Grain)",
                self.prefs.realism_blend, self.prefs.film_grain
            );

            self.viewer.show(
                ui,
                self.before_tex.as_ref(),
                self.after_tex.as_ref(),
                orig_dims,
                target_dims,
                hold_space,
                &after_label,
            );

            // Drag-hover overlay.
            let hovering_files = ctx.input(|i| !i.raw.hovered_files.is_empty());
            if hovering_files {
                let rect = ui.max_rect();
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(30, 75, 150, 75));
                painter.rect_stroke(
                    rect.shrink(8.0),
                    CornerRadius::same(10),
                    Stroke::new(2.0, Color32::from_rgb(95, 165, 255)),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Drop image(s) or folder to add to RealScale queue",
                    egui::FontId::proportional(18.0),
                    Color32::WHITE,
                );
            }
        });

        if self.prefs_dirty {
            save_prefs(&self.prefs);
            self.prefs_dirty = false;
        }
    }
}

fn load_rgba_texture(
    ctx: &egui::Context,
    name: &str,
    dims: (u32, u32),
    rgba: &[u8],
) -> TextureHandle {
    let img = ColorImage::from_rgba_unmultiplied([dims.0 as usize, dims.1 as usize], rgba);
    ctx.load_texture(name, img, TextureOptions::LINEAR)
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

fn open_folder_in_explorer(dir: &Path) {
    let _ = fs::create_dir_all(dir);
    #[cfg(target_os = "windows")]
    let _ = Command::new("explorer").arg(dir).spawn();
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(dir).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = Command::new("xdg-open").arg(dir).spawn();
}

fn configure_darkroom_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(24, 26, 31);
    visuals.window_fill = Color32::from_rgb(28, 30, 36);
    visuals.extreme_bg_color = Color32::from_rgb(15, 16, 20);
    visuals.faint_bg_color = Color32::from_rgb(33, 36, 43);
    visuals.selection.bg_fill = Color32::from_rgb(66, 128, 224);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(30, 33, 39);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(40, 44, 52);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(52, 58, 69);
    visuals.widgets.active.bg_fill = Color32::from_rgb(66, 128, 224);
    ctx.set_visuals(visuals);
}
