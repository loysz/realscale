use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui;
use image::ImageReader;
use realscale_core::{
    CancelToken, ExportConfig, InferenceConfig, PostProcessConfig, PreparedUpscale,
    ProgressCallback, ProgressUpdate, RealscaleError, apply_post_process, create_backend,
    prepare_upscale_from_file, resolve_model, save_image_with_metadata,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BatchJob {
    pub id: u64,
    pub input_path: PathBuf,
    pub output_path: PathBuf,
}

pub enum InferenceCommand {
    RunBatch {
        jobs: Vec<BatchJob>,
        models_dir: PathBuf,
        model_query: String,
        inference_cfg: InferenceConfig,
        post_cfg: PostProcessConfig,
        export_cfg: ExportConfig,
        cancel: CancelToken,
    },
}

pub enum PostCommand {
    ReprocessPreview {
        prepared: Arc<PreparedUpscale>,
        post_cfg: PostProcessConfig,
        generation: u64,
    },
    SaveCurrent {
        prepared: Arc<PreparedUpscale>,
        post_cfg: PostProcessConfig,
        export_cfg: ExportConfig,
        output_path: PathBuf,
    },
}

pub enum WorkerEvent {
    JobStarted {
        id: u64,
        before_dims: Option<(u32, u32)>,
        before_rgba: Option<Vec<u8>>,
    },
    JobProgress {
        id: u64,
        fraction: f32,
        message: String,
    },
    JobCompleted {
        id: u64,
        prepared: Arc<PreparedUpscale>,
        after_dims: (u32, u32),
        after_rgba: Vec<u8>,
        elapsed_secs: f32,
        output_path: PathBuf,
    },
    JobFailed {
        id: u64,
        error: String,
    },
    JobCancelled {
        id: u64,
    },
    BatchFinished,
    PreviewReady {
        generation: u64,
        dims: (u32, u32),
        rgba: Vec<u8>,
    },
    SaveCompleted {
        output_path: PathBuf,
    },
    SaveFailed {
        error: String,
    },
}

pub struct WorkerBridge {
    pub inference_tx: Sender<InferenceCommand>,
    pub post_tx: Sender<PostCommand>,
    pub events_rx: Receiver<WorkerEvent>,
}

impl WorkerBridge {
    pub fn spawn(ctx: egui::Context) -> Self {
        let (inference_tx, inference_rx) = unbounded::<InferenceCommand>();
        let (post_tx, post_rx) = unbounded::<PostCommand>();
        let (events_tx, events_rx) = unbounded::<WorkerEvent>();

        let inf_events = events_tx.clone();
        let inf_ctx = ctx.clone();
        thread::Builder::new()
            .name("realscale-inference".to_string())
            .spawn(move || run_inference_loop(inference_rx, inf_events, inf_ctx))
            .expect("spawn inference worker thread");

        thread::Builder::new()
            .name("realscale-post".to_string())
            .spawn(move || run_post_loop(post_rx, events_tx, ctx))
            .expect("spawn post-processing worker thread");

        Self {
            inference_tx,
            post_tx,
            events_rx,
        }
    }
}

fn send_event(tx: &Sender<WorkerEvent>, ctx: &egui::Context, event: WorkerEvent) {
    let _ = tx.send(event);
    ctx.request_repaint();
}

fn run_inference_loop(
    rx: Receiver<InferenceCommand>,
    tx: Sender<WorkerEvent>,
    ctx: egui::Context,
) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            InferenceCommand::RunBatch {
                jobs,
                models_dir,
                model_query,
                inference_cfg,
                post_cfg,
                export_cfg,
                cancel,
            } => {
                let model = match resolve_model(&models_dir, &model_query) {
                    Ok(m) => m,
                    Err(err) => {
                        for job in jobs {
                            send_event(
                                &tx,
                                &ctx,
                                WorkerEvent::JobFailed {
                                    id: job.id,
                                    error: err.to_string(),
                                },
                            );
                        }
                        send_event(&tx, &ctx, WorkerEvent::BatchFinished);
                        continue;
                    }
                };

                let backend = match create_backend(inference_cfg.backend) {
                    Ok(b) => b,
                    Err(err) => {
                        for job in jobs {
                            send_event(
                                &tx,
                                &ctx,
                                WorkerEvent::JobFailed {
                                    id: job.id,
                                    error: err.to_string(),
                                },
                            );
                        }
                        send_event(&tx, &ctx, WorkerEvent::BatchFinished);
                        continue;
                    }
                };

                for job in jobs {
                    if cancel.load(Ordering::Relaxed) {
                        send_event(&tx, &ctx, WorkerEvent::JobCancelled { id: job.id });
                        continue;
                    }

                    // Decode preview of source image quickly so UI shows Before immediately.
                    let before_preview = ImageReader::open(&job.input_path)
                        .ok()
                        .and_then(|r| r.with_guessed_format().ok())
                        .and_then(|r| r.decode().ok())
                        .map(|img| {
                            let rgba = img.to_rgba8();
                            (rgba.dimensions(), rgba.into_raw())
                        });

                    send_event(
                        &tx,
                        &ctx,
                        WorkerEvent::JobStarted {
                            id: job.id,
                            before_dims: before_preview.as_ref().map(|(d, _)| *d),
                            before_rgba: before_preview.map(|(_, b)| b),
                        },
                    );

                    let start = Instant::now();
                    let tx_prog = tx.clone();
                    let ctx_prog = ctx.clone();
                    let job_id = job.id;
                    let cb: ProgressCallback = Arc::new(move |upd: ProgressUpdate| {
                        send_event(
                            &tx_prog,
                            &ctx_prog,
                            WorkerEvent::JobProgress {
                                id: job_id,
                                fraction: upd.fraction,
                                message: upd.message,
                            },
                        );
                    });

                    match prepare_upscale_from_file(
                        &job.input_path,
                        backend.as_ref(),
                        &model,
                        &inference_cfg,
                        &post_cfg,
                        &cancel,
                        Some(&cb),
                    ) {
                        Ok((_orig, prepared)) => {
                            let prepared_arc = Arc::new(prepared);
                            match apply_post_process(&prepared_arc, &post_cfg) {
                                Ok(final_img) => {
                                    if let Err(err) = save_image_with_metadata(
                                        &final_img,
                                        prepared_arc.has_alpha,
                                        &prepared_arc.metadata,
                                        &export_cfg,
                                        &job.output_path,
                                    ) {
                                        send_event(
                                            &tx,
                                            &ctx,
                                            WorkerEvent::JobFailed {
                                                id: job.id,
                                                error: err.to_string(),
                                            },
                                        );
                                        continue;
                                    }

                                    let after_dims = final_img.dimensions();
                                    let after_rgba = final_img.into_raw();
                                    send_event(
                                        &tx,
                                        &ctx,
                                        WorkerEvent::JobCompleted {
                                            id: job.id,
                                            prepared: prepared_arc,
                                            after_dims,
                                            after_rgba,
                                            elapsed_secs: start.elapsed().as_secs_f32(),
                                            output_path: job.output_path,
                                        },
                                    );
                                }
                                Err(err) => send_event(
                                    &tx,
                                    &ctx,
                                    WorkerEvent::JobFailed {
                                        id: job.id,
                                        error: err.to_string(),
                                    },
                                ),
                            }
                        }
                        Err(RealscaleError::Cancelled) => {
                            send_event(&tx, &ctx, WorkerEvent::JobCancelled { id: job.id });
                        }
                        Err(err) => {
                            send_event(
                                &tx,
                                &ctx,
                                WorkerEvent::JobFailed {
                                    id: job.id,
                                    error: err.to_string(),
                                },
                            );
                        }
                    }
                }

                send_event(&tx, &ctx, WorkerEvent::BatchFinished);
            }
        }
    }
}

fn run_post_loop(rx: Receiver<PostCommand>, tx: Sender<WorkerEvent>, ctx: egui::Context) {
    while let Ok(mut cmd) = rx.recv() {
        // Coalesce queued ReprocessPreview commands so rapid slider drags only compute the latest frame.
        while let Ok(next_cmd) = rx.try_recv() {
            match (&cmd, &next_cmd) {
                (PostCommand::ReprocessPreview { .. }, PostCommand::ReprocessPreview { .. }) => {
                    cmd = next_cmd;
                }
                _ => {
                    execute_post_cmd(cmd, &tx, &ctx);
                    cmd = next_cmd;
                }
            }
        }
        execute_post_cmd(cmd, &tx, &ctx);
    }
}

fn execute_post_cmd(cmd: PostCommand, tx: &Sender<WorkerEvent>, ctx: &egui::Context) {
    match cmd {
        PostCommand::ReprocessPreview {
            prepared,
            post_cfg,
            generation,
        } => {
            if let Ok(img) = apply_post_process(&prepared, &post_cfg) {
                let dims = img.dimensions();
                send_event(
                    tx,
                    ctx,
                    WorkerEvent::PreviewReady {
                        generation,
                        dims,
                        rgba: img.into_raw(),
                    },
                );
            }
        }
        PostCommand::SaveCurrent {
            prepared,
            post_cfg,
            export_cfg,
            output_path,
        } => match apply_post_process(&prepared, &post_cfg).and_then(|img| {
            save_image_with_metadata(
                &img,
                prepared.has_alpha,
                &prepared.metadata,
                &export_cfg,
                &output_path,
            )
        }) {
            Ok(()) => send_event(tx, ctx, WorkerEvent::SaveCompleted { output_path }),
            Err(err) => send_event(
                tx,
                ctx,
                WorkerEvent::SaveFailed {
                    error: err.to_string(),
                },
            ),
        },
    }
}
