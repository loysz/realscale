#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod prefs;
mod viewer;
mod worker;

use app::RealscaleApp;
use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("RealScale — Photography-Grade AI Upscaler")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([920.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "RealScale",
        options,
        Box::new(|cc| Ok(Box::new(RealscaleApp::new(cc)))),
    )
}
