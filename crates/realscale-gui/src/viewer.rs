use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Sense, Stroke, TextureHandle, Vec2};

/// Interactive split-screen Before/After image viewer with synchronized pan & zoom.
pub struct SplitViewerState {
    /// Zoom factor relative to target image pixels (`1.0` = 100%, `2.0` = 200%, `4.0` = 400%).
    pub zoom: f32,
    /// Pan offset in screen points from viewport center.
    pub pan: Vec2,
    /// Divider position across the viewport (`0.0..=1.0`).
    pub split_ratio: f32,
    /// When `true`, automatically fits the image to the viewport.
    pub fit_mode: bool,
    dragging_divider: bool,
}

impl Default for SplitViewerState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan: Vec2::ZERO,
            split_ratio: 0.5,
            fit_mode: true,
            dragging_divider: false,
        }
    }
}

impl SplitViewerState {
    pub fn reset_fit(&mut self) {
        self.fit_mode = true;
        self.pan = Vec2::ZERO;
    }

    pub fn set_pixel_zoom(&mut self, zoom: f32) {
        self.fit_mode = false;
        self.zoom = zoom.clamp(0.1, 16.0);
    }

    pub fn effective_zoom(&self, viewport: Rect, ref_dims: (u32, u32)) -> f32 {
        if self.fit_mode {
            let w = (ref_dims.0.max(1)) as f32;
            let h = (ref_dims.1.max(1)) as f32;
            let pad = 24.0;
            let avail_w = (viewport.width() - pad).max(32.0);
            let avail_h = (viewport.height() - pad).max(32.0);
            (avail_w / w).min(avail_h / h).clamp(0.05, 16.0)
        } else {
            self.zoom
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        before_tex: Option<&TextureHandle>,
        after_tex: Option<&TextureHandle>,
        orig_dims: Option<(u32, u32)>,
        target_dims: Option<(u32, u32)>,
        hold_space_original: bool,
        after_hud_label: &str,
    ) {
        let viewport = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(viewport, Sense::click_and_drag());
        let painter = ui.painter_at(viewport);

        // Subtle photography darkroom canvas background.
        painter.rect_filled(viewport, 0.0, Color32::from_rgb(16, 17, 20));
        draw_subtle_checker(&painter, viewport);

        let ref_dims = target_dims.or(orig_dims).or_else(|| {
            after_tex
                .or(before_tex)
                .map(|t| (t.resolution()[0] as u32, t.resolution()[1] as u32))
        });

        let Some(ref_dims) = ref_dims else {
            painter.text(
                viewport.center(),
                egui::Align2::CENTER_CENTER,
                "Drop images or folders here, or click Open Image(s)\n\nScroll to zoom • Drag to pan • Double-click to fit • Hold Space for Original",
                egui::FontId::proportional(15.0),
                Color32::from_rgb(145, 150, 160),
            );
            return;
        };

        let current_zoom = self.effective_zoom(viewport, ref_dims);

        // Handle double-click to reset to Fit.
        if response.double_clicked() {
            self.reset_fit();
        }

        // Handle mouse-wheel zoom anchored at cursor.
        if response.hovered() {
            let scroll_delta = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_delta.abs() > 0.1 {
                let factor = (1.0 + scroll_delta * 0.0025).clamp(0.75, 1.35);
                let new_zoom = (current_zoom * factor).clamp(0.1, 16.0);
                if let Some(pointer) = ui.input(|i| i.pointer.hover_pos()) {
                    let old_center = viewport.center() + self.pan;
                    let rel = pointer - old_center;
                    let ratio = new_zoom / current_zoom.max(1e-4);
                    self.pan = (pointer - viewport.center()) - rel * ratio;
                }
                self.fit_mode = false;
                self.zoom = new_zoom;
            }
        }

        let active_zoom = self.effective_zoom(viewport, ref_dims);
        let img_screen_size = Vec2::new(
            ref_dims.0 as f32 * active_zoom,
            ref_dims.1 as f32 * active_zoom,
        );
        let img_center = viewport.center() + self.pan;
        let image_rect = Rect::from_center_size(img_center, img_screen_size);

        let split_x = viewport.left() + self.split_ratio.clamp(0.02, 0.98) * viewport.width();
        let divider_hit_rect = Rect::from_min_max(
            Pos2::new(split_x - 10.0, viewport.top()),
            Pos2::new(split_x + 10.0, viewport.bottom()),
        );

        // Divider drag vs canvas pan.
        let pointer_pos = ui.input(|i| i.pointer.interact_pos());
        if response.drag_started() {
            if let Some(pos) = pointer_pos
                && after_tex.is_some()
                && !hold_space_original
                && divider_hit_rect.contains(pos)
            {
                self.dragging_divider = true;
            } else {
                self.dragging_divider = false;
            }
        }
        if response.dragged() {
            if self.dragging_divider {
                if let Some(pos) = pointer_pos {
                    self.split_ratio =
                        ((pos.x - viewport.left()) / viewport.width().max(1.0)).clamp(0.02, 0.98);
                }
            } else {
                if self.fit_mode {
                    self.zoom = active_zoom;
                    self.fit_mode = false;
                }
                self.pan += response.drag_delta();
            }
        }
        if response.drag_stopped() {
            self.dragging_divider = false;
        }

        if let Some(pos) = ui.input(|i| i.pointer.hover_pos())
            && after_tex.is_some()
            && !hold_space_original
            && (self.dragging_divider || divider_hit_rect.contains(pos))
        {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }

        // Render textures.
        match (before_tex, after_tex, hold_space_original) {
            (Some(before), _, true) | (Some(before), None, false) => {
                painter.image(
                    before.id(),
                    image_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                let badge = if hold_space_original {
                    "ORIGINAL (SPACE)"
                } else {
                    "ORIGINAL"
                };
                draw_badge(&painter, Pos2::new(viewport.left() + 14.0, viewport.top() + 14.0), badge);
            }
            (Some(before), Some(after), false) => {
                let u_split =
                    ((split_x - image_rect.left()) / image_rect.width().max(1.0)).clamp(0.0, 1.0);
                let split_img_x = image_rect.left() + u_split * image_rect.width();

                if u_split > 0.0 {
                    let left_rect = Rect::from_min_max(
                        image_rect.min,
                        Pos2::new(split_img_x, image_rect.bottom()),
                    );
                    let left_uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(u_split, 1.0));
                    painter.image(before.id(), left_rect, left_uv, Color32::WHITE);
                }

                if u_split < 1.0 {
                    let right_rect = Rect::from_min_max(
                        Pos2::new(split_img_x, image_rect.top()),
                        image_rect.max,
                    );
                    let right_uv = Rect::from_min_max(Pos2::new(u_split, 0.0), Pos2::new(1.0, 1.0));
                    painter.image(after.id(), right_rect, right_uv, Color32::WHITE);
                }

                // Vertical split divider + handle.
                painter.line_segment(
                    [
                        Pos2::new(split_x, viewport.top()),
                        Pos2::new(split_x, viewport.bottom()),
                    ],
                    Stroke::new(2.0, Color32::from_rgba_unmultiplied(245, 247, 250, 215)),
                );
                let pill_rect = Rect::from_center_size(
                    Pos2::new(split_x, viewport.center().y),
                    Vec2::new(26.0, 26.0),
                );
                painter.rect_filled(pill_rect, CornerRadius::same(13), Color32::from_rgb(32, 35, 42));
                painter.rect_stroke(
                    pill_rect,
                    CornerRadius::same(13),
                    Stroke::new(1.5, Color32::from_rgb(220, 226, 236)),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    pill_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "<>",
                    egui::FontId::monospace(10.0),
                    Color32::WHITE,
                );

                draw_badge(
                    &painter,
                    Pos2::new(viewport.left() + 14.0, viewport.top() + 14.0),
                    "BEFORE",
                );
                draw_badge_right(
                    &painter,
                    Pos2::new(viewport.right() - 14.0, viewport.top() + 14.0),
                    after_hud_label,
                );
            }
            (None, Some(after), _) => {
                painter.image(
                    after.id(),
                    image_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                draw_badge_right(
                    &painter,
                    Pos2::new(viewport.right() - 14.0, viewport.top() + 14.0),
                    after_hud_label,
                );
            }
            (None, None, _) => {}
        }

        // Bottom-right zoom readout.
        let zoom_text = if self.fit_mode {
            format!("FIT ({:.0}%)", active_zoom * 100.0)
        } else {
            format!("{:.0}%", active_zoom * 100.0)
        };
        draw_badge_right(
            &painter,
            Pos2::new(viewport.right() - 14.0, viewport.bottom() - 36.0),
            &zoom_text,
        );
    }
}

fn draw_subtle_checker(painter: &egui::Painter, rect: Rect) {
    let step = 28.0;
    let line_col = Color32::from_rgba_unmultiplied(255, 255, 255, 7);
    let mut x = rect.left();
    while x < rect.right() {
        painter.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            Stroke::new(1.0, line_col),
        );
        x += step;
    }
    let mut y = rect.top();
    while y < rect.bottom() {
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.0, line_col),
        );
        y += step;
    }
}

fn draw_badge(painter: &egui::Painter, top_left: Pos2, text: &str) {
    let font = egui::FontId::proportional(12.0);
    let galley = painter.layout_no_wrap(text.to_string(), font, Color32::from_rgb(235, 238, 244));
    let rect = Rect::from_min_size(top_left, galley.size() + Vec2::new(16.0, 8.0));
    painter.rect_filled(
        rect,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(15, 16, 20, 205),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, Color32::from_rgb(56, 60, 70)),
        egui::StrokeKind::Inside,
    );
    painter.galley(top_left + Vec2::new(8.0, 4.0), galley, Color32::WHITE);
}

fn draw_badge_right(painter: &egui::Painter, top_right: Pos2, text: &str) {
    let font = egui::FontId::proportional(12.0);
    let galley = painter.layout_no_wrap(text.to_string(), font, Color32::from_rgb(235, 238, 244));
    let size = galley.size() + Vec2::new(16.0, 8.0);
    let top_left = Pos2::new(top_right.x - size.x, top_right.y);
    let rect = Rect::from_min_size(top_left, size);
    painter.rect_filled(
        rect,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(15, 16, 20, 205),
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, Color32::from_rgb(56, 60, 70)),
        egui::StrokeKind::Inside,
    );
    painter.galley(top_left + Vec2::new(8.0, 4.0), galley, Color32::WHITE);
}
