//! What the window shows before a model is open: the Welcome/Home screen and the per-view
//! prompt shown when the user picks a model-only view with no model loaded.
use crate::lang;
use std::path::PathBuf;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::workspace::Target;
use crate::{open, Studio};

/// Shorten a path for display (`$HOME` → `~`) and collapse duplicates cleanly without disk I/O.
fn clean_recent(paths: &[String]) -> Vec<(String, String, String)> {
    let home = crate::settings::home_dir();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for p in paths {
        // Pure lexical normalization: trim trailing slashes and collapse duplicates without calling
        // `fs::canonicalize()` on the UI thread (which stalls on offline/NFS mounts at 60 FPS).
        let trimmed = p.trim_end_matches(['/', '\\']);
        let norm = if trimmed.is_empty() { p.as_str() } else { trimmed };
        if !seen.insert(norm.to_string()) {
            continue;
        }
        let path = std::path::Path::new(norm);
        let name = modeldive_core::source::display_name(path);
        let display = if !home.as_os_str().is_empty() {
            match path.strip_prefix(&home) {
                Ok(rel) if rel.as_os_str().is_empty() => "~".to_string(),
                Ok(rel) => format!("~/{}", rel.display()),
                Err(_) => norm.to_string(),
            }
        } else {
            norm.to_string()
        };
        out.push((p.clone(), name, display));
    }
    out
}

/// Keep the trailing segments of a long path (`…/parent/file`) so recent paths stay readable.
fn fit_path(ui: &mut Ui, path: &str, max_w: f32) -> String {
    if ui.text_width(path, 12.0, Font::Regular) <= max_w {
        return path.to_string();
    }
    let sep = if path.contains('\\') && !path.contains('/') { '\\' } else { '/' };
    let parts: Vec<&str> = path.split(sep).filter(|s| !s.is_empty()).collect();
    if parts.len() <= 1 {
        return path.to_string();
    }
    let mut best = format!("…{sep}{}", parts[parts.len() - 1]);
    for take in 2..=parts.len() {
        let cand = format!("…{sep}{}", parts[parts.len() - take..].join(&sep.to_string()));
        if ui.text_width(&cand, 12.0, Font::Regular) <= max_w {
            best = cand;
        } else {
            break;
        }
    }
    best
}

impl Studio {
    pub(crate) fn welcome(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let recent = clean_recent(&self.ctx.recent);
        let card_w = 640.0f32.min(r.w - 40.0).max(340.0);
        let recent_h = if recent.is_empty() { 0.0 } else { 42.0 + (recent.len().min(6) as f32) * 32.0 };
        let card_h = (254.0 + recent_h).clamp(240.0, (r.h - 64.0).max(240.0));
        let card_y = r.y + ((r.h - card_h) * 0.34).clamp(24.0, 84.0);
        let card = Rect::new(r.x + (r.w - card_w).max(0.0) / 2.0, card_y, card_w, card_h);
        ui.card(card);
        let inner = card.inset(28.0);
        ui.label(Rect::new(inner.x, inner.y, inner.w, 30.0), &lang::tr("Look inside a model"), 22.0, Font::Bold, t.ink);
        let h = ui.paragraph(
            Rect::new(inner.x, inner.y + 38.0, inner.w, 80.0),
            &lang::tr("Open a model file or folder: safetensors, GGUF, PyTorch, ONNX, NumPy or MLX. ModelDive reads it in place, without loading it all into memory, and runs it with its own engine."),
            13.5,
            Font::Regular,
            t.ink2,
        );
        let by = inner.y + 52.0 + h;
        let open_l = lang::tr("Open a model…");
        let ow = (ui.button_width(&open_l) + 6.0).max(146.0);
        if ui.button(ui.at(inner, 0.0, ow, by, 34.0), &open_l, ButtonKind::Primary) {
            modeldive_ui::request_open(true);
        }
        let hf = lang::tr("Open from Hugging Face…");
        let hw = ui.button_width(&hf) + 6.0;
        let kg = lang::tr("Open from Kaggle…");
        let kw = ui.button_width(&kg) + 6.0;
        let mut bx = ow + 10.0;
        let mut row_y = by;
        if bx + hw > inner.w {
            bx = 0.0;
            row_y += 42.0;
        }
        if ui.button(ui.at(inner, bx, hw, row_y, 34.0), &hf, ButtonKind::Normal) {
            self.open_hub("");
        }
        bx += hw + 10.0;
        if bx + kw > inner.w {
            bx = 0.0;
            row_y += 42.0;
        }
        if ui.button(ui.at(inner, bx, kw, row_y, 34.0), &kg, ButtonKind::Normal) {
            self.open_kaggle_browser("");
        }
        let sub_y = row_y + 42.0;
        ui.label(ui.at(inner, 0.0, inner.w, sub_y, 20.0), &lang::tr("or drop a model on this window"), 12.5, Font::Regular, t.muted);
        let div_y = sub_y + 28.0;
        ui.canvas.fill_rect(Rect::new(inner.x, div_y, inner.w, 1.0), t.border);
        // Quick standalone tools that work without a model open.
        let quick_y = div_y + 14.0;
        let mut qx = 0.0;
        for (label, target) in [
            (lang::tr("Model zoo"), "Model zoo"),
            (lang::tr("Explore file formats"), "Architecture map"),
            (lang::tr("What's new upstream"), "Upstream"),
        ] {
            let w = ui.button_width(&label);
            if qx + w <= inner.w {
                if ui.button(ui.at(inner, qx, w, quick_y, 30.0), &label, ButtonKind::Ghost) {
                    self.go(Target { view: target.into(), ..Default::default() });
                }
                qx += w + 8.0;
            }
        }
        let mut y = quick_y + 46.0;
        if !recent.is_empty() && y + 48.0 < card.bottom() {
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &lang::tr("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 24.0;
            let name_col = (inner.w * 0.32).clamp(130.0, 200.0);
            for (raw, name, display) in recent.iter().take(((card.bottom() - y - 10.0) / 32.0).max(0.0) as usize) {
                let row = Rect::new(inner.x - 8.0, y, inner.w + 16.0, 30.0);
                if ui.hover(row) {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let path_w = (inner.w - name_col).max(40.0);
                let shown = fit_path(ui, display, path_w);
                ui.label(ui.at(inner, 0.0, name_col - 10.0, y, 30.0), name, 13.0, Font::Medium, t.ink);
                ui.label(ui.at(inner, name_col, path_w, y, 30.0), &shown, 12.0, Font::Regular, t.muted);
                ui.tooltip(row, raw.clone());
                if ui.clicked(row) {
                    self.ctx.opening = Some(open(PathBuf::from(raw)));
                }
                y += 32.0;
            }
        }
    }

    /// Shown when the user opens a model-only view while no model is loaded yet.
    pub(crate) fn model_needed(&mut self, ui: &mut Ui, r: Rect, name: &'static str, hint: &'static str) {
        let t = ui.theme.clone();
        let body = crate::components::header::header(ui, r, &lang::tr(name), &lang::tr(hint));
        let recent = clean_recent(&self.ctx.recent);
        let card_w = 640.0f32.min(body.w).max(300.0);
        let has_recent = !recent.is_empty();
        let recent_rows = if has_recent { recent.len().min(4) } else { 0 };
        let card_h = (196.0 + if has_recent { 42.0 + recent_rows as f32 * 32.0 } else { 0.0 }).min(body.h.max(180.0));
        let card = ui.at(body, 0.0, card_w, body.y, card_h);
        ui.card(card);
        let inner = card.inset(24.0);
        ui.label(
            Rect::new(inner.x, inner.y, inner.w, 24.0),
            &lang::trf("Open a model to use {}", &[&lang::tr(name)]),
            16.5,
            Font::Bold,
            t.ink,
        );
        let h = ui.paragraph(
            Rect::new(inner.x, inner.y + 32.0, inner.w, 60.0),
            &lang::tr("This view inspects or runs an open model. Open a local model file, browse Hugging Face or Kaggle, or scan your computer in Model zoo — ModelDive will open right into this view."),
            13.0,
            Font::Regular,
            t.ink2,
        );
        let mut bx = 0.0;
        let mut by = inner.y + 44.0 + h;
        let open_l = lang::tr("Open a model…");
        let ow = (ui.button_width(&open_l) + 6.0).max(142.0);
        if ui.button(ui.at(inner, bx, ow, by, 32.0), &open_l, ButtonKind::Primary) {
            modeldive_ui::request_open(true);
        }
        bx += ow + 8.0;
        let hf = lang::tr("Open from Hugging Face…");
        let hw = ui.button_width(&hf) + 4.0;
        if bx + hw > inner.w {
            bx = 0.0;
            by += 38.0;
        }
        if ui.button(ui.at(inner, bx, hw, by, 32.0), &hf, ButtonKind::Normal) {
            self.open_hub("");
        }
        bx += hw + 8.0;
        let kg = lang::tr("Open from Kaggle…");
        let kw = ui.button_width(&kg) + 4.0;
        if bx + kw > inner.w {
            bx = 0.0;
            by += 38.0;
        }
        if ui.button(ui.at(inner, bx, kw, by, 32.0), &kg, ButtonKind::Normal) {
            self.open_kaggle_browser("");
        }
        bx += kw + 8.0;
        let zoo = lang::tr("Model zoo");
        let zw = ui.button_width(&zoo) + 4.0;
        if bx + zw > inner.w {
            bx = 0.0;
            by += 38.0;
        }
        if ui.button(ui.at(inner, bx, zw, by, 32.0), &zoo, ButtonKind::Ghost) {
            self.go(Target { view: "Model zoo".into(), ..Default::default() });
        }
        let mut y = by + 46.0;
        if has_recent && y + 40.0 < card.bottom() {
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &lang::tr("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 24.0;
            let name_col = (inner.w * 0.32).clamp(130.0, 200.0);
            for (raw, mname, display) in recent.iter().take(((card.bottom() - y - 6.0) / 32.0).max(0.0) as usize) {
                let row = Rect::new(inner.x - 8.0, y, inner.w + 16.0, 30.0);
                if ui.hover(row) {
                    ui.canvas.fill_round_rect(row, 6.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let path_w = (inner.w - name_col).max(40.0);
                let shown = fit_path(ui, display, path_w);
                ui.label(ui.at(inner, 0.0, name_col - 10.0, y, 30.0), mname, 13.0, Font::Medium, t.ink);
                ui.label(ui.at(inner, name_col, path_w, y, 30.0), &shown, 12.0, Font::Regular, t.muted);
                ui.tooltip(row, raw.clone());
                if ui.clicked(row) {
                    self.ctx.opening = Some(open(PathBuf::from(raw)));
                }
                y += 32.0;
            }
        }
    }
}
