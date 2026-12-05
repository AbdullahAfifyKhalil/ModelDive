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

/// Pre-compute wrapped button positions `(dx, dy, w)` within `max_w`; returns `(positions, total_height)`.
fn layout_buttons(widths: &[f32], max_w: f32, gap_x: f32, row_h: f32, row_step: f32) -> (Vec<(f32, f32, f32)>, f32) {
    let mut out = Vec::with_capacity(widths.len());
    let mut bx = 0.0f32;
    let mut by = 0.0f32;
    for &raw_w in widths {
        let w = raw_w.min(max_w);
        if bx > 0.0 && bx + w > max_w {
            bx = 0.0;
            by += row_step;
        }
        out.push((bx, by, w));
        bx += w + gap_x;
    }
    let total_h = if widths.is_empty() { 0.0 } else { by + row_h };
    (out, total_h)
}

impl Studio {
    pub(crate) fn welcome(&mut self, ui: &mut Ui, r: Rect) {
        enum Act {
            OpenFile,
            Hub,
            HubRepo(&'static str),
            Kaggle,
            Tour,
            Port,
            BioAlphaFold(&'static str),
            Go(&'static str),
            OpenRecent(String),
        }
        // Start a quiet one-time background scan of local Ollama / LM Studio / Hugging Face models
        // on interactive desktop sessions (never during snapshots, probes, or tests).
        if !self.welcome_zoo_started
            && !self.in_snapshot
            && !cfg!(test)
            && std::env::var("MODELDIVE_FIRST_RUN").as_deref() != Ok("0")
            && std::env::var_os("MODELDIVE_STARTUP_PROBE").is_none()
        {
            self.welcome_zoo_started = true;
            self.welcome_zoo_stream = Some(crate::jobs::Stream::spawn(move |send, _p| {
                modeldive_analysis::zoo::scan(&[], &mut |e| send(e));
            }));
        }
        if let Some(s) = self.welcome_zoo_stream.as_mut() {
            let open_s = s.pump();
            self.welcome_zoo.append(&mut s.items);
            if !open_s {
                self.welcome_zoo_stream = None;
            }
        }
        let t = ui.theme.clone();
        let recent = clean_recent(&self.ctx.recent);
        let local_models: Vec<(String, String, String, String)> = self
            .welcome_zoo
            .iter()
            .filter(|e| matches!(e.place.as_str(), "ollama" | "lmstudio" | "huggingface"))
            .take(4)
            .map(|e| {
                let src = match e.place.as_str() {
                    "ollama" => "Ollama",
                    "lmstudio" => "LM Studio",
                    _ => "HF Cache",
                }
                .to_string();
                (e.path.display().to_string(), e.name.clone(), src, crate::util::bytes(e.bytes as f64))
            })
            .collect();
        let mut act: Option<Act> = None;
        ui.scroll(modeldive_ui::id("welcome-scroll"), r, |ui, a| {
            let pad = if a.w < 460.0 { 20.0 } else { 28.0 };
            let card_w = 680.0f32.min((a.w - 16.0).max(260.0)).min(a.w);
            let inner_w = (card_w - pad * 2.0).max(160.0);
            let intro = lang::tr("Open a model file or folder: safetensors, GGUF, PyTorch, ONNX, NumPy or MLX. ModelDive reads it in place, without loading it all into memory, and runs it with its own engine.");
            let intro_h = ui.paragraph_height(inner_w, &intro, 13.5, Font::Regular);
            let open_l = lang::tr("Open a model…");
            let hf = lang::tr("Open from Hugging Face…");
            let kg = lang::tr("Open from Kaggle…");
            let primary_w = [(ui.button_width(&open_l) + 6.0).max(146.0), ui.button_width(&hf) + 6.0, ui.button_width(&kg) + 6.0];
            let (primary_pos, primary_h) = layout_buttons(&primary_w, inner_w, 10.0, 34.0, 42.0);
            let tour_lbl = format!("▶ {}", lang::tr("Take the app tour"));
            let port_lbl = format!("⇅ {}", lang::tr("Import / Export"));
            let quick_items: [(String, Option<&'static str>); 5] = [
                (tour_lbl, None),
                (port_lbl, Some("__port__")),
                (lang::tr("Model Zoo"), Some("Model zoo")),
                (lang::tr("Explore file formats"), Some("Architecture map")),
                (lang::tr("What's new upstream"), Some("Upstream")),
            ];
            let quick_w: Vec<f32> = quick_items.iter().map(|(l, _)| ui.button_width(l)).collect();
            let (quick_pos, quick_h) = layout_buttons(&quick_w, inner_w, 8.0, 30.0, 36.0);
            let demo_cols = if inner_w >= 460.0 { 3 } else { 1 };
            let demo_card_h = 54.0;
            let demo_grid_h = if demo_cols == 3 { demo_card_h } else { demo_card_h * 3.0 + 16.0 };
            let demos_h = 16.0 + 22.0 + demo_grid_h;
            let shown_local = local_models.len();
            let local_h = if shown_local == 0 { 0.0 } else { 16.0 + 24.0 + shown_local as f32 * 32.0 };
            let shown_recent = recent.len().min(5);
            let recent_h = if shown_recent == 0 { 0.0 } else { 16.0 + 24.0 + shown_recent as f32 * 32.0 };
            let content_h = 38.0 + intro_h + 14.0 + primary_h + 8.0 + 20.0 + 16.0 + 14.0 + quick_h + demos_h + local_h + recent_h;
            let card_h = content_h + pad * 2.0;
            let card_y = a.y + ((r.h - card_h) * 0.28).clamp(8.0, 64.0);
            let card = Rect::new(a.x + (a.w - card_w).max(0.0) / 2.0, card_y, card_w, card_h);
            ui.card(card);
            let inner = card.inset(pad);
            let title = lang::tr("Look inside a model");
            let title_w = ui.text_width(&title, 22.0, Font::Bold).min(inner.w - 26.0);
            ui.label(ui.at(inner, 0.0, title_w + 4.0, inner.y, 30.0), &title, 22.0, Font::Bold, t.ink);
            crate::components::help::info(
                ui,
                ui.at(inner, title_w + 8.0, 16.0, inner.y + 7.0, 16.0),
                &title,
                || {
                    "### Getting Started\n- **Open a model…**: Memory-maps local `GGUF`, `Safetensors`, `ONNX`, `PyTorch`, `MLX`, or `CoreML` files in milliseconds.\n- **Open from Hugging Face…**: Stream weights on demand by byte range without downloading gigabytes first — or press `⌘V` anywhere with a copied HF URL.\n- **Try in one click**: Jump straight into a live LLM stream, 3-D DeepMind AlphaFold p53, or 1,041 offline algorithms.\n> Drag & drop any model file, folder, or `.modeldive.json` workspace bundle onto this window at any time.".into()
                },
            );
            let h = ui.paragraph(Rect::new(inner.x, inner.y + 38.0, inner.w, intro_h + 12.0), &intro, 13.5, Font::Regular, t.ink2);
            let by = inner.y + 52.0 + h;
            let (p0, p1, p2) = (primary_pos[0], primary_pos[1], primary_pos[2]);
            if ui.button(ui.at(inner, p0.0, p0.2, by + p0.1, 34.0), &open_l, ButtonKind::Primary) {
                act = Some(Act::OpenFile);
            }
            if ui.button(ui.at(inner, p1.0, p1.2, by + p1.1, 34.0), &hf, ButtonKind::Normal) {
                act = Some(Act::Hub);
            }
            if ui.button(ui.at(inner, p2.0, p2.2, by + p2.1, 34.0), &kg, ButtonKind::Normal) {
                act = Some(Act::Kaggle);
            }
            let sub_y = by + primary_h + 8.0;
            ui.label(ui.at(inner, 0.0, inner.w, sub_y, 20.0), &lang::tr("Drop a model or .modeldive.json bundle, or press ⌘V to paste any Hugging Face URL"), 12.0, Font::Regular, t.muted);
            let div_y = sub_y + 28.0;
            ui.canvas.fill_rect(Rect::new(inner.x, div_y, inner.w, 1.0), t.border);
            let quick_y = div_y + 14.0;
            for ((label, target), (qx, qy, qw)) in quick_items.iter().zip(&quick_pos) {
                let kind = if target.is_none() || *target == Some("__port__") { ButtonKind::Normal } else { ButtonKind::Ghost };
                if ui.button(ui.at(inner, *qx, *qw, quick_y + *qy, 30.0), label, kind) {
                    act = match target {
                        Some("__port__") => Some(Act::Port),
                        Some(v) => Some(Act::Go(v)),
                        None => Some(Act::Tour),
                    };
                }
            }
            let mut y = quick_y + quick_h + 16.0;

            // One-click starter demos so first-time users can explore live AI & 3-D bio immediately.
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &lang::tr("Try in one click").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 22.0;
            let demos: [(&str, &str, u8); 3] = [
                (lang::mark("Qwen2.5-0.5B"), lang::mark("Stream live LLM from Hub"), 0),
                (lang::mark("AlphaFold p53"), lang::mark("3-D protein structure (P04637)"), 1),
                (lang::mark("1,041 Algorithms"), lang::mark("Offline interactive CS & AI lab"), 2),
            ];
            let dgap = 8.0;
            let dw = if demo_cols == 3 { (inner.w - dgap * 2.0) / 3.0 } else { inner.w };
            for (idx, (dtitle, dsub, tag)) in demos.iter().enumerate() {
                let dr = if demo_cols == 3 {
                    ui.at(inner, idx as f32 * (dw + dgap), dw, y, demo_card_h)
                } else {
                    Rect::new(inner.x, y + idx as f32 * (demo_card_h + 8.0), dw, demo_card_h)
                };
                let dhov = ui.hover(dr);
                ui.canvas.fill_round_rect(dr, 8.0, if dhov { t.wash } else { t.page });
                ui.canvas.stroke_round_rect(dr, 8.0, 1.0, if dhov { t.series.with_alpha(0.55) } else { t.border });
                if dhov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let dt_tr = lang::tr(dtitle);
                let ds_tr = lang::tr(dsub);
                let l1 = Rect::new(dr.x + 11.0, dr.y + 9.0, (dr.w - 22.0).max(20.0), 17.0);
                let l2 = Rect::new(dr.x + 11.0, dr.y + 28.0, (dr.w - 22.0).max(20.0), 16.0);
                ui.canvas.push_clip(l1);
                ui.label(l1, &dt_tr, 12.5, Font::Medium, if dhov { t.series_strong } else { t.ink });
                ui.canvas.pop_clip();
                ui.canvas.push_clip(l2);
                ui.label(l2, &ds_tr, 11.0, Font::Regular, t.muted);
                ui.canvas.pop_clip();
                if ui.clicked(dr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, dr, &dt_tr, false) {
                    act = match tag {
                        0 => Some(Act::HubRepo("Qwen/Qwen2.5-0.5B-Instruct")),
                        1 => Some(Act::BioAlphaFold("P04637")),
                        _ => Some(Act::Go("Algorithms")),
                    };
                }
            }
            y += demo_grid_h;

            // Auto-discovered Ollama / LM Studio / Hugging Face models already on this computer.
            if shown_local > 0 {
                y += 16.0;
                ui.label(Rect::new(inner.x, y, inner.w, 18.0), &lang::tr("Found on this computer").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 24.0;
                for (raw, name, src, size_s) in &local_models {
                    let row = Rect::new(inner.x - 8.0, y, inner.w + 16.0, 30.0);
                    if ui.hover(row) {
                        ui.canvas.fill_round_rect(row, 6.0, t.wash);
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                    }
                    let sw = ui.text_width(size_s, 11.5, Font::Regular) + 6.0;
                    let bw = ui.text_width(src, 10.5, Font::Medium) + 14.0;
                    let name_w = (inner.w - sw - bw - 18.0).max(80.0);
                    let nr = ui.at(inner, 0.0, name_w, y, 30.0);
                    ui.canvas.push_clip(nr);
                    ui.label(nr, name, 13.0, Font::Medium, t.ink);
                    ui.canvas.pop_clip();
                    let br = ui.at(inner, inner.w - sw - bw - 8.0, bw, y + 6.0, 18.0);
                    ui.badge(br.x, br.y, src, t.series_strong);
                    ui.label_right(ui.at(inner, inner.w - sw, sw, y, 30.0), size_s, 11.5, Font::Regular, t.muted);
                    ui.tooltip(row, raw.clone());
                    if ui.clicked(row) {
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    y += 32.0;
                }
            }

            if shown_recent > 0 {
                y += 16.0;
                ui.label(Rect::new(inner.x, y, inner.w, 18.0), &lang::tr("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 24.0;
                let name_col = (inner.w * 0.34).clamp(110.0, 200.0);
                for (raw, name, display) in recent.iter().take(shown_recent) {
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
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    y += 32.0;
                }
            }
            (card.bottom() + 16.0 - a.y).max(0.0)
        });
        match act {
            Some(Act::OpenFile) => modeldive_ui::request_open(true),
            Some(Act::Hub) => self.open_hub(""),
            Some(Act::HubRepo(repo)) => self.open_hub(repo),
            Some(Act::Kaggle) => self.open_kaggle_browser(""),
            Some(Act::Tour) => self.open_tour(0),
            Some(Act::Port) => self.port.show(super::port::Tab::Import),
            Some(Act::BioAlphaFold(acc)) => {
                self.go(Target {
                    view: "Bioinformatics".into(),
                    action: Some(("alphafold".into(), modeldive_core::obj! { "uniprot" => acc })),
                    ..Default::default()
                });
            }
            Some(Act::Go(target)) => self.go(Target { view: target.into(), ..Default::default() }),
            Some(Act::OpenRecent(raw)) => self.ctx.opening = Some(open(PathBuf::from(raw))),
            None => {}
        }
    }

    /// Shown when the user opens a model-only view while no model is loaded yet.
    pub(crate) fn model_needed(&mut self, ui: &mut Ui, r: Rect, name: &'static str, hint: &'static str) {
        enum Act {
            OpenFile,
            Hub,
            Kaggle,
            Zoo,
            OpenRecent(String),
        }
        let t = ui.theme.clone();
        let body = crate::components::header::header(ui, r, &lang::tr(name), &lang::tr(hint));
        let recent = clean_recent(&self.ctx.recent);
        let mut act: Option<Act> = None;
        ui.scroll(modeldive_ui::id("model-needed-scroll"), body, |ui, a| {
            let pad = if a.w < 460.0 { 18.0 } else { 24.0 };
            let card_w = 640.0f32.min(a.w).max(260.0).min(a.w);
            let inner_w = (card_w - pad * 2.0).max(160.0);
            let desc = lang::tr("This view inspects or runs an open model. Open a local model file, browse Hugging Face or Kaggle, or scan your computer in Model zoo — ModelDive will open right into this view.");
            let desc_h = ui.paragraph_height(inner_w, &desc, 13.0, Font::Regular);
            let open_l = lang::tr("Open a model…");
            let hf = lang::tr("Open from Hugging Face…");
            let kg = lang::tr("Open from Kaggle…");
            let zoo = lang::tr("Model zoo");
            let btn_w = [(ui.button_width(&open_l) + 6.0).max(142.0), ui.button_width(&hf) + 4.0, ui.button_width(&kg) + 4.0, ui.button_width(&zoo) + 4.0];
            let (btn_pos, btn_h) = layout_buttons(&btn_w, inner_w, 8.0, 32.0, 38.0);
            let shown_recent = recent.len().min(4);
            let recent_h = if shown_recent == 0 { 0.0 } else { 14.0 + 24.0 + shown_recent as f32 * 32.0 };
            let card_h = pad * 2.0 + 32.0 + desc_h + 12.0 + btn_h + recent_h;
            let card = ui.at(a, 0.0, card_w, a.y, card_h);
            ui.card(card);
            let inner = card.inset(pad);
            ui.label(
                Rect::new(inner.x, inner.y, inner.w, 24.0),
                &lang::trf("Open a model to use {}", &[&lang::tr(name)]),
                16.5,
                Font::Bold,
                t.ink,
            );
            let h = ui.paragraph(Rect::new(inner.x, inner.y + 32.0, inner.w, desc_h + 12.0), &desc, 13.0, Font::Regular, t.ink2);
            let by = inner.y + 44.0 + h;
            let (p0, p1, p2, p3) = (btn_pos[0], btn_pos[1], btn_pos[2], btn_pos[3]);
            if ui.button(ui.at(inner, p0.0, p0.2, by + p0.1, 32.0), &open_l, ButtonKind::Primary) {
                act = Some(Act::OpenFile);
            }
            if ui.button(ui.at(inner, p1.0, p1.2, by + p1.1, 32.0), &hf, ButtonKind::Normal) {
                act = Some(Act::Hub);
            }
            if ui.button(ui.at(inner, p2.0, p2.2, by + p2.1, 32.0), &kg, ButtonKind::Normal) {
                act = Some(Act::Kaggle);
            }
            if ui.button(ui.at(inner, p3.0, p3.2, by + p3.1, 32.0), &zoo, ButtonKind::Ghost) {
                act = Some(Act::Zoo);
            }
            let mut y = by + btn_h + 14.0;
            if shown_recent > 0 {
                ui.label(Rect::new(inner.x, y, inner.w, 18.0), &lang::tr("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 24.0;
                let name_col = (inner.w * 0.34).clamp(110.0, 200.0);
                for (raw, mname, display) in recent.iter().take(shown_recent) {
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
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    y += 32.0;
                }
            }
            (card.bottom() + 12.0 - a.y).max(0.0)
        });
        match act {
            Some(Act::OpenFile) => modeldive_ui::request_open(true),
            Some(Act::Hub) => self.open_hub(""),
            Some(Act::Kaggle) => self.open_kaggle_browser(""),
            Some(Act::Zoo) => self.go(Target { view: "Model zoo".into(), ..Default::default() }),
            Some(Act::OpenRecent(raw)) => self.ctx.opening = Some(open(PathBuf::from(raw))),
            None => {}
        }
    }
}
