//! What the window shows before a model is open: a calm, goal-driven Welcome/Home screen and
//! an instant-demo prompt whenever the user opens a model-only view with no model loaded.
use std::path::PathBuf;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{ButtonKind, Font, Ui};

use crate::lang::{self, mark, tr_s};
use crate::workspace::Target;
use crate::{open, Studio};

/// Shorten a path for display (`$HOME` → `~`) and collapse duplicates cleanly without disk I/O.
/// Cached across frames so Welcome does zero HashSet / PathBuf / home_dir allocations at 120 Hz.
fn clean_recent(paths: &[String]) -> std::sync::Arc<[(String, String, String)]> {
    use std::cell::RefCell;
    use std::sync::Arc;
    thread_local! {
        static CACHE: RefCell<(Vec<String>, Arc<[(String, String, String)]>)> = RefCell::new((Vec::new(), Arc::from([])));
    }
    CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.0.as_slice() == paths {
            return Arc::clone(&guard.1);
        }
        let home = crate::settings::home_dir();
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for p in paths {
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
        let arc: Arc<[(String, String, String)]> = Arc::from(out);
        guard.0 = paths.to_vec();
        guard.1 = Arc::clone(&arc);
        arc
    })
}

/// Keep the trailing segments of a long path (`…/parent/file`) so recent paths stay readable.
/// Cached by `(path, max_w_px, scale)` so Welcome never splits/formats paths every frame.
fn fit_path(ui: &mut Ui, path: &str, max_w: f32) -> String {
    use std::cell::RefCell;
    use std::collections::HashMap;
    let key_w = max_w.round().max(0.0) as u32;
    let key_s = (ui.canvas.scale * 16.0).round() as u16;
    thread_local! {
        static CACHE: RefCell<HashMap<(String, u32, u16), String>> = RefCell::new(HashMap::new());
    }
    if let Some(hit) = CACHE.with(|c| c.borrow().iter().find(|((p, w, s), _)| p == path && *w == key_w && *s == key_s).map(|(_, v)| v.clone())) {
        return hit;
    }
    let result = if ui.text_width(path, 12.0, Font::Regular) <= max_w {
        path.to_string()
    } else {
        let sep = if path.contains('\\') && !path.contains('/') { '\\' } else { '/' };
        let parts: Vec<&str> = path.split(sep).filter(|s| !s.is_empty()).collect();
        if parts.len() <= 1 {
            path.to_string()
        } else {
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
    };
    CACHE.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() > 64 {
            m.clear();
        }
        m.insert((path.to_string(), key_w, key_s), result.clone());
    });
    result
}

/// Pre-compute wrapped button positions `(dx, dy, w)` within `max_w`; returns `(positions, total_height)`.
fn layout_buttons<const N: usize>(widths: &[f32; N], max_w: f32, gap_x: f32, row_h: f32, row_step: f32) -> ([(f32, f32, f32); N], f32) {
    let mut out = [(0.0, 0.0, 0.0); N];
    let mut bx = 0.0f32;
    let mut by = 0.0f32;
    for (slot, &raw_w) in out.iter_mut().zip(widths.iter()) {
        let w = raw_w.min(max_w);
        if bx > 0.0 && bx + w > max_w {
            bx = 0.0;
            by += row_step;
        }
        *slot = (bx, by, w);
        bx += w + gap_x;
    }
    let total_h = if N == 0 { 0.0 } else { by + row_h };
    (out, total_h)
}

#[derive(Clone, Copy)]
enum StarterKind {
    Hub(&'static str),
    AlphaFold(&'static str),
    Pdb(&'static str),
    Dataset(&'static str),
    Kaggle,
    Go(&'static str),
}

const WELCOME_STARTERS: [(&str, StarterKind, &str); 12] = [
    (mark("DeepMind Gemma 3 1B"), StarterKind::Hub("google/gemma-3-1b-it"), "https://huggingface.co/google/gemma-3-1b-it"),
    (mark("DeepMind AlphaFold p53"), StarterKind::AlphaFold("P04637"), "https://alphafold.ebi.ac.uk/entry/P04637"),
    (mark("DeepMind SigLIP"), StarterKind::Hub("google/siglip-base-patch16-224"), "https://huggingface.co/google/siglip-base-patch16-224"),
    (mark("DeepMind Flan-T5"), StarterKind::Hub("google/flan-t5-small"), "https://huggingface.co/google/flan-t5-small"),
    (mark("HF Qwen2.5-0.5B"), StarterKind::Hub("Qwen/Qwen2.5-0.5B-Instruct"), "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    (mark("HF SmolLM2-360M"), StarterKind::Hub("HuggingFaceTB/SmolLM2-360M-Instruct"), "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"),
    (mark("HF Whisper Tiny"), StarterKind::Hub("openai/whisper-tiny"), "https://huggingface.co/openai/whisper-tiny"),
    (mark("RCSB PDB 1UBQ"), StarterKind::Pdb("1UBQ"), "https://www.rcsb.org/structure/1UBQ"),
    (mark("HF Dataset · GSM8K"), StarterKind::Dataset("openai/gsm8k"), "https://huggingface.co/datasets/openai/gsm8k"),
    (mark("Open from Kaggle…"), StarterKind::Kaggle, "https://www.kaggle.com"),
    (mark("Model Zoo"), StarterKind::Go("Model zoo"), ""),
    (mark("1,041 Algorithms"), StarterKind::Go("Algorithms"), ""),
];

fn ready_links_for(view_name: &'static str) -> &'static [(&'static str, &'static str, &'static str)] {
    const AUDIO: &[(&str, &str, &str)] = &[
        (mark("HF Whisper Tiny"), "openai/whisper-tiny", "https://huggingface.co/openai/whisper-tiny"),
        (mark("DeepMind Gemma 3 1B"), "google/gemma-3-1b-it", "https://huggingface.co/google/gemma-3-1b-it"),
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    ];
    const VISION: &[(&str, &str, &str)] = &[
        (mark("DeepMind SigLIP"), "google/siglip-base-patch16-224", "https://huggingface.co/google/siglip-base-patch16-224"),
        (mark("DeepMind PaliGemma 2"), "google/paligemma2-3b-pt-224", "https://huggingface.co/google/paligemma2-3b-pt-224"),
        (mark("HF MiniLM Embeddings"), "sentence-transformers/all-MiniLM-L6-v2", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    ];
    const SEQ2SEQ: &[(&str, &str, &str)] = &[
        (mark("DeepMind Flan-T5"), "google/flan-t5-small", "https://huggingface.co/google/flan-t5-small"),
        (mark("DeepMind Gemma 3 1B"), "google/gemma-3-1b-it", "https://huggingface.co/google/gemma-3-1b-it"),
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    ];
    const GENERAL: &[(&str, &str, &str)] = &[
        (mark("DeepMind Gemma 3 1B"), "google/gemma-3-1b-it", "https://huggingface.co/google/gemma-3-1b-it"),
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
        (mark("HF SmolLM2-360M"), "HuggingFaceTB/SmolLM2-360M-Instruct", "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"),
        (mark("DeepMind Flan-T5"), "google/flan-t5-small", "https://huggingface.co/google/flan-t5-small"),
        (mark("DeepMind SigLIP"), "google/siglip-base-patch16-224", "https://huggingface.co/google/siglip-base-patch16-224"),
    ];
    match view_name {
        "Listen" | "Speak" | "Sound of the model" => AUDIO,
        "See" | "Generate" | "Encode" | "Embeddings" | "Embedding space" => VISION,
        "Text to text" => SEQ2SEQ,
        _ => GENERAL,
    }
}

impl Studio {
    /// Generate (if needed) and open the built-in instant <1 MB Qwen2 demo transformer.
    pub(crate) fn open_demo_model(&mut self) {
        match crate::demo_model::ensure() {
            Ok(dir) => {
                self.ctx.opening = Some(open(dir));
            }
            Err(e) => {
                self.ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
    }

    pub(crate) fn welcome(&mut self, ui: &mut Ui, r: Rect) {
        enum Act {
            OpenFile,
            DemoModel,
            Hub,
            HubRepo(&'static str),
            Kaggle,
            Workflow(usize),
            BioAlphaFold(&'static str),
            BioPdb(&'static str),
            DatasetHub(&'static str),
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
            let pad = if a.w < 460.0 { 16.0 } else { 24.0 };
            let col_w = 680.0f32.min((a.w - pad * 2.0).max(240.0)).min(a.w);
            let inner_w = col_w;
            let intro = tr_s("Open any AI model file or folder — or try the built-in instant demo to explore live chat, attention, quantisation, and 3-D views right away.");
            let intro_h = ui.paragraph_height(inner_w, intro, 14.0, Font::Regular);

            // Clean hero actions directly on the canvas: 1 primary CTA, 1 soft secondary, 1 borderless action.
            let open_l = tr_s("Open a model…");
            let demo_l = tr_s("Try Demo Model (Instant)");
            let hf = tr_s("Open from Hugging Face…");
            let primary_w = [(ui.button_width(open_l) + 6.0).max(142.0), ui.button_width(demo_l) + 4.0, ui.button_width(hf)];
            let (primary_pos, primary_h) = layout_buttons(&primary_w, inner_w, 10.0, 34.0, 42.0);

            // Ready Google DeepMind, Hugging Face, database, and workspace starter pills.
            let link_w: [f32; 12] = std::array::from_fn(|i| ui.text_width(tr_s(WELCOME_STARTERS[i].0), 12.0, Font::Medium) + 18.0);
            let (link_pos, link_h) = layout_buttons(&link_w, inner_w, 8.0, 26.0, 32.0);

            // Goal-driven 2x2 Guided Workflows grid ("What do you want to do?"), open on the canvas (no nested cards).
            let wf_cols = if inner_w >= 460.0 { 2 } else { 1 };
            let wgap = 14.0;
            let ww = if wf_cols == 2 { (inner_w - wgap) * 0.5 } else { inner_w };
            let mut max_sum_h = 28.0f32;
            for wf in super::workflows::WORKFLOWS {
                let sh = ui.paragraph_height((ww - 22.0).max(40.0), tr_s(wf.summary), 11.5, Font::Regular);
                max_sum_h = max_sum_h.max(sh);
            }
            let wf_card_h = (30.0 + max_sum_h + 10.0).ceil();
            let wf_rows: usize = if wf_cols == 2 { 2 } else { 4 };
            let wf_grid_h = wf_rows as f32 * wf_card_h + (wf_rows.saturating_sub(1)) as f32 * 6.0;
            let wf_h = 18.0 + 20.0 + wf_grid_h;

            let shown_local = local_models.len();
            let local_h = if shown_local == 0 { 0.0 } else { 20.0 + 24.0 + shown_local as f32 * 32.0 };
            let shown_recent = recent.len().min(5);
            let recent_h = if shown_recent == 0 { 0.0 } else { 20.0 + 24.0 + shown_recent as f32 * 32.0 };

            let content_h = 44.0 + intro_h + 18.0 + primary_h + 10.0 + 20.0 + 32.0 + wf_h + 20.0 + 22.0 + link_h + local_h + recent_h;
            let top_y = a.y + ((r.h - content_h) * 0.22).clamp(16.0, 64.0);
            let inner = Rect::new(a.x + (a.w - col_w).max(0.0) / 2.0, top_y, col_w, content_h);

            let title = tr_s("Look inside a model");
            let title_w = ui.text_width(title, 26.0, Font::Bold).min(inner.w - 26.0);
            ui.label(ui.at(inner, 0.0, title_w + 4.0, inner.y, 34.0), title, 26.0, Font::Bold, t.ink);
            crate::components::help::info(
                ui,
                ui.at(inner, title_w + 8.0, 16.0, inner.y + 9.0, 16.0),
                title,
                || {
                    "### Getting Started\n- **Open a model…**: Memory-maps local `GGUF`, `Safetensors`, `ONNX`, `PyTorch`, `MLX`, or `CoreML` files in milliseconds.\n- **Try Demo Model (Instant)**: Generates a real 4-layer Transformer (<1 MB) offline in 0.1 s so every view works right away.\n- **What do you want to do?**: Pick any goal to launch a step-by-step guided strip across the exact views you need.\n> Press `⌘K` anytime to jump to any tool by typing plain English, or `⌘V` to paste a Hugging Face URL.".into()
                },
            );
            let h = ui.paragraph(Rect::new(inner.x, inner.y + 42.0, inner.w, intro_h + 12.0), intro, 14.0, Font::Regular, t.ink2);
            let by = inner.y + 58.0 + h;
            let (p0, p1, p2) = (primary_pos[0], primary_pos[1], primary_pos[2]);
            if ui.button(ui.at(inner, p0.0, p0.2, by + p0.1, 34.0), open_l, ButtonKind::Primary) {
                act = Some(Act::OpenFile);
            }
            if ui.button(ui.at(inner, p1.0, p1.2, by + p1.1, 34.0), demo_l, ButtonKind::Normal) {
                act = Some(Act::DemoModel);
            }
            if ui.button(ui.at(inner, p2.0, p2.2, by + p2.1, 34.0), hf, ButtonKind::Ghost) {
                act = Some(Act::Hub);
            }
            let sub_y = by + primary_h + 10.0;
            ui.label(ui.at(inner, 0.0, inner.w, sub_y, 20.0), tr_s("Drop a model or .modeldive.json bundle, or press ⌘V to paste any Hugging Face URL"), 12.0, Font::Regular, t.muted);

            let mut y = sub_y + 32.0;
            ui.canvas.fill_rect(Rect::new(inner.x, y, inner.w, 1.0), t.border.with_alpha(0.45));
            y += 18.0;

            // Goal-driven "What do you want to do?" seamless 2x2 editorial grid (zero nested cards).
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr_s("What do you want to do?").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 20.0;
            for (idx, wf) in super::workflows::WORKFLOWS.iter().enumerate() {
                let col = if wf_cols == 2 { idx % 2 } else { 0 };
                let row = if wf_cols == 2 { idx / 2 } else { idx };
                let wr = ui.at(inner, col as f32 * (ww + wgap), ww, y + row as f32 * (wf_card_h + 6.0), wf_card_h);
                let whov = ui.hover(wr);
                if whov {
                    ui.canvas.fill_round_rect(wr, 7.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let rule_x = if ui.state.rtl { wr.right() - 2.0 } else { wr.x };
                ui.canvas.fill_round_rect(
                    Rect::new(rule_x, wr.y + 10.0, 2.0, (wr.h - 20.0).max(16.0)),
                    1.0,
                    if whov { t.series } else { t.border.with_alpha(0.55) },
                );
                let wt = tr_s(wf.title);
                let ws = tr_s(wf.summary);
                let tx = if ui.state.rtl { wr.x + 8.0 } else { wr.x + 12.0 };
                let tw = (wr.w - 22.0).max(20.0);
                let l1 = Rect::new(tx, wr.y + 8.0, tw, 19.0);
                let l2 = Rect::new(tx, wr.y + 29.0, tw, (wr.h - 36.0).max(20.0));
                ui.canvas.push_clip(l1);
                ui.label(l1, wt, 13.0, Font::Medium, if whov { t.series_strong } else { t.ink });
                ui.canvas.pop_clip();
                ui.canvas.push_clip(l2);
                ui.paragraph(l2, ws, 11.5, Font::Regular, t.muted);
                ui.canvas.pop_clip();
                if ui.clicked(wr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, wr, wt, false) {
                    act = Some(Act::Workflow(idx));
                }
            }
            y += wf_grid_h + 20.0;

            // Ready Google DeepMind, Hugging Face, database & workspace starter pills (small rounded edges).
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr_s("Ready links & instant demos").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 22.0;
            for (&(raw_label, kind, tip), &(lx, ly, lw)) in WELCOME_STARTERS.iter().zip(&link_pos) {
                let label = tr_s(raw_label);
                let lr = ui.at(inner, lx, lw, y + ly, 26.0);
                let lhov = ui.hover(lr);
                ui.canvas.fill_round_rect(lr, 6.0, if lhov { t.series.with_alpha(0.16) } else { t.wash });
                if lhov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    if !tip.is_empty() {
                        ui.tooltip(lr, tip);
                    }
                }
                ui.label_center(lr, label, 12.0, Font::Medium, if lhov { t.series_strong } else { t.ink2 });
                if ui.clicked(lr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, lr, label, false) {
                    act = Some(match kind {
                        StarterKind::Hub(repo) => Act::HubRepo(repo),
                        StarterKind::AlphaFold(acc) => Act::BioAlphaFold(acc),
                        StarterKind::Pdb(pdb_id) => Act::BioPdb(pdb_id),
                        StarterKind::Dataset(ds) => Act::DatasetHub(ds),
                        StarterKind::Kaggle => Act::Kaggle,
                        StarterKind::Go(target) => Act::Go(target),
                    });
                }
            }
            y += link_h;

            // Auto-discovered Ollama / LM Studio / Hugging Face models already on this computer.
            if shown_local > 0 {
                y += 16.0;
                ui.canvas.fill_rect(Rect::new(inner.x, y, inner.w, 1.0), t.border.with_alpha(0.45));
                y += 16.0;
                ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr_s("Found on this computer").to_uppercase(), 10.5, Font::Bold, t.muted);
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
                if shown_local == 0 {
                    ui.canvas.fill_rect(Rect::new(inner.x, y, inner.w, 1.0), t.border.with_alpha(0.45));
                    y += 16.0;
                }
                ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr_s("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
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
            (y + 24.0 - a.y).max(0.0)
        });
        match act {
            Some(Act::OpenFile) => modeldive_ui::request_open(true),
            Some(Act::DemoModel) => self.open_demo_model(),
            Some(Act::Hub) => self.open_hub(""),
            Some(Act::HubRepo(repo)) => self.open_hub(repo),
            Some(Act::Kaggle) => self.open_kaggle_browser(""),
            Some(Act::Workflow(idx)) => self.start_workflow(idx),
            Some(Act::BioAlphaFold(acc)) => {
                self.go(Target {
                    view: "Bioinformatics".into(),
                    action: Some(("alphafold".into(), modeldive_core::obj! { "uniprot" => acc })),
                    ..Default::default()
                });
            }
            Some(Act::BioPdb(pdb_id)) => {
                self.go(Target {
                    view: "Bioinformatics".into(),
                    action: Some(("pdb".into(), modeldive_core::obj! { "pdb_id" => pdb_id })),
                    ..Default::default()
                });
            }
            Some(Act::DatasetHub(ds)) => {
                self.go(Target {
                    view: "Datasets".into(),
                    action: Some(("open".into(), modeldive_core::obj! { "path" => format!("hf://datasets/{ds}") })),
                    ..Default::default()
                });
            }
            Some(Act::Go(target)) => self.go(Target { view: target.into(), ..Default::default() }),
            Some(Act::OpenRecent(raw)) => self.ctx.opening = Some(open(PathBuf::from(raw))),
            None => {}
        }
    }

    /// Shown when the user opens a model-only view while no model is loaded yet — offers a 1-click
    /// instant built-in Demo Model and view-tailored Hugging Face & Google DeepMind links so every
    /// deep interpretability & training view works effortlessly.
    pub(crate) fn model_needed(&mut self, ui: &mut Ui, r: Rect, name: &'static str, hint: &'static str) {
        enum Act {
            DemoModel,
            OpenFile,
            Hub,
            HubRepo(&'static str),
            Kaggle,
            Zoo,
            OpenRecent(String),
        }
        let t = ui.theme.clone();
        let body = crate::components::header::header(ui, r, tr_s(name), tr_s(hint));
        let recent = clean_recent(&self.ctx.recent);
        let ready = ready_links_for(name);
        let mut act: Option<Act> = None;
        ui.scroll(modeldive_ui::id("model-needed-scroll"), body, |ui, a| {
            let inner_w = 660.0f32.min(a.w).max(200.0);
            let inner = ui.at(a, 0.0, inner_w, a.y + 4.0, a.h);
            let desc = tr_s("Try this view immediately with ModelDive's built-in tiny Transformer (<1 MB, instant & offline), or open any local or Hugging Face model.");
            let desc_h = ui.paragraph_height(inner_w, desc, 13.5, Font::Regular);

            let demo_l = tr_s("Load built-in demo model (Instant)");
            let open_l = tr_s("Open a model…");
            let hf = tr_s("Open from Hugging Face…");
            let kg = tr_s("Open from Kaggle…");
            let zoo = tr_s("Model zoo");
            let btn_w = [
                (ui.button_width(demo_l) + 6.0).max(180.0),
                (ui.button_width(open_l) + 4.0).max(132.0),
                ui.button_width(hf),
                ui.button_width(kg),
                ui.button_width(zoo),
            ];
            let (btn_pos, btn_h) = layout_buttons(&btn_w, inner_w, 8.0, 32.0, 38.0);
            let shown_recent = recent.len().min(4);
            ui.label(
                Rect::new(inner.x, inner.y, inner.w, 24.0),
                &lang::trf("Open a model to use {}", &[&tr_s(name)]),
                17.0,
                Font::Bold,
                t.ink,
            );
            let h = ui.paragraph(Rect::new(inner.x, inner.y + 32.0, inner.w, desc_h + 12.0), desc, 13.5, Font::Regular, t.ink2);
            let by = inner.y + 46.0 + h;
            if ui.button(ui.at(inner, btn_pos[0].0, btn_pos[0].2, by + btn_pos[0].1, 32.0), demo_l, ButtonKind::Primary) {
                act = Some(Act::DemoModel);
            }
            if ui.button(ui.at(inner, btn_pos[1].0, btn_pos[1].2, by + btn_pos[1].1, 32.0), open_l, ButtonKind::Normal) {
                act = Some(Act::OpenFile);
            }
            if ui.button(ui.at(inner, btn_pos[2].0, btn_pos[2].2, by + btn_pos[2].1, 32.0), hf, ButtonKind::Ghost) {
                act = Some(Act::Hub);
            }
            if ui.button(ui.at(inner, btn_pos[3].0, btn_pos[3].2, by + btn_pos[3].1, 32.0), kg, ButtonKind::Ghost) {
                act = Some(Act::Kaggle);
            }
            if ui.button(ui.at(inner, btn_pos[4].0, btn_pos[4].2, by + btn_pos[4].1, 32.0), zoo, ButtonKind::Ghost) {
                act = Some(Act::Zoo);
            }
            let mut y = by + btn_h + 20.0;

            // View-tailored ready Hugging Face & Google DeepMind starter pills (small rounded edges).
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr_s("Ready Hugging Face & DeepMind links").to_uppercase(), 10.5, Font::Bold, t.muted);
            y += 22.0;
            let mut px = 0.0f32;
            let mut py = y;
            for &(raw_label, repo, tip) in ready {
                let label = tr_s(raw_label);
                let pw = (ui.text_width(label, 12.0, Font::Medium) + 18.0).min(inner_w);
                if px > 0.0 && px + pw > inner_w {
                    px = 0.0;
                    py += 32.0;
                }
                let pr = ui.at(inner, px, pw, py, 26.0);
                let hov = ui.hover(pr);
                ui.canvas.fill_round_rect(pr, 6.0, if hov { t.series.with_alpha(0.16) } else { t.wash });
                if hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                    ui.tooltip(pr, tip);
                }
                ui.label_center(pr, label, 12.0, Font::Medium, if hov { t.series_strong } else { t.ink2 });
                if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, label, false) {
                    act = Some(Act::HubRepo(repo));
                }
                px += pw + 8.0;
            }
            y = py + 26.0 + 20.0;

            if shown_recent > 0 {
                ui.canvas.fill_rect(Rect::new(inner.x, y, inner.w, 1.0), t.border.with_alpha(0.45));
                y += 16.0;
                ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr_s("Recent").to_uppercase(), 10.5, Font::Bold, t.muted);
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
            (y + 16.0 - a.y).max(0.0)
        });
        match act {
            Some(Act::DemoModel) => self.open_demo_model(),
            Some(Act::OpenFile) => modeldive_ui::request_open(true),
            Some(Act::Hub) => self.open_hub(""),
            Some(Act::HubRepo(repo)) => self.open_hub(repo),
            Some(Act::Kaggle) => self.open_kaggle_browser(""),
            Some(Act::Zoo) => self.go(Target { view: "Model zoo".into(), ..Default::default() }),
            Some(Act::OpenRecent(raw)) => self.ctx.opening = Some(open(PathBuf::from(raw))),
            None => {}
        }
    }
}
