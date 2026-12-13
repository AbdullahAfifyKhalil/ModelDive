//! What the window shows before a model is open: a structured, visually clear Welcome/Home screen
//! with distinct elevated cards, an unmistakable "Start here" learning path, color-coded goal
//! cards, and strict single-line horizontally scrollable starter strips — plus an instant-demo
//! prompt whenever the user opens a model-only view with no model loaded.
use std::path::PathBuf;

use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use crate::components::learn;
use crate::lang::{self, mark, tr, tr_s, trf};
use crate::settings::{Experience, UserGoal, WorkspaceModule};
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
    let result = if ui.text_width(path, 11.5, Font::Regular) <= max_w {
        path.to_string()
    } else {
        let sep = if path.contains('\\') && !path.contains('/') { '\\' } else { '/' };
        let parts: Vec<&str> = path.split(sep).filter(|s| !s.is_empty()).collect();
        if parts.len() <= 1 {
            path.to_string()
        } else {
            let mut best = format!("…{sep}{}", parts[parts.len() - 1]);
            for take in 2..=parts.len().min(3) {
                let cand = format!("…{sep}{}", parts[parts.len() - take..].join(&sep.to_string()));
                if ui.text_width(&cand, 11.5, Font::Regular) <= max_w {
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

/// Short format tag and accent color for a recent model path so file kinds stand out at a glance.
fn recent_tag(path: &str, palette: &[Color; 8], series: Color) -> (&'static str, Color) {
    let low = path.to_ascii_lowercase();
    if low.ends_with(".gguf") {
        ("GGUF", series)
    } else if low.ends_with(".onnx") {
        ("ONNX", palette[2])
    } else if low.ends_with(".safetensors") {
        ("SAFE", palette[3])
    } else if low.ends_with(".pt") || low.ends_with(".pth") || low.ends_with(".bin") {
        ("PT", palette[1])
    } else if low.ends_with(".mlpackage") || low.ends_with(".mlmodel") {
        ("CoreML", palette[4])
    } else {
        ("MODEL", palette[0])
    }
}

/// Pure-vector icon badge for each workflow card (zero font-glyph/emoji dependency across OSes).
fn draw_workflow_icon(c: &mut Canvas, r: Rect, wf_idx: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    match wf_idx % 6 {
        0 => {
            // Eye / live neural trace
            c.stroke_circle(cx, cy, 3.0, 1.5, col);
            c.polyline(&[(cx - 7.0, cy), (cx - 3.5, cy - 4.2), (cx, cy - 5.0), (cx + 3.5, cy - 4.2), (cx + 7.0, cy)], 1.4, col);
            c.polyline(&[(cx - 7.0, cy), (cx - 3.5, cy + 4.2), (cx, cy + 5.0), (cx + 3.5, cy + 4.2), (cx + 7.0, cy)], 1.4, col);
        }
        1 => {
            // Math wave / gradient curve ("Learn ML math & algorithms visually")
            c.polyline(&[(cx - 6.5, cy + 3.5), (cx - 3.0, cy - 4.0), (cx + 0.5, cy + 3.0), (cx + 3.5, cy - 3.0), (cx + 6.5, cy + 1.0)], 1.5, col);
        }
        2 => {
            // Compress / quantise sliders ("Shrink a model for my computer")
            c.line(cx - 6.0, cy - 3.5, cx + 6.0, cy - 3.5, 1.4, col);
            c.fill_circle(cx - 2.0, cy - 3.5, 2.2, col);
            c.line(cx - 6.0, cy + 3.5, cx + 6.0, cy + 3.5, 1.4, col);
            c.fill_circle(cx + 2.5, cy + 3.5, 2.2, col);
        }
        3 => {
            // Magnifier / debug trace ("Find why a model got it wrong")
            c.stroke_circle(cx - 1.5, cy - 1.5, 4.5, 1.5, col);
            c.line(cx + 2.0, cy + 2.0, cx + 6.2, cy + 6.2, 1.7, col);
        }
        4 => {
            // Fine-tune / rising trend
            c.polyline(&[(cx - 6.0, cy + 4.5), (cx - 1.5, cy + 1.0), (cx + 1.5, cy + 2.5), (cx + 6.0, cy - 4.0)], 1.5, col);
            c.fill_circle(cx + 6.0, cy - 4.0, 2.0, col);
        }
        _ => {
            // Bio / 3-D helix nodes
            c.stroke_circle(cx - 3.5, cy - 3.5, 2.3, 1.4, col);
            c.stroke_circle(cx + 3.5, cy + 3.5, 2.3, 1.4, col);
            c.line(cx - 1.8, cy - 1.8, cx + 1.8, cy + 1.8, 1.4, col);
            c.fill_circle(cx + 3.5, cy - 3.5, 2.0, col);
            c.fill_circle(cx - 3.5, cy + 3.5, 2.0, col);
        }
    }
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

impl StarterKind {
    fn accent(self, palette: &[Color; 8], series: Color) -> Color {
        match self {
            StarterKind::Go("Tutorial") | StarterKind::Go("Algorithms") => series,
            StarterKind::Hub(_) | StarterKind::Dataset(_) => palette[2],
            StarterKind::AlphaFold(_) | StarterKind::Pdb(_) => palette[3],
            StarterKind::Kaggle | StarterKind::Go(_) => palette[1],
        }
    }
}

const SIMPLE_STARTERS: [(&str, StarterKind, &str); 6] = [
    (mark("Interactive Tutorial"), StarterKind::Go("Tutorial"), ""),
    (mark("1,041 Algorithms"), StarterKind::Go("Algorithms"), ""),
    (mark("HF Qwen2.5-0.5B"), StarterKind::Hub("Qwen/Qwen2.5-0.5B-Instruct"), "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    (mark("DeepMind AlphaFold p53"), StarterKind::AlphaFold("P04637"), "https://alphafold.ebi.ac.uk/entry/P04637"),
    (mark("Open from Kaggle…"), StarterKind::Kaggle, "https://www.kaggle.com"),
    (mark("Model Zoo"), StarterKind::Go("Model zoo"), ""),
];

const WELCOME_STARTERS: [(&str, StarterKind, &str); 12] = [
    (mark("HF Qwen2.5-0.5B"), StarterKind::Hub("Qwen/Qwen2.5-0.5B-Instruct"), "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    (mark("DeepMind AlphaFold p53"), StarterKind::AlphaFold("P04637"), "https://alphafold.ebi.ac.uk/entry/P04637"),
    (mark("DeepMind SigLIP"), StarterKind::Hub("google/siglip-base-patch16-224"), "https://huggingface.co/google/siglip-base-patch16-224"),
    (mark("DeepMind Flan-T5"), StarterKind::Hub("google/flan-t5-small"), "https://huggingface.co/google/flan-t5-small"),
    (mark("HF SmolLM2-360M"), StarterKind::Hub("HuggingFaceTB/SmolLM2-360M-Instruct"), "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"),
    (mark("HF MiniLM Embeddings"), StarterKind::Hub("sentence-transformers/all-MiniLM-L6-v2"), "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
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
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
        (mark("HF SmolLM2-360M"), "HuggingFaceTB/SmolLM2-360M-Instruct", "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"),
    ];
    const VISION: &[(&str, &str, &str)] = &[
        (mark("DeepMind SigLIP"), "google/siglip-base-patch16-224", "https://huggingface.co/google/siglip-base-patch16-224"),
        (mark("Google ViT Base"), "google/vit-base-patch16-224", "https://huggingface.co/google/vit-base-patch16-224"),
        (mark("HF MiniLM Embeddings"), "sentence-transformers/all-MiniLM-L6-v2", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
    ];
    const SEQ2SEQ: &[(&str, &str, &str)] = &[
        (mark("DeepMind Flan-T5"), "google/flan-t5-small", "https://huggingface.co/google/flan-t5-small"),
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
        (mark("HF SmolLM2-360M"), "HuggingFaceTB/SmolLM2-360M-Instruct", "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"),
    ];
    const GENERAL: &[(&str, &str, &str)] = &[
        (mark("HF Qwen2.5-0.5B"), "Qwen/Qwen2.5-0.5B-Instruct", "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"),
        (mark("HF SmolLM2-360M"), "HuggingFaceTB/SmolLM2-360M-Instruct", "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct"),
        (mark("DeepMind Flan-T5"), "google/flan-t5-small", "https://huggingface.co/google/flan-t5-small"),
        (mark("DeepMind SigLIP"), "google/siglip-base-patch16-224", "https://huggingface.co/google/siglip-base-patch16-224"),
        (mark("HF MiniLM Embeddings"), "sentence-transformers/all-MiniLM-L6-v2", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
    ];
    match view_name {
        "Listen" | "Speak" | "Sound of the model" => AUDIO,
        "See" | "Generate" | "Encode" | "Embeddings" | "Embedding space" => VISION,
        "Text to text" => SEQ2SEQ,
        _ => GENERAL,
    }
}

impl Studio {
    /// Generate (if needed) and open the built-in instant <1 MB Qwen2 demo transformer off the UI thread.
    pub(crate) fn open_demo_model(&mut self) {
        self.ctx.opening = Some(crate::open_demo());
    }

    pub(crate) fn welcome(&mut self, ui: &mut Ui, r: Rect) {
        enum Act {
            OpenFile,
            DemoModel,
            Hub,
            HubRepo(&'static str),
            Kaggle,
            Workflow(usize),
            Lesson(&'static str, bool),
            Personalise,
            BioAlphaFold(&'static str),
            BioPdb(&'static str),
            DatasetHub(&'static str),
            Go(&'static str),
            OpenRecent(String),
        }
        let advanced = self.ctx.settings.is_advanced();
        // Start a quiet one-time background scan of local Ollama / LM Studio / Hugging Face models
        // when Advanced mode is active (never during snapshots, probes, or tests).
        if advanced
            && !self.welcome_zoo_started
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
        let exp = self.ctx.settings.experience;
        let goal = self.ctx.settings.goal;
        let has_learn = self.ctx.settings.has_module(WorkspaceModule::Learn);
        let has_bio = self.ctx.settings.has_module(WorkspaceModule::Bio);
        let has_ai_tools = self.ctx.settings.has_module(WorkspaceModule::Run)
            || self.ctx.settings.has_module(WorkspaceModule::Inspect)
            || self.ctx.settings.has_module(WorkspaceModule::Build);
        let beginner_first = matches!(exp, Experience::Beginner | Experience::Learner) || goal == UserGoal::LearnAi;
        let show_learning_path = !advanced && has_learn && beginner_first;
        let recent_limit = self.ctx.settings.recent_limit;
        let lessons_done = learn::completed_count(&self.ctx.settings);
        let lesson_flags: [bool; 5] = std::array::from_fn(|i| self.ctx.settings.lesson_done(learn::LEARNING_PATH[i].id));
        let next_lesson = lesson_flags.iter().position(|&d| !d);
        let ordered_wf = super::workflows::ordered_for(exp, goal);
        let wf_shown_count = if advanced { ordered_wf.len() } else { 4 };

        let recent = clean_recent(&self.ctx.recent);
        let local_models: Vec<(String, String, String, String)> = if advanced {
            self.welcome_zoo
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
                .collect()
        } else {
            Vec::new()
        };

        // Curated starter pills (tailored to active modules in Simple, full 12 in Advanced).
        let starters: Vec<(&'static str, StarterKind, &'static str)> = if advanced {
            WELCOME_STARTERS.to_vec()
        } else {
            let mut picked: Vec<_> = SIMPLE_STARTERS
                .iter()
                .copied()
                .filter(|&(_, kind, _)| match kind {
                    StarterKind::AlphaFold(_) | StarterKind::Pdb(_) => has_bio,
                    StarterKind::Go("Tutorial") | StarterKind::Go("Algorithms") => has_learn,
                    StarterKind::Hub(_) | StarterKind::Go("Model zoo") => has_ai_tools || has_learn,
                    StarterKind::Dataset(_) | StarterKind::Kaggle => has_bio || has_ai_tools,
                    _ => true,
                })
                .collect();
            if has_bio && !picked.iter().any(|p| matches!(p.1, StarterKind::Pdb(_))) {
                picked.push((mark("RCSB PDB 1UBQ"), StarterKind::Pdb("1UBQ"), "https://www.rcsb.org/structure/1UBQ"));
            }
            if picked.len() < 3 {
                SIMPLE_STARTERS.to_vec()
            } else {
                picked
            }
        };

        let mut act: Option<Act> = None;
        ui.scroll(id("welcome-scroll"), r, |ui, a| {
            let pad = if a.w < 460.0 { 14.0 } else { 22.0 };
            let col_w = 740.0f32.min((a.w - pad * 2.0).max(240.0)).min(a.w);
            let x0 = a.x + (a.w - col_w).max(0.0) * 0.5;
            let mut y = a.y + if a.w < 460.0 { 12.0 } else { 18.0 };

            // =========================================================================
            // 1. HERO ACTION CARD — unmistakable soft-tinted starting point
            // =========================================================================
            let hero_pad = if col_w < 420.0 { 14.0 } else { 20.0 };
            let hero_inner_w = (col_w - hero_pad * 2.0).max(160.0);
            let hero_title = if beginner_first && !advanced {
                tr_s("Understand AI from the inside out")
            } else {
                tr_s("Look inside a model")
            };
            let intro = if beginner_first && !advanced {
                tr_s("Start in seconds with the built-in offline Demo AI — watch how words become tokens, see live predictions, and explore 100+ visual ML lessons with zero setup.")
            } else {
                tr_s("Open any AI model file or folder — or try the built-in instant demo to explore live chat, attention, quantisation, and 3-D views right away.")
            };
            let intro_lines = ui.text.wrap(intro, hero_inner_w, 13.5, Font::Regular, ui.canvas.scale);
            let intro_lh = 13.5 * 1.5;
            let intro_h = intro_lines.len().max(1) as f32 * intro_lh;
            let hero_h = 16.0 + 32.0 + 6.0 + intro_h + 14.0 + 34.0 + 10.0 + 18.0 + 14.0;
            let hero_card = Rect::new(x0, y, col_w, hero_h);
            let hero_bg = if t.dark {
                Color::hex(0x131b29)
            } else {
                Color::hex(0xf3f7ff)
            };
            ui.canvas.fill_round_rect(hero_card, 14.0, hero_bg);
            ui.canvas.stroke_round_rect(
                hero_card,
                14.0,
                1.0,
                t.series.with_alpha(if t.dark { 0.30 } else { 0.22 }),
            );
            let h_in = Rect::new(hero_card.x + hero_pad, hero_card.y + 16.0, hero_inner_w, hero_h - 30.0);

            // Hero header row: bold title + info ? + quiet trailing Personalise pill.
            let pers_lbl = tr("Personalise");
            let pers_w = (ui.text_width(&pers_lbl, 11.5, Font::Medium) + 20.0).clamp(76.0, 148.0);
            let show_pers = h_in.w >= 360.0;
            let max_title_w = (h_in.w - 26.0 - if show_pers { pers_w + 10.0 } else { 0.0 }).max(110.0);
            let title_size = if col_w < 420.0 { 19.5 } else { 22.5 };
            let title_w = ui.text_width(hero_title, title_size, Font::Bold).min(max_title_w);
            ui.label(ui.at(h_in, 0.0, title_w + 4.0, h_in.y, 30.0), hero_title, title_size, Font::Bold, t.ink);
            crate::components::help::info(
                ui,
                ui.at(h_in, title_w + 8.0, 16.0, h_in.y + 7.0, 16.0),
                hero_title,
                || {
                    lang::shortcuts(&lang::tr(
                        "### Getting Started\n- **Open a model…**: Memory-maps local `GGUF`, `Safetensors`, `ONNX`, `PyTorch`, `MLX`, or `CoreML` files in milliseconds.\n- **Try Demo Model (Instant)**: Generates a real 4-layer Transformer (<1 MB) offline in 0.1 s so every view works right away.\n- **What do you want to do?**: Pick any goal to launch a step-by-step guided strip across the exact views you need.\n> Press `⌘K` anytime to jump to any tool by typing plain English, or `⌘V` to paste a Hugging Face URL.",
                    ))
                },
            );
            if show_pers {
                let pr = ui.at(h_in, h_in.w - pers_w, pers_w, h_in.y + 2.0, 26.0);
                let phov = ui.hover(pr);
                ui.canvas.fill_round_rect(pr, 7.0, if phov { t.series.with_alpha(0.16) } else { t.page });
                ui.canvas.stroke_round_rect(pr, 7.0, 1.0, if phov { t.series.with_alpha(0.55) } else { t.border });
                if phov {
                    ui.set_cursor(Cursor::Hand);
                    ui.tooltip(pr, trf("Current profile: {} · {} — click to re-run setup", &[&tr(exp.short()), &tr(goal.short())]));
                }
                ui.label_center(pr, &pers_lbl, 11.5, Font::Medium, if phov { t.series_strong } else { t.ink2 });
                if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, &pers_lbl, false) {
                    act = Some(Act::Personalise);
                }
            }

            // Breathable subtitle with comfortable 1.5x line height.
            let sub_top = h_in.y + 38.0;
            for (i, line) in intro_lines.iter().enumerate() {
                ui.label(Rect::new(h_in.x, sub_top + i as f32 * intro_lh, h_in.w, intro_lh), line, 13.5, Font::Regular, t.ink2);
            }

            // Single-line horizontally scrollable primary action strip (never wraps onto 2 lines).
            let by = sub_top + intro_h + 14.0;
            let open_l = tr_s("Open a model…");
            let demo_l = tr_s("Try Demo Model (Instant)");
            let hf = tr_s("Open from Hugging Face…");
            let kg = tr_s("Open from Kaggle…");
            let hero_btns: [(&str, ButtonKind, u8); 4] = if beginner_first && !advanced {
                [(demo_l, ButtonKind::Primary, 0), (open_l, ButtonKind::Normal, 1), (hf, ButtonKind::Ghost, 2), (kg, ButtonKind::Ghost, 3)]
            } else {
                [(open_l, ButtonKind::Primary, 1), (demo_l, ButtonKind::Normal, 0), (hf, ButtonKind::Ghost, 2), (kg, ButtonKind::Ghost, 3)]
            };
            let hero_widths: [f32; 4] = [
                (ui.button_width(hero_btns[0].0) + 8.0).max(152.0),
                (ui.button_width(hero_btns[1].0) + 4.0).max(124.0),
                ui.button_width(hero_btns[2].0) + 2.0,
                ui.button_width(hero_btns[3].0) + 2.0,
            ];
            let hero_total_w = hero_widths.iter().sum::<f32>() + 24.0;
            let btn_strip_r = Rect::new(h_in.x, by, h_in.w, 34.0);
            crate::components::hstrip(ui, id("welcome-hero-btns"), btn_strip_r, hero_total_w, hero_bg, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for (i, &(lbl, kind, tag)) in hero_btns.iter().enumerate() {
                    let w = hero_widths[i];
                    let br = ui.at(sr, ox - sx, w, sr.y, 34.0);
                    if ui.button(br, lbl, kind) {
                        act = Some(match tag {
                            0 => Act::DemoModel,
                            1 => Act::OpenFile,
                            2 => Act::Hub,
                            _ => Act::Kaggle,
                        });
                    }
                    ox += w + 8.0;
                }
            });

            let tip_y = by + 44.0;
            ui.label(
                ui.at(h_in, 0.0, h_in.w, tip_y, 18.0),
                &lang::shortcuts(tr_s("Drop a model or .modeldive.json bundle, or press ⌘V to paste any Hugging Face URL")),
                11.5,
                Font::Regular,
                t.muted,
            );
            y += hero_h + 18.0;

            // =========================================================================
            // 2. STEP-BY-STEP LEARNING PATH CARD — clear visual separation & "Start →"
            // =========================================================================
            if show_learning_path {
                let row_h = 48.0;
                let row_gap = 5.0;
                let n_steps = learn::LEARNING_PATH.len();
                let card_h = 16.0 + 24.0 + 8.0 + 5.0 + 12.0 + n_steps as f32 * row_h + (n_steps.saturating_sub(1)) as f32 * row_gap + 14.0;
                let card = Rect::new(x0, y, col_w, card_h);
                let card_bg = if t.dark { Color::hex(0x141923) } else { t.page };
                ui.canvas.fill_round_rect(card, 14.0, card_bg);
                ui.canvas.stroke_round_rect(card, 14.0, 1.0, t.border);

                let hdr_y = card.y + 16.0;
                let hdr_lbl = tr("Start learning ML & AI — step by step");
                let prog_lbl = trf("{} / {} completed", &[&lessons_done, &n_steps]);
                let prog_w = ui.text_width(&prog_lbl, 11.5, Font::Bold) + 18.0;
                ui.label(ui.at(card, 18.0, (card.w - prog_w - 42.0).max(80.0), hdr_y, 22.0), &hdr_lbl, 14.0, Font::Bold, t.ink);
                let prog_col = if lessons_done == n_steps { t.good } else { t.series_strong };
                let prog_pill = ui.at(card, card.w - prog_w - 18.0, prog_w, hdr_y, 22.0);
                ui.canvas.fill_round_rect(prog_pill, 11.0, prog_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                ui.label_center(prog_pill, &prog_lbl, 11.5, Font::Bold, prog_col);

                // Clean slim progress track.
                let bar = Rect::new(card.x + 18.0, hdr_y + 29.0, (card.w - 36.0).max(40.0), 5.0);
                ui.canvas.fill_round_rect(bar, 2.5, t.wash);
                let fill_k = lessons_done as f32 / n_steps as f32;
                if fill_k > 0.0 {
                    ui.canvas.fill_round_rect(ui.at(bar, 0.0, bar.w * fill_k, bar.y, bar.h), 2.5, t.good);
                }

                let mut ly = bar.bottom() + 12.0;
                let arrow_s = if ui.state.rtl { "←" } else { "→" };
                for (i, lesson) in learn::LEARNING_PATH.iter().enumerate() {
                    let done = lesson_flags[i];
                    let is_next = next_lesson == Some(i);
                    let row = Rect::new(card.x + 12.0, ly, card.w - 24.0, row_h);
                    let hov = ui.hover(row);
                    if is_next {
                        ui.canvas.fill_round_rect(row, 9.0, t.series.with_alpha(if hov { if t.dark { 0.22 } else { 0.13 } } else if t.dark { 0.15 } else { 0.075 }));
                        ui.canvas.stroke_round_rect(row, 9.0, 1.0, t.series.with_alpha(if hov { 0.60 } else { 0.36 }));
                    } else if hov {
                        ui.canvas.fill_round_rect(row, 9.0, t.wash);
                        ui.canvas.stroke_round_rect(row, 9.0, 1.0, t.border.with_alpha(0.75));
                    } else {
                        ui.canvas.fill_round_rect(row, 9.0, t.surface.with_alpha(if t.dark { 0.55 } else { 0.65 }));
                        ui.canvas.stroke_round_rect(row, 9.0, 1.0, t.border.with_alpha(0.50));
                    }
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }

                    // Leading step badge (24x24): solid blue for next step, green check for done, calm circle for upcoming.
                    let badge = ui.at(row, 11.0, 24.0, row.y + (row.h - 24.0) * 0.5, 24.0);
                    let bcx = badge.x + 12.0;
                    let bcy = badge.y + 12.0;
                    if done {
                        ui.canvas.fill_circle(bcx, bcy, 11.0, t.good.with_alpha(if t.dark { 0.26 } else { 0.16 }));
                        ui.canvas.polyline(&[(bcx - 4.0, bcy + 0.3), (bcx - 0.8, bcy + 3.6), (bcx + 4.4, bcy - 3.0)], 1.7, t.good);
                    } else if is_next {
                        ui.canvas.fill_circle(bcx, bcy, 11.0, t.series);
                        ui.label_center(badge, &lesson.step.to_string(), 11.0, Font::Bold, Color::WHITE);
                    } else {
                        ui.canvas.fill_circle(bcx, bcy, 11.0, card_bg);
                        ui.canvas.stroke_circle(bcx, bcy, 11.0, 1.1, t.border);
                        ui.label_center(badge, &lesson.step.to_string(), 11.0, Font::Bold, t.muted);
                    }

                    // Trailing cue: prominent "Start →" pill on active next step, green "Done" pill on completed, chevron on upcoming.
                    let trail_w = if is_next {
                        let lbl = format!("{} {arrow_s}", if i == 0 { tr("Start") } else { tr("Continue") });
                        let pw = (ui.text_width(&lbl, 11.5, Font::Bold) + 18.0).clamp(68.0, 114.0);
                        if row.w > 260.0 {
                            let pr = ui.at(row, row.w - pw - 10.0, pw, row.y + (row.h - 24.0) * 0.5, 24.0);
                            ui.canvas.fill_round_rect(pr, 7.0, t.series);
                            ui.label_center(pr, &lbl, 11.5, Font::Bold, Color::WHITE);
                            pw + 18.0
                        } else {
                            14.0
                        }
                    } else if done {
                        let lbl = tr("Done");
                        let pw = (ui.text_width(&lbl, 11.0, Font::Bold) + 16.0).clamp(48.0, 88.0);
                        if row.w > 240.0 {
                            let pr = ui.at(row, row.w - pw - 10.0, pw, row.y + (row.h - 22.0) * 0.5, 22.0);
                            ui.canvas.fill_round_rect(pr, 11.0, t.good.with_alpha(if t.dark { 0.22 } else { 0.14 }));
                            ui.label_center(pr, &lbl, 11.0, Font::Bold, t.good);
                            pw + 18.0
                        } else {
                            14.0
                        }
                    } else {
                        let ch_r = ui.at(row, row.w - 24.0, 14.0, row.y + (row.h - 14.0) * 0.5, 14.0);
                        let ccx = ch_r.x + 7.0;
                        let ccy = ch_r.y + 7.0;
                        let ccol = if hov { t.ink } else { t.muted.with_alpha(0.65) };
                        if ui.state.rtl {
                            ui.canvas.line(ccx + 2.0, ccy - 3.8, ccx - 2.0, ccy, 1.4, ccol);
                            ui.canvas.line(ccx - 2.0, ccy, ccx + 2.0, ccy + 3.8, 1.4, ccol);
                        } else {
                            ui.canvas.line(ccx - 2.0, ccy - 3.8, ccx + 2.0, ccy, 1.4, ccol);
                            ui.canvas.line(ccx + 2.0, ccy, ccx - 2.0, ccy + 3.8, 1.4, ccol);
                        }
                        30.0
                    };

                    // Crisp 2-line step typography: bold title on top, calm clear explanation underneath.
                    let text_w = (row.w - 44.0 - trail_w).max(60.0);
                    let ltitle = tr(lesson.title);
                    let lsum = tr(lesson.summary);
                    let r_title = ui.at(row, 44.0, text_w, row.y + 6.0, 18.0);
                    let r_sum = ui.at(row, 44.0, text_w, row.y + 25.0, 17.0);
                    ui.canvas.push_clip(r_title);
                    ui.label(
                        r_title,
                        &ltitle,
                        13.0,
                        if is_next { Font::Bold } else { Font::Medium },
                        if done { t.ink2 } else { t.ink },
                    );
                    ui.canvas.pop_clip();
                    ui.canvas.push_clip(r_sum);
                    ui.label(r_sum, &lsum, 11.5, Font::Regular, if is_next { t.ink2 } else { t.muted });
                    ui.canvas.pop_clip();
                    if hov {
                        ui.tooltip(row, lsum);
                    }
                    if ui.clicked(row) | ui.a11y_control(modeldive_ui::a11y::Role::Button, row, &ltitle, done) {
                        act = Some(Act::Lesson(lesson.view, lesson.needs_model));
                    }
                    ly += row_h + row_gap;
                }
                y += card_h + 18.0;
            }

            // =========================================================================
            // 3. COLOR-CODED GOAL CARDS ("What do you want to do?")
            // =========================================================================
            ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("What do you want to do?").to_uppercase(), 11.0, Font::Bold, t.muted);
            y += 22.0;

            let wf_cols = if col_w >= 480.0 { 2 } else { 1 };
            let wgap = 10.0;
            let ww = if wf_cols == 2 { (col_w - wgap) * 0.5 } else { col_w };
            let mut max_sum_h = 34.0f32;
            for &wf_i in ordered_wf.iter().take(wf_shown_count) {
                let wf = &super::workflows::WORKFLOWS[wf_i];
                let lines = ui.text.wrap(tr_s(wf.summary), (ww - 28.0).max(60.0), 12.0, Font::Regular, ui.canvas.scale);
                max_sum_h = max_sum_h.max(lines.len().max(1) as f32 * 17.5);
            }
            let wf_card_h = (12.0 + 26.0 + 8.0 + max_sum_h + 12.0).ceil();
            let wf_rows = wf_shown_count.div_ceil(wf_cols);
            let wf_accents = [t.series, t.palette[2], t.palette[1], t.palette[3], t.palette[4], t.palette[5]];
            let grid_r = Rect::new(x0, y, col_w, wf_rows as f32 * wf_card_h + (wf_rows.saturating_sub(1)) as f32 * wgap);

            for (pos, &wf_idx) in ordered_wf.iter().take(wf_shown_count).enumerate() {
                let wf = &super::workflows::WORKFLOWS[wf_idx];
                let col = if wf_cols == 2 { pos % 2 } else { 0 };
                let row = if wf_cols == 2 { pos / 2 } else { pos };
                let wr = ui.at(grid_r, col as f32 * (ww + wgap), ww, y + row as f32 * (wf_card_h + wgap), wf_card_h);
                let accent = wf_accents[pos % wf_accents.len()];
                let whov = ui.hover(wr);
                ui.canvas.fill_round_rect(
                    wr,
                    12.0,
                    if whov { accent.with_alpha(if t.dark { 0.14 } else { 0.06 }) } else { t.surface },
                );
                ui.canvas.stroke_round_rect(
                    wr,
                    12.0,
                    1.0,
                    if whov { accent.with_alpha(0.55) } else { t.border },
                );
                if whov {
                    ui.set_cursor(Cursor::Hand);
                }

                // Top header inside card: colored 26x26 vector icon badge + bold title + hover arrow.
                let icon_r = ui.at(wr, 13.0, 26.0, wr.y + 12.0, 26.0);
                ui.canvas.fill_round_rect(icon_r, 7.0, accent.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                draw_workflow_icon(ui.canvas, icon_r, wf_idx, accent);

                let wt = tr_s(wf.title);
                let ws = tr_s(wf.summary);
                let title_r = ui.at(wr, 46.0, (wr.w - 66.0).max(40.0), wr.y + 12.0, 26.0);
                ui.canvas.push_clip(title_r);
                ui.label(title_r, wt, 13.5, Font::Bold, if whov { accent } else { t.ink });
                ui.canvas.pop_clip();

                if whov {
                    let ar = ui.at(wr, wr.w - 22.0, 16.0, wr.y + 12.0, 26.0);
                    ui.label_center(ar, if ui.state.rtl { "←" } else { "→" }, 13.0, Font::Bold, accent);
                }

                // Breathable description underneath with comfortable 1.45x line height.
                let sum_lines = ui.text.wrap(ws, (wr.w - 28.0).max(40.0), 12.0, Font::Regular, ui.canvas.scale);
                for (li, line) in sum_lines.iter().take(3).enumerate() {
                    ui.label(
                        ui.at(wr, 14.0, (wr.w - 28.0).max(40.0), wr.y + 45.0 + li as f32 * 17.5, 17.5),
                        line,
                        12.0,
                        Font::Regular,
                        t.ink2,
                    );
                }
                if ui.clicked(wr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, wr, wt, false) {
                    act = Some(Act::Workflow(wf_idx));
                }
            }
            y += grid_r.h + 18.0;

            // =========================================================================
            // 4. READY LINKS & INSTANT DEMOS — strictly ONE horizontally scrollable line!
            // =========================================================================
            ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Ready links & instant demos").to_uppercase(), 11.0, Font::Bold, t.muted);
            y += 24.0;
            let starter_widths: Vec<f32> = starters
                .iter()
                .map(|&(raw_label, _, _)| ui.text_width(tr_s(raw_label), 12.0, Font::Medium) + 32.0)
                .collect();
            let starter_total_w: f32 = starter_widths.iter().sum::<f32>() + (starters.len().saturating_sub(1)) as f32 * 8.0;
            let strip_r = Rect::new(x0, y, col_w, 32.0);
            crate::components::hstrip(ui, id("welcome-starters"), strip_r, starter_total_w, t.page, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for (&(raw_label, kind, tip), &w) in starters.iter().zip(&starter_widths) {
                    let label = tr_s(raw_label);
                    let lr = ui.at(sr, ox - sx, w, sr.y + 1.0, 30.0);
                    let lhov = ui.hover(lr);
                    let dot_col = kind.accent(&t.palette, t.series);
                    ui.canvas.fill_round_rect(
                        lr,
                        8.0,
                        if lhov { dot_col.with_alpha(if t.dark { 0.20 } else { 0.10 }) } else { t.surface },
                    );
                    ui.canvas.stroke_round_rect(
                        lr,
                        8.0,
                        1.0,
                        if lhov { dot_col.with_alpha(0.55) } else { t.border },
                    );
                    let dot_x = if ui.state.rtl { lr.right() - 12.0 } else { lr.x + 12.0 };
                    ui.canvas.fill_circle(dot_x, lr.y + lr.h * 0.5, 3.2, dot_col);
                    ui.label(
                        ui.at(lr, 21.0, (lr.w - 28.0).max(16.0), lr.y, lr.h),
                        label,
                        12.0,
                        Font::Medium,
                        if lhov { t.ink } else { t.ink2 },
                    );
                    if lhov {
                        ui.set_cursor(Cursor::Hand);
                        if !tip.is_empty() {
                            ui.tooltip(lr, tip);
                        }
                    }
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
                    ox += w + 8.0;
                }
            });
            y += 32.0;

            // =========================================================================
            // 5. FOUND ON THIS COMPUTER (Advanced) — crisp rounded list card
            // =========================================================================
            let shown_local = local_models.len();
            if shown_local > 0 {
                y += 24.0;
                ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Found on this computer").to_uppercase(), 11.0, Font::Bold, t.muted);
                y += 22.0;
                let row_h = 38.0;
                let list_card = Rect::new(x0, y, col_w, shown_local as f32 * row_h + 8.0);
                ui.canvas.fill_round_rect(list_card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(list_card, 12.0, 1.0, t.border);
                let mut ry = list_card.y + 4.0;
                for (idx, (raw, name, src, size_s)) in local_models.iter().enumerate() {
                    if idx > 0 {
                        ui.canvas.fill_rect(Rect::new(list_card.x + 14.0, ry, list_card.w - 28.0, 1.0), t.border.with_alpha(0.45));
                    }
                    let row = Rect::new(list_card.x + 4.0, ry + 1.0, list_card.w - 8.0, row_h - 2.0);
                    if ui.hover(row) {
                        ui.canvas.fill_round_rect(row, 8.0, t.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let sw = ui.text_width(size_s, 11.5, Font::Regular) + 8.0;
                    let bw = ui.text_width(src, 10.5, Font::Medium) + 16.0;
                    let name_w = (row.w - sw - bw - 36.0).max(80.0);
                    let nr = ui.at(row, 12.0, name_w, row.y, row.h);
                    ui.canvas.push_clip(nr);
                    ui.label(nr, name, 13.0, Font::Medium, t.ink);
                    ui.canvas.pop_clip();
                    let br = ui.at(row, row.w - sw - bw - 16.0, bw, row.y + (row.h - 20.0) * 0.5, 20.0);
                    ui.badge(br.x, br.y, src, t.series_strong);
                    ui.label_right(ui.at(row, row.w - sw - 10.0, sw, row.y, row.h), size_s, 11.5, Font::Regular, t.muted);
                    ui.tooltip(row, raw.clone());
                    if ui.clicked(row) {
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    ry += row_h;
                }
                y += list_card.h;
            }

            // =========================================================================
            // 6. RECENT MODELS — crisp rounded card with format tags & clean paths
            // =========================================================================
            let shown_recent = recent.len().min(recent_limit).min(if advanced { 8 } else { 5 });
            if shown_recent > 0 {
                y += 24.0;
                ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Recent").to_uppercase(), 11.0, Font::Bold, t.muted);
                y += 22.0;
                let row_h = 38.0;
                let list_card = Rect::new(x0, y, col_w, shown_recent as f32 * row_h + 8.0);
                ui.canvas.fill_round_rect(list_card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(list_card, 12.0, 1.0, t.border);
                let mut ry = list_card.y + 4.0;
                let name_col = (list_card.w * 0.34).clamp(110.0, 210.0);
                for (idx, (raw, name, display)) in recent.iter().take(shown_recent).enumerate() {
                    if idx > 0 {
                        ui.canvas.fill_rect(Rect::new(list_card.x + 14.0, ry, list_card.w - 28.0, 1.0), t.border.with_alpha(0.45));
                    }
                    let row = Rect::new(list_card.x + 4.0, ry + 1.0, list_card.w - 8.0, row_h - 2.0);
                    let hov = ui.hover(row);
                    if hov {
                        ui.canvas.fill_round_rect(row, 8.0, t.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let (tag, tag_col) = recent_tag(raw, &t.palette, t.series);
                    let tag_w = (ui.text_width(tag, 10.0, Font::Bold) + 14.0).max(46.0);
                    let tag_r = ui.at(row, 10.0, tag_w, row.y + (row.h - 20.0) * 0.5, 20.0);
                    ui.canvas.fill_round_rect(tag_r, 5.0, tag_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                    ui.label_center(tag_r, tag, 10.0, Font::Bold, tag_col);

                    let name_x = 18.0 + tag_w;
                    let nr = ui.at(row, name_x, name_col, row.y, row.h);
                    ui.canvas.push_clip(nr);
                    ui.label(nr, name, 13.0, Font::Medium, if hov { t.series_strong } else { t.ink });
                    ui.canvas.pop_clip();

                    let path_x = name_x + name_col + 10.0;
                    let path_w = (row.w - path_x - 12.0).max(40.0);
                    if path_w >= 60.0 {
                        let shown = fit_path(ui, display, path_w);
                        let pr = ui.at(row, path_x, path_w, row.y, row.h);
                        ui.canvas.push_clip(pr);
                        ui.label(pr, &shown, 11.5, Font::Regular, t.muted);
                        ui.canvas.pop_clip();
                    }
                    ui.tooltip(row, raw.clone());
                    if ui.clicked(row) {
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    ry += row_h;
                }
                y += list_card.h;
            }
            (y + 28.0 - a.y).max(0.0)
        });
        match act {
            Some(Act::OpenFile) => modeldive_ui::request_open(true),
            Some(Act::DemoModel) => self.open_demo_model(),
            Some(Act::Hub) => self.open_hub(""),
            Some(Act::HubRepo(repo)) => self.open_hub(repo),
            Some(Act::Kaggle) => self.open_kaggle_browser(""),
            Some(Act::Workflow(idx)) => self.start_workflow(idx),
            Some(Act::Lesson(view, needs_model)) => {
                if needs_model && self.ctx.model.is_none() && self.ctx.opening.is_none() {
                    self.open_demo_model();
                }
                self.go(Target { view: view.into(), ..Default::default() });
            }
            Some(Act::Personalise) => self.open_onboarding(),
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
                    action: Some(("pdb".into(), modeldive_core::obj! { "id" => pdb_id })),
                    ..Default::default()
                });
            }
            Some(Act::DatasetHub(ds)) => {
                self.go(Target {
                    view: "Data".into(),
                    action: Some(("open_hf_dataset".into(), modeldive_core::obj! { "repo" => ds })),
                    ..Default::default()
                });
            }
            Some(Act::Go(view)) => self.go(Target { view: view.into(), ..Default::default() }),
            Some(Act::OpenRecent(raw)) => self.ctx.opening = Some(open(PathBuf::from(raw))),
            None => {}
        }
    }

    /// Shown when a user opens a model-specific view before loading any model.
    /// Explains what the view does and offers instant 1-click Demo Model, Open, Hugging Face,
    /// Kaggle, Model Zoo, and recent models on clean single-line scrollable strips.
    pub(crate) fn model_needed(&mut self, ui: &mut Ui, r: Rect, name: &'static str, hint: &'static str, pane: &str) {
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
        let disp_name = super::sidebar::display_name(name);
        let body = crate::components::header::header(ui, r, tr_s(disp_name), tr_s(hint));
        let recent = clean_recent(&self.ctx.recent);
        let ready = ready_links_for(name);
        let mut act: Option<Act> = None;
        let scroll_id = id(&format!("model-needed-scroll-{pane}"));
        ui.scroll(scroll_id, body, |ui, a| {
            let pad = if a.w < 460.0 { 4.0 } else { 8.0 };
            let col_w = 720.0f32.min((a.w - pad * 2.0).max(220.0)).min(a.w);
            let x0 = a.x;
            let mut y = a.y + 4.0;

            // Elevated Hero prompt card.
            let cpad = 20.0;
            let iw = (col_w - cpad * 2.0).max(160.0);
            let desc = tr_s("Open a model file or load the instant offline demo to explore this view right away.");
            let desc_lines = ui.text.wrap(desc, iw, 13.5, Font::Regular, ui.canvas.scale);
            let desc_h = desc_lines.len().max(1) as f32 * (13.5 * 1.55);
            let hero_h = 20.0 + 26.0 + 10.0 + desc_h + 18.0 + 36.0 + 20.0;
            let hero = Rect::new(x0, y, col_w, hero_h);
            let hero_bg = if t.dark { Color::hex(0x131b29) } else { Color::hex(0xf3f7ff) };
            ui.canvas.fill_round_rect(hero, 14.0, hero_bg);
            ui.canvas.stroke_round_rect(hero, 14.0, 1.0, t.series.with_alpha(if t.dark { 0.30 } else { 0.22 }));

            let inner = Rect::new(hero.x + cpad, hero.y + 20.0, iw, hero_h - 40.0);
            ui.label(
                Rect::new(inner.x, inner.y, inner.w, 26.0),
                &lang::trf("Open a model to use {}", &[&tr_s(disp_name)]),
                18.0,
                Font::Bold,
                t.ink,
            );
            for (i, line) in desc_lines.iter().enumerate() {
                ui.label(Rect::new(inner.x, inner.y + 34.0 + i as f32 * (13.5 * 1.55), inner.w, 21.0), line, 13.5, Font::Regular, t.ink2);
            }

            // Strict single-line horizontally scrollable button strip.
            let demo_l = tr_s("Try Demo Model (Instant)");
            let open_l = tr_s("Open a model…");
            let hf = tr_s("Open from Hugging Face…");
            let kg = tr_s("Open from Kaggle…");
            let zoo = tr_s("Model Zoo");
            let btns: [(&str, ButtonKind); 5] = [
                (demo_l, ButtonKind::Primary),
                (open_l, ButtonKind::Normal),
                (hf, ButtonKind::Ghost),
                (kg, ButtonKind::Ghost),
                (zoo, ButtonKind::Ghost),
            ];
            let bwidths: [f32; 5] = [
                (ui.button_width(demo_l) + 8.0).max(176.0),
                (ui.button_width(open_l) + 6.0).max(130.0),
                ui.button_width(hf) + 4.0,
                ui.button_width(kg) + 4.0,
                ui.button_width(zoo) + 4.0,
            ];
            let btotal: f32 = bwidths.iter().sum::<f32>() + 32.0;
            let by = inner.y + 34.0 + desc_h + 16.0;
            crate::components::hstrip(ui, id("model-needed-btns"), Rect::new(inner.x, by, inner.w, 34.0), btotal, hero_bg, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for (i, &(lbl, kind)) in btns.iter().enumerate() {
                    let w = bwidths[i];
                    if ui.button(ui.at(sr, ox - sx, w, sr.y, 34.0), lbl, kind) {
                        act = Some(match i {
                            0 => Act::DemoModel,
                            1 => Act::OpenFile,
                            2 => Act::Hub,
                            3 => Act::Kaggle,
                            _ => Act::Zoo,
                        });
                    }
                    ox += w + 8.0;
                }
            });
            y += hero_h + 24.0;

            // Strict single-line horizontally scrollable Hugging Face & DeepMind starter strip.
            ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Ready Hugging Face & DeepMind links").to_uppercase(), 11.0, Font::Bold, t.muted);
            y += 24.0;
            let rwidths: Vec<f32> = ready.iter().map(|&(l, _, _)| ui.text_width(tr_s(l), 12.0, Font::Medium) + 32.0).collect();
            let rtotal: f32 = rwidths.iter().sum::<f32>() + (ready.len().saturating_sub(1)) as f32 * 8.0;
            crate::components::hstrip(ui, id("model-needed-links"), Rect::new(x0, y, col_w, 32.0), rtotal, t.page, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for (&(raw_label, repo, tip), &w) in ready.iter().zip(&rwidths) {
                    let label = tr_s(raw_label);
                    let pr = ui.at(sr, ox - sx, w, sr.y + 1.0, 30.0);
                    let hov = ui.hover(pr);
                    ui.canvas.fill_round_rect(pr, 8.0, if hov { t.palette[2].with_alpha(if t.dark { 0.20 } else { 0.10 }) } else { t.surface });
                    ui.canvas.stroke_round_rect(pr, 8.0, 1.0, if hov { t.palette[2].with_alpha(0.55) } else { t.border });
                    let dot_x = if ui.state.rtl { pr.right() - 12.0 } else { pr.x + 12.0 };
                    ui.canvas.fill_circle(dot_x, pr.y + pr.h * 0.5, 3.2, t.palette[2]);
                    ui.label(ui.at(pr, 21.0, (pr.w - 28.0).max(16.0), pr.y, pr.h), label, 12.0, Font::Medium, if hov { t.ink } else { t.ink2 });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                        ui.tooltip(pr, tip);
                    }
                    if ui.clicked(pr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, pr, label, false) {
                        act = Some(Act::HubRepo(repo));
                    }
                    ox += w + 8.0;
                }
            });
            y += 32.0;

            let shown_recent = recent.len().min(self.ctx.settings.recent_limit).min(4);
            if shown_recent > 0 {
                y += 24.0;
                ui.label(ui.at(Rect::new(x0, y, col_w, 18.0), 0.0, col_w, y, 18.0), &tr("Recent").to_uppercase(), 11.0, Font::Bold, t.muted);
                y += 22.0;
                let row_h = 38.0;
                let list_card = Rect::new(x0, y, col_w, shown_recent as f32 * row_h + 8.0);
                ui.canvas.fill_round_rect(list_card, 12.0, t.surface);
                ui.canvas.stroke_round_rect(list_card, 12.0, 1.0, t.border);
                let mut ry = list_card.y + 4.0;
                let name_col = (list_card.w * 0.34).clamp(110.0, 200.0);
                for (idx, (raw, mname, display)) in recent.iter().take(shown_recent).enumerate() {
                    if idx > 0 {
                        ui.canvas.fill_rect(Rect::new(list_card.x + 14.0, ry, list_card.w - 28.0, 1.0), t.border.with_alpha(0.45));
                    }
                    let row = Rect::new(list_card.x + 4.0, ry + 1.0, list_card.w - 8.0, row_h - 2.0);
                    let hov = ui.hover(row);
                    if hov {
                        ui.canvas.fill_round_rect(row, 8.0, t.wash);
                        ui.set_cursor(Cursor::Hand);
                    }
                    let (tag, tag_col) = recent_tag(raw, &t.palette, t.series);
                    let tag_w = (ui.text_width(tag, 10.0, Font::Bold) + 14.0).max(46.0);
                    let tag_r = ui.at(row, 10.0, tag_w, row.y + (row.h - 20.0) * 0.5, 20.0);
                    ui.canvas.fill_round_rect(tag_r, 5.0, tag_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                    ui.label_center(tag_r, tag, 10.0, Font::Bold, tag_col);

                    let name_x = 18.0 + tag_w;
                    let nr = ui.at(row, name_x, name_col, row.y, row.h);
                    ui.canvas.push_clip(nr);
                    ui.label(nr, mname, 13.0, Font::Medium, if hov { t.series_strong } else { t.ink });
                    ui.canvas.pop_clip();

                    let path_x = name_x + name_col + 10.0;
                    let path_w = (row.w - path_x - 12.0).max(40.0);
                    if path_w >= 60.0 {
                        let shown = fit_path(ui, display, path_w);
                        let pr = ui.at(row, path_x, path_w, row.y, row.h);
                        ui.canvas.push_clip(pr);
                        ui.label(pr, &shown, 11.5, Font::Regular, t.muted);
                        ui.canvas.pop_clip();
                    }
                    ui.tooltip(row, raw.clone());
                    if ui.clicked(row) {
                        act = Some(Act::OpenRecent(raw.clone()));
                    }
                    ry += row_h;
                }
                y += list_card.h;
            }
            (y + 24.0 - a.y).max(0.0)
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
