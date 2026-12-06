//! The Text-to-text view's settings and beam panel: task presets read from the model (translate
//! with language pickers when it has language codes or T5 translation prefixes, summarise, a
//! free prompt for T5 / Flan-T5), the number of beams, and the running and finished beams of a
//! beam search as they evolve.

use modeldive_engine::seq2seq::{Family, GenConfig, LangStyle, Seq2Seq};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui};

use super::media::{c, white, INK, MUTED, PANEL, TEAL};
use crate::lang::{mark, tr, trf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Translate,
    Summarize,
    Prompt,
}

/// What the user chose, and the beams seen so far.
#[derive(Default)]
pub struct Settings {
    pub task: Option<Task>,
    pub src: usize,
    pub tgt: usize,
    /// T5 translation presets chosen by index.
    pub preset: usize,
    pub beams: f32,
    pub running: Vec<(String, f32)>,
    pub finished: Vec<(String, f32)>,
}

/// The tasks a model offers, in order.
pub fn tasks(m: &Seq2Seq) -> Vec<Task> {
    let mut v = Vec::new();
    let (langs, _) = m.languages();
    if !langs.is_empty() || m.family == Family::Marian || m.tasks.iter().any(|(k, _)| k.starts_with("translation")) {
        v.push(Task::Translate);
    }
    if m.tasks.iter().any(|(k, _)| k == "summarization") || matches!(m.family, Family::Bart | Family::Pegasus) {
        v.push(Task::Summarize);
    }
    if m.family == Family::T5 || v.is_empty() {
        v.push(Task::Prompt);
    }
    v
}

fn task_label(t: Task) -> &'static str {
    match t {
        Task::Translate => mark("Translate"),
        Task::Summarize => mark("Summarise"),
        Task::Prompt => mark("Free prompt"),
    }
}

/// T5 translation presets: (task key, label).
fn presets(m: &Seq2Seq) -> Vec<(String, String)> {
    m.tasks.iter().filter(|(k, _)| k.starts_with("translation_")).map(|(k, _)| (k.clone(), k.trim_start_matches("translation_").replace("_to_", " → "))).collect()
}

impl Settings {
    pub fn task(&self, m: &Seq2Seq) -> Task {
        let all = tasks(m);
        self.task.filter(|t| all.contains(t)).unwrap_or(all[0])
    }

    /// The generation settings and the text to feed for `input`, plus the source language code.
    pub fn prepare(&self, m: &Seq2Seq, input: &str) -> (GenConfig, String, Option<String>) {
        let (langs, style) = m.languages();
        let beams = if self.beams < 1.0 { m.gen.num_beams } else { self.beams.round() as usize };
        let (mut g, text, src) = match self.task(m) {
            Task::Translate => {
                let ps = presets(m);
                if let Some((key, _)) = ps.get(self.preset.min(ps.len().saturating_sub(1))).filter(|_| !ps.is_empty()) {
                    let (g, prefix) = m.config_for_task(key);
                    (g, format!("{prefix}{input}"), None)
                } else if matches!(style, LangStyle::Prefix | LangStyle::Suffix) && !langs.is_empty() {
                    let s = langs.get(self.src).map(|l| l.0.clone());
                    let t = langs.get(self.tgt.min(langs.len() - 1)).map(|l| l.0.clone());
                    (m.config_for(m.gen.clone(), t.as_deref()), input.to_string(), s)
                } else if style == LangStyle::Marian && self.tgt > 0 && !input.starts_with(">>") {
                    // Multi-target Marian: the chosen `>>code<<` starts the source (0 = none).
                    (m.gen.clone(), format!("{} {input}", langs[(self.tgt - 1).min(langs.len() - 1)].0), None)
                } else {
                    (m.gen.clone(), input.to_string(), None)
                }
            }
            Task::Summarize => {
                let (g, prefix) = m.config_for_task("summarization");
                (g, format!("{prefix}{input}"), None)
            }
            Task::Prompt => (m.gen.clone(), input.to_string(), None),
        };
        g.num_beams = beams.max(1);
        g.do_sample = false;
        // A model without a length setting stops at 20 tokens in transformers; allow a sentence or two more here.
        if g.max_length <= 20 {
            g.max_length = 129;
        }
        g.max_length = g.max_length.min(257);
        (g, text, src)
    }

    /// The settings row: task, languages or preset, beams. Returns its height.
    pub fn draw(&mut self, ui: &mut Ui, m: &Seq2Seq, r: Rect) -> f32 {
        let all = tasks(m);
        let mut x = r.x;
        let labels: Vec<&'static str> = all.iter().map(|&t| task_label(t)).collect();
        let cur = all.iter().position(|&t| t == self.task(m)).unwrap_or(0);
        let w: f32 = labels.iter().map(|l| ui.text_width(&tr(l), 12.0, Font::Regular) + 26.0).sum::<f32>().max(120.0);
        if let Some(i) = super::segmented(ui, Rect::new(x, r.y, w, 26.0), &labels, cur) {
            self.task = Some(all[i]);
        }
        x += w + 14.0;
        if self.task(m) == Task::Translate {
            let ps = presets(m);
            let (langs, style) = m.languages();
            if !ps.is_empty() {
                let opts: Vec<String> = ps.iter().map(|p| p.1.clone()).collect();
                if let Some(i) = ui.dropdown(id("t2t-preset"), Rect::new(x, r.y, 170.0, 26.0), &opts, self.preset.min(opts.len() - 1)) {
                    self.preset = i;
                }
                x += 184.0;
            } else if !langs.is_empty() {
                let marian = style == LangStyle::Marian;
                let opts: Vec<String> = if marian { std::iter::once("—".to_string()).chain(langs.iter().map(|l| l.0.clone())).collect() } else { langs.iter().map(|l| l.0.clone()).collect() };
                if self.tgt == 0 && opts.len() > 1 && !marian {
                    self.tgt = 1;
                }
                if matches!(style, LangStyle::Prefix | LangStyle::Suffix) {
                    ui.label(Rect::new(x, r.y, 40.0, 26.0), &tr("from"), 11.5, Font::Regular, c(MUTED));
                    if let Some(i) = ui.dropdown(id("t2t-src"), Rect::new(x + 40.0, r.y, 120.0, 26.0), &opts, self.src.min(opts.len() - 1)) {
                        self.src = i;
                    }
                    x += 170.0;
                }
                ui.label(Rect::new(x, r.y, 30.0, 26.0), &tr("to"), 11.5, Font::Regular, c(MUTED));
                if let Some(i) = ui.dropdown(id("t2t-tgt"), Rect::new(x + 30.0, r.y, 120.0, 26.0), &opts, self.tgt.min(opts.len() - 1)) {
                    self.tgt = i;
                }
                x += 164.0;
            }
        }
        if self.beams < 1.0 {
            // MODELDIVE_T2T_BEAMS / MODELDIVE_T2T_TASK (0, 1, 2) preset the controls for snapshots.
            self.beams = std::env::var("MODELDIVE_T2T_BEAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(m.gen.num_beams.max(1) as f32);
            if let Some(i) = std::env::var("MODELDIVE_T2T_TASK").ok().and_then(|v| v.parse::<usize>().ok()) {
                self.task = all.get(i).copied();
            }
        }
        let label = tr("beams");
        let lw = ui.text_width(&label, 11.5, Font::Regular) + 8.0;
        ui.label(Rect::new(x, r.y, lw, 26.0), &label, 11.5, Font::Regular, c(MUTED));
        ui.slider(id("t2t-beams"), Rect::new(x + lw, r.y + 3.0, 110.0, 20.0), &mut self.beams, 1.0, 8.0);
        self.beams = self.beams.round();
        ui.label(Rect::new(x + lw + 118.0, r.y, 40.0, 26.0), &format!("{}", self.beams as usize), 12.0, Font::Mono, c(INK));
        if self.beams <= 1.0 {
            ui.label(Rect::new(x + lw + 140.0, r.y, 120.0, 26.0), &tr("greedy"), 11.0, Font::Regular, c(MUTED));
        }
        32.0
    }
}

/// The beams panel: running beams (sum of log-probabilities) and finished ones (length-normalised).
pub fn beams_panel(ui: &mut Ui, s: &Settings, r: Rect) {
    ui.canvas.fill_round_rect(r, 4.0, c(PANEL));
    ui.canvas.stroke_round_rect(r, 4.0, 1.0, white(0.07));
    ui.label(Rect::new(r.x + 8.0, r.y + 4.0, r.w - 16.0, 16.0), &tr("BEAMS · running (log p) and finished (score)"), 9.5, Font::Bold, c(INK));
    let mut y = r.y + 24.0;
    if s.running.len() <= 1 && s.finished.is_empty() {
        ui.paragraph(Rect::new(r.x + 8.0, y, r.w - 16.0, 40.0), &tr("Greedy: one sequence, the most likely token at each step. Set beams above 1 to keep several candidates."), 11.0, Font::Regular, c(MUTED));
        return;
    }
    for (i, (text, score)) in s.running.iter().enumerate() {
        if y + 18.0 > r.bottom() {
            break;
        }
        ui.label(Rect::new(r.x + 8.0, y, 54.0, 16.0), &format!("{score:.2}"), 10.5, Font::Mono, c(if i == 0 { TEAL } else { MUTED }));
        ui.label(Rect::new(r.x + 62.0, y, r.w - 70.0, 16.0), text, 11.0, Font::Regular, c(INK));
        y += 18.0;
    }
    if !s.finished.is_empty() && y + 30.0 < r.bottom() {
        y += 6.0;
        ui.label(Rect::new(r.x + 8.0, y, r.w - 16.0, 14.0), &trf("finished: {}", &[&s.finished.len()]), 9.5, Font::Bold, c(MUTED));
        y += 18.0;
        for (text, score) in &s.finished {
            if y + 18.0 > r.bottom() {
                break;
            }
            ui.label(Rect::new(r.x + 8.0, y, 54.0, 16.0), &format!("✓ {score:.2}"), 10.5, Font::Mono, c(TEAL));
            ui.label(Rect::new(r.x + 62.0, y, r.w - 70.0, 16.0), text, 11.0, Font::Regular, c(INK));
            y += 18.0;
        }
    }
}
