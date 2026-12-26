//! Small drawing helpers shared by the measuring pages (What-if lab, Red-team bench, Watch mode,
//! Time machine, Franken-model, Cost & carbon, Fingerprint): a row of numbers that folds on a
//! narrow window, a sentence, a labelled row of controls and a bar.

use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

use crate::components::stat;
use crate::lang::tr;

/// The name of the open model, as the results store keeps it.
pub fn model_name(ctx: &crate::Ctx) -> String {
    ctx.model.as_ref().map(|m| modeldive_core::source::display_name(&m.path)).unwrap_or_default()
}

/// One line of at most `n` characters.
pub fn short(s: &str, n: usize) -> String {
    let s = s.trim().replace('\n', " ");
    if s.chars().count() > n {
        s.chars().take(n).collect::<String>() + "…"
    } else {
        s
    }
}

/// Big numbers with their names, four across, or two on a narrow page. Returns the height used.
pub fn numbers(ui: &mut Ui, r: Rect, items: &[(String, String)]) -> f32 {
    let across = if r.w >= 620.0 { items.len().clamp(1, 4) } else { 2 };
    let w = (r.w - 10.0 * (across - 1) as f32) / across as f32;
    for (i, (k, v)) in items.iter().enumerate() {
        let c = ui.at(r, (i % across) as f32 * (w + 10.0), w, r.y + (i / across) as f32 * 66.0, 60.0);
        stat(ui, c, k, v);
        // A long value is cut by its column: the whole of it is in the tip.
        if ui.hover(c) && ui.text_width(v, 18.5, Font::Bold) > w - 18.0 {
            ui.tooltip(c, v.clone());
        }
    }
    items.len().div_ceil(across) as f32 * 66.0
}

/// A sentence across the page; returns the height used.
pub fn say(ui: &mut Ui, r: Rect, text: &str, color: Color) -> f32 {
    let w = r.w.min(860.0);
    let at = ui.at(r, 0.0, w, r.y, 20.0);
    ui.paragraph(at, text, 12.5, Font::Regular, color) + 8.0
}

/// A small name before a control; returns how far along the row the control starts.
pub fn name(ui: &mut Ui, r: Rect, dx: f32, text: &str) -> f32 {
    let c = ui.theme.ink2;
    let w = ui.text_width(text, 12.0, Font::Medium);
    let at = ui.at(r, dx, w + 4.0, r.y, r.h);
    ui.label(at, text, 12.0, Font::Medium, c);
    dx + w + 12.0
}

/// A quiet track with `k` (0 to 1) of it filled, from the reading side.
pub fn bar(ui: &mut Ui, r: Rect, k: f32, color: Color) {
    let t = ui.theme.clone();
    let round = (r.h / 2.0).min(4.0);
    ui.canvas.fill_round_rect(r, round, if t.dark { t.track.mix(t.surface, 0.6) } else { t.track });
    let w = r.w * if k.is_finite() { k.clamp(0.0, 1.0) } else { 0.0 };
    if w > 0.0 {
        let at = ui.at(r, 0.0, w.max(1.5), r.y, r.h);
        ui.canvas.fill_round_rect(at, round.min(at.w / 2.0), color);
    }
}

/// Model text (a prompt, a reply) keeps its own direction inside a right-to-left interface.
pub fn own(ui: &Ui, s: &str) -> String {
    crate::views::creative6::ui_ltr(ui.state.rtl, s)
}

/// A share as a percentage.
pub fn pct(v: f64) -> String {
    if !v.is_finite() {
        return "∞".into();
    }
    let p = v * 100.0;
    let s = if p != 0.0 && p.abs() < 0.095 { format!("{p:.2}%") } else if p.abs() < 99.95 { format!("{p:.1}%") } else { format!("{p:.0}%") };
    crate::util::ltr(crate::lang::digits(&s))
}

/// "What it means" when the result means nothing.
pub fn warn(ui: &mut Ui, r: Rect, text: &str) -> f32 {
    let c = ui.theme.warning;
    let line = Rect::new(if ui.state.rtl { r.right() - 2.5 } else { r.x }, r.y, 2.5, 18.0);
    let w = r.w.min(860.0) - 12.0;
    let h = ui.paragraph_height(w, text, 12.5, Font::Medium);
    ui.canvas.fill_round_rect(Rect::new(line.x, line.y, line.w, h.max(18.0)), 1.5, c);
    let at = ui.at(r, 12.0, w, r.y, h);
    let ink = ui.theme.ink;
    ui.paragraph(at, text, 12.5, Font::Medium, ink);
    h + 12.0
}

/// A page drawn whole: where the window is lower than `least`, the page keeps that height and
/// scrolls, so no part of it is squeezed away.
pub fn tall(ui: &mut Ui, wid: u64, r: Rect, least: f32, draw: impl FnOnce(&mut Ui, Rect)) {
    if r.h >= least {
        return draw(ui, r);
    }
    ui.scroll(wid, r, |ui, a| {
        draw(ui, ui.at(a, 0.0, a.w - 12.0, a.y, least));
        least
    });
}

/// A progress line: what is being done and how far it is. Returns the height used.
pub fn working(ui: &mut Ui, r: Rect, k: f32, what: &str) -> f32 {
    let c = ui.theme.muted;
    let bar = ui.at(r, 0.0, 180.0f32.min(r.w * 0.3), r.y + 7.0, 5.0);
    ui.progress(bar, k);
    let text = if what.trim().is_empty() { tr("Working") } else { what.to_string() };
    let at = ui.at(r, bar.w + 12.0, (r.w - bar.w - 12.0).max(40.0), r.y, 20.0);
    ui.label(at, &text, 12.0, Font::Regular, c);
    26.0
}

/// A typed argument that may arrive as a list or as text with commas or lines.
pub fn list(j: Option<&Json>) -> Option<Vec<String>> {
    let split = |s: &str| s.split([',', '\n']).map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect::<Vec<_>>();
    match j? {
        Json::Array(a) => Some(a.iter().filter_map(Json::as_str).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()),
        Json::Str(s) => Some(split(s)),
        _ => None,
    }
}

/// An ordinary text, written for this app: what a model is measured on when nobody gave one.
pub const PLAIN_TEXT: &str = "The boat left the harbour before sunrise. By noon the wind had turned, and the old captain knew that the journey home would take two days instead of one. She poured some tea, sat down and began to write a letter to her daughter.";

/// A language model tried on a text and a prompt.
#[derive(Clone, Debug, Default)]
pub struct Trial {
    /// How many bits the model needs for a character of the text: lower is better, and models with
    /// different tokenizers can be compared.
    pub bits: f64,
    pub perplexity: f64,
    pub tokens: usize,
    /// Its likeliest continuation of the prompt.
    pub writes: String,
}

/// Bits per character, perplexity per token and the number of tokens scored.
pub fn read_text(e: &crate::Engine, text: &str) -> Result<(f64, f64, usize), String> {
    let ids = e.tokenizer.with_start(e.tokenizer.encode(text));
    if ids.len() < 2 {
        return Err(tr("The text is too short to measure."));
    }
    let scored = modeldive_engine::inspect::perplexity(&e.model, &ids, 512).map_err(|x| x.to_string())?;
    let chars = e.tokenizer.decode(&ids[1..], true).chars().count().max(1);
    let nats: f64 = scored.losses.iter().map(|l| f64::from(*l)).sum();
    Ok((nats / std::f64::consts::LN_2 / chars as f64, scored.perplexity, scored.tokens))
}

/// Load the model at `path`, score `text` and continue `prompt` by `length` tokens.
pub fn try_model(path: &std::path::Path, text: &str, prompt: &str, length: usize, p: &crate::jobs::Progress) -> Result<Trial, String> {
    let source = modeldive_engine::gguf::open(path).map_err(|e| e.to_string())?;
    let e = crate::opened::load_engine(&*source, &crate::jobs::Progress::default())?;
    let (bits, perplexity, tokens) = read_text(&e, text)?;
    let ids = e.tokenizer.with_start(e.tokenizer.encode(prompt));
    let out = if ids.is_empty() { Vec::new() } else { modeldive_engine::memo::continue_greedy(&e.model, &ids, length, &e.tokenizer.eos, &mut |_| !p.cancelled()).map_err(|x| x.to_string())? };
    Ok(Trial { bits, perplexity, tokens, writes: e.tokenizer.decode(&out, true) })
}

/// The small test model, loaded.
#[cfg(test)]
pub fn tiny_engine() -> crate::Engine {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_lm");
    let source = modeldive_engine::gguf::open(&path).unwrap();
    crate::opened::load_engine(&*source, &crate::jobs::Progress::default()).unwrap()
}
