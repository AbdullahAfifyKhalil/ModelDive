//! "Why?": the ideas behind the present view. One small button beside "Explain this" lists the
//! one to four lessons a view rests on (`views::course::maths`) and opens the chosen one over it.

use modeldive_ui::canvas::Rect;
use modeldive_ui::ui::Popup;
use modeldive_ui::{Cursor, Font, Ui};

use crate::foundations::{self, Evidence};
use crate::lang::{tr, tr_dyn, trf};

thread_local! {
    static ASKED: std::cell::Cell<Option<(&'static str, &'static str)>> = const { std::cell::Cell::new(None) };
}

/// The lessons behind each view, the most telling first. Views about files, settings or helpers
/// have none.
pub const BEHIND: &[(&str, &[&str])] = &[
    ("Overview", &["numbers", "matrix-multiply", "rounding"]),
    ("Tensors", &["matrix-multiply", "distributions", "mean-variance", "rounding"]),
    ("Architecture", &["matrix-multiply", "activation", "normalisation", "attention"]),
    ("Architecture map", &["matrix-multiply", "attention", "activation", "normalisation"]),
    ("Health", &["mean-variance", "distributions", "numbers"]),
    ("Experts", &["softmax", "matrix-multiply"]),
    ("Math", &["dot-product", "matrix-multiply", "derivative", "functions-graphs"]),
    ("Live", &["softmax", "attention", "matrix-multiply", "sampling"]),
    ("Live network", &["matrix-multiply", "activation", "convolution", "softmax"]),
    ("Chat", &["sampling", "softmax", "probability"]),
    ("Generate", &["softmax", "sampling", "probability"]),
    ("Text to text", &["attention", "softmax"]),
    ("Listen", &["fourier-waves", "attention", "probability"]),
    ("Speak", &["fourier-waves", "attention"]),
    ("See", &["convolution", "attention", "softmax"]),
    ("Graph", &["graphs", "matrix-multiply"]),
    ("Forecast", &["distributions", "mean-variance", "fourier-waves"]),
    ("Recommend", &["dot-product", "distance-similarity"]),
    ("Encode", &["vectors", "distance-similarity"]),
    ("Tokenizer", &["numbers", "probability"]),
    ("Tokenization space", &["vectors", "projection"]),
    ("Embeddings", &["vectors", "distance-similarity", "projection"]),
    ("Embedding space", &["projection", "distance-similarity", "clustering"]),
    ("Attention", &["attention", "softmax", "dot-product"]),
    ("Heads", &["attention", "softmax"]),
    ("State", &["recurrence", "matrix-multiply"]),
    ("Logit lens", &["softmax", "matrix-multiply", "probability"]),
    ("Attribution", &["derivative", "chain-rule"]),
    ("Routing", &["softmax", "sampling"]),
    ("Patching", &["functions-graphs", "correlation"]),
    ("Steering", &["vectors", "dot-product"]),
    ("Circuits", &["graphs", "derivative"]),
    ("Features", &["vectors", "regularisation"]),
    ("Inspect tokens", &["entropy", "softmax", "probability"]),
    ("Probes", &["loss", "hypothesis-test"]),
    ("Concept search", &["distance-similarity", "vectors"]),
    ("Neuron biographies", &["activation", "distributions"]),
    ("Thought timeline", &["softmax", "entropy"]),
    ("Model MRI", &["matrix-multiply", "normalisation"]),
    ("Loss landscape", &["gradient-descent", "loss", "derivative"]),
    ("What-if lab", &["functions-graphs", "softmax"]),
    ("Perplexity", &["entropy", "conditional-bayes", "loss"]),
    ("Eval", &["probability", "hypothesis-test"]),
    ("Benchmark", &["mean-variance", "numbers"]),
    ("Arena", &["probability", "hypothesis-test"]),
    ("Calibration", &["probability", "conditional-bayes"]),
    ("Red-team bench", &["probability", "hypothesis-test"]),
    ("Memorisation & privacy", &["probability", "entropy"]),
    ("Failures", &["conditional-bayes", "probability"]),
    ("Trust", &["probability", "mean-variance"]),
    ("Compare", &["distance-similarity", "mean-variance"]),
    ("How it learns", &["gradient-descent", "loss", "distance-similarity"]),
    ("Fingerprint", &["distributions", "distance-similarity"]),
    ("Train", &["gradient-descent", "loss", "chain-rule", "regularisation"]),
    ("Training runs", &["loss", "gradient-descent", "regularisation"]),
    ("Time machine", &["gradient-descent", "loss"]),
    ("Model surgery", &["eigen-svd", "rounding"]),
    ("Franken-model", &["eigen-svd", "vectors"]),
    ("Convert", &["rounding", "distributions"]),
    ("Design", &["matrix-multiply", "activation"]),
    ("Edit", &["matrix-multiply", "eigen-svd"]),
    ("Hardware", &["numbers", "rounding"]),
    ("Profiler", &["matrix-multiply", "numbers"]),
    ("Sound of the model", &["fourier-waves"]),
    ("Algorithms", &["loss", "gradient-descent", "clustering", "distance-similarity"]),
    ("Datasets", &["mean-variance", "distributions", "correlation"]),
    ("Datasets 3-D", &["projection", "clustering", "vectors"]),
    ("Data prep", &["normalisation", "mean-variance", "sampling"]),
    ("Dataset link", &["sampling", "distributions"]),
    ("Bioinformatics", &["biology-sequences", "probability", "convolution"]),
    ("3-D world", &["vectors", "matrix-multiply"]),
];

/// The lessons behind a view.
pub fn behind(view: &str) -> &'static [&'static str] {
    BEHIND.iter().find(|b| b.0 == view).map_or(&[], |b| b.1)
}

/// The button at the trailing end of `r`; returns the row without it. Nothing when the view has
/// no idea behind it or the row is too narrow.
pub fn chip(ui: &mut Ui, r: Rect, view: &'static str) -> Rect {
    let ids = behind(view);
    let t = ui.theme.clone();
    let label = tr("Why?");
    let w = ui.text_width(&label, 12.0, Font::Medium) + 20.0;
    if ids.is_empty() || r.w < w + 260.0 {
        return r;
    }
    let h = r.h.min(26.0);
    let b = ui.at(r, r.w - w, w, r.y + (r.h - h) / 2.0, h);
    let wid = modeldive_ui::id(&format!("why-{view}"));
    let open = ui.state.popup.as_ref().is_some_and(|p| p.wid == wid);
    if open {
        ui.state.popup_alive = true;
    }
    let hover = ui.hover(b);
    if hover || open {
        ui.canvas.fill_round_rect(b, 6.0, t.series.with_alpha(0.14));
    }
    if hover {
        ui.set_cursor(Cursor::Hand);
        ui.tooltip(b, tr("Why does this happen? A short lesson on the ideas behind this view"));
    }
    ui.label_center(b, &label, 12.0, Font::Medium, if hover || open { t.series_strong } else { t.muted });
    let title = |id: &str| crate::views::course::find(id).map(|l| tr_dyn(l.title)).unwrap_or_default();
    if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &label, open) {
        if let [one] = ids {
            ASKED.with(|a| a.set(Some((one, view))));
        } else {
            let names: Vec<String> = ids.iter().map(|i| title(i)).collect();
            let (cw, ch) = ui.canvas.size();
            let w = names.iter().map(|o| ui.text_width(o, 13.0, Font::Regular) + 40.0).fold(170.0, f32::max).min(360.0).min(cw - 8.0);
            let h = names.len() as f32 * 28.0 + 8.0;
            let x = if ui.state.rtl { b.x } else { b.right() - w }.clamp(4.0, (cw - w - 4.0).max(4.0));
            let y = if b.bottom() + 4.0 + h > ch - 8.0 { b.y - 4.0 - h } else { b.bottom() + 4.0 };
            ui.state.popup = Some(Popup { wid, rect: Rect::new(x, y, w, h), options: names, chosen: usize::MAX, fresh: true, offset: 0.0 });
            ui.state.popup_alive = true;
        }
    }
    if let Some((w, i)) = ui.state.picked {
        if w == wid {
            ui.state.picked = None;
            if let Some(id) = ids.get(i) {
                ASKED.with(|a| a.set(Some((id, view))));
            }
        }
    }
    ui.at(r, 0.0, (r.w - w - 4.0).max(0.0), r.y, r.h)
}

/// Called by the shell after the views have drawn: turn a click into a request, with what the
/// shared selection says about the view.
pub fn follow(ctx: &crate::Ctx) {
    let Some((id, view)) = ASKED.with(|a| a.take()) else { return };
    let shown = tr_dyn(crate::shell::sidebar::display_name(view));
    let mut what = trf("You came from {}. This idea is at work there.", &[&shown]);
    let mut at = Vec::new();
    if ctx.model.is_some() {
        if let Some(l) = ctx.ws.layer {
            at.push(trf("layer {}", &[&l]));
        }
        if let Some(h) = ctx.ws.head {
            at.push(trf("head {}", &[&h]));
        }
        if let Some(k) = ctx.ws.token {
            at.push(trf("token {}", &[&k]));
        }
    }
    if !at.is_empty() {
        what = format!("{what} ({})", at.join(" · "));
    }
    foundations::request(id, Evidence { view: view.to_string(), what, formula: None, values: Vec::new() });
}
