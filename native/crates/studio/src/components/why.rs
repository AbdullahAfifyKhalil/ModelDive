//! "Why?": the ideas behind the present view. One small button beside "Explain this" lists the
//! one to four lessons a view rests on (`views::course::maths`) and opens the chosen one over it.

use modeldive_ui::canvas::Rect;

use modeldive_ui::Ui;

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
    ("Experts", &["experts", "ablation", "correlation"]),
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
    ("Logit lens", &["logit-lens", "softmax", "matrix-multiply", "probability"]),
    ("Attribution", &["derivative", "chain-rule"]),
    ("What it relies on", &["mean-variance", "probability", "correlation"]),
    ("Routing", &["experts", "softmax"]),
    ("Patching", &["patching", "functions-graphs", "correlation"]),
    ("Steering", &["steering", "vectors", "dot-product"]),
    ("Circuits", &["graphs", "derivative"]),
    ("Features", &["sae", "vectors", "regularisation"]),
    ("Inspect tokens", &["entropy", "softmax", "probability"]),
    ("Probes", &["probes", "loss", "hypothesis-test"]),
    ("Concept search", &["distance-similarity", "vectors"]),
    ("Neuron biographies", &["activation", "distributions"]),
    ("Thought timeline", &["logit-lens", "softmax", "entropy"]),
    ("Model MRI", &["matrix-multiply", "normalisation"]),
    ("Loss landscape", &["gradient-descent", "loss", "derivative"]),
    ("What-if lab", &["functions-graphs", "softmax"]),
    ("Perplexity", &["entropy", "conditional-bayes", "loss"]),
    ("Eval", &["benchmarks", "hypothesis-test", "probability"]),
    ("Benchmark", &["benchmarks", "compare-fairly", "mean-variance"]),
    ("Arena", &["compare-fairly", "hypothesis-test"]),
    ("Calibration", &["probability", "conditional-bayes"]),
    ("Red-team bench", &["safety", "probability", "hypothesis-test"]),
    ("Memorisation & privacy", &["privacy", "probability", "entropy"]),
    ("Failures", &["conditional-bayes", "probability"]),
    ("Trust", &["formats", "probability", "mean-variance"]),
    ("Compare", &["distance-similarity", "mean-variance"]),
    ("How it learns", &["gradient-descent", "loss", "distance-similarity"]),
    ("Fingerprint", &["distributions", "distance-similarity"]),
    ("Train", &["train-own", "stuck", "gradient-descent", "loss", "chain-rule"]),
    ("Training runs", &["stuck", "overfitting", "loss", "gradient-descent", "regularisation"]),
    ("Time machine", &["gradient-descent", "loss"]),
    ("Mindbreaker", &["take-apart", "before-after", "change-list", "steering"]),
    ("Model surgery", &["eigen-svd", "rounding"]),
    ("Franken-model", &["merging", "eigen-svd", "vectors"]),
    ("Convert", &["quantising", "formats", "merging", "rounding", "distributions"]),
    ("Design", &["plan-model", "count-weights", "matrix-multiply", "activation"]),
    ("Edit", &["ablation", "merging", "matrix-multiply", "eigen-svd"]),
    ("Hardware", &["memory", "hardware", "numbers", "rounding"]),
    ("Profiler", &["latency", "matrix-multiply", "numbers"]),
    ("Sound of the model", &["fourier-waves"]),
    ("Algorithms", &["loss", "gradient-descent", "clustering", "distance-similarity"]),
    ("Datasets", &["mean-variance", "distributions", "correlation"]),
    ("Datasets 3-D", &["projection", "clustering", "vectors"]),
    ("Data prep", &["tables", "tuning-data", "normalisation", "mean-variance", "sampling"]),
    ("Dataset link", &["leakage", "distributions"]),
    ("Bioinformatics", &["biology-sequences", "probability", "convolution"]),
    ("3-D world", &["vectors", "matrix-multiply"]),
    ("Cost & carbon", &["cost", "hardware", "latency"]),
    ("Deploy", &["serve", "canary", "latency"]),
    ("Watch mode", &["watching", "improve"]),
    ("Serve", &["serve", "guardrails", "latency"]),
    ("Model card", &["model-card", "bias", "licences"]),
    ("Models", &["licences", "formats"]),
    ("Agent lab", &["agents", "prompts"]),
    ("Guided investigations", &["ablation", "compare-fairly", "hypothesis-test"]),
    ("Paper mode", &["model-card", "compare-fairly"]),
    ("Script console", &["code-call", "code-list"]),
];

/// The lessons behind a view.
pub fn behind(view: &str) -> &'static [&'static str] {
    BEHIND.iter().find(|b| b.0 == view).map_or(&[], |b| b.1)
}

/// The button at the trailing end of `r`; returns the row without it. Nothing when the view has
/// no idea behind it or the row is too narrow.
pub fn chip(ui: &mut Ui, r: Rect, view: &'static str) -> Rect {
    let ids = behind(view);
    if ids.is_empty() {
        return r;
    }
    let title = |id: &str| crate::views::course::find(id).map(|l| tr_dyn(l.title)).unwrap_or_default();
    let wid = modeldive_ui::id(&format!("why-{view}"));
    let (rest, got) = super::results::menu_chip(ui, r, wid, &tr("Why?"), &tr("Why does this happen? A short lesson on the ideas behind this view"), || ids.iter().map(|i| title(i)).collect());
    if let Some(id) = got.and_then(|i| ids.get(i)) {
        ASKED.with(|a| a.set(Some((id, view))));
    }
    rest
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
