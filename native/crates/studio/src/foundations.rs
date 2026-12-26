//! "The idea behind this": from anything on screen, open the short lesson on the mathematics or
//! concept it rests on, and come back to the live numbers.
//!
//! A view calls `request(id, evidence)`; the shell opens the lesson over the view and ends it on
//! the evidence, the real numbers the user was looking at.

use std::cell::RefCell;

/// What the user was looking at: shown at the end of the lesson as the idea at work.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Evidence {
    /// The view it came from, to go back to.
    pub view: String,
    /// One plain sentence, already translated: "Softmax over the 8 best tokens of step 12".
    pub what: String,
    /// The formula in `math_tex`'s LaTeX subset.
    pub formula: Option<String>,
    /// Named real values, in the order the formula uses them.
    pub values: Vec<(String, f32)>,
}

/// The ideas that have a lesson. A view may only ask for one of these.
pub const IDS: [&str; 32] = [
    "numbers", "vectors", "dot-product", "matrix-multiply", "distance-similarity", "projection", "eigen-svd", "functions-graphs",
    "mean-variance", "distributions", "probability", "conditional-bayes", "sampling", "softmax", "entropy", "correlation",
    "hypothesis-test", "derivative", "gradient-descent", "chain-rule", "loss", "regularisation", "activation", "normalisation",
    "convolution", "attention", "recurrence", "fourier-waves", "rounding", "graphs", "clustering", "biology-sequences",
];

thread_local! {
    static WANTED: RefCell<Option<(&'static str, Evidence)>> = const { RefCell::new(None) };
}

/// Open the lesson for `id` on the next frame. Unknown ids are ignored.
pub fn request(id: &str, evidence: Evidence) {
    if let Some(l) = crate::views::course::find(id) {
        WANTED.with(|w| *w.borrow_mut() = Some((l.id, evidence)));
    }
}

/// The lesson asked for, once.
pub fn take() -> Option<(&'static str, Evidence)> {
    WANTED.with(|w| w.borrow_mut().take())
}
