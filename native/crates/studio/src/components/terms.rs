//! Glossary terms in running text, in every view: `paragraph` underlines the terms it finds;
//! hovering one shows its card (drawn by the shell at the end of the frame, above everything),
//! clicking it opens the term in the Tutorial's glossary. `view_for` says which view shows a
//! term on the open model.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ops::Range;

use modeldive_ui::canvas::Rect;
use modeldive_ui::{Cursor, Font, Ui};

use crate::glossary;

/// Where terms were found in a line: (byte range, term id).
type Found = Vec<(Range<usize>, &'static str)>;

thread_local! {
    static HOVER: Cell<Option<(Rect, &'static str)>> = const { Cell::new(None) };
    static CLICKED: Cell<Option<&'static str>> = const { Cell::new(None) };
    static FOUND: RefCell<HashMap<(&'static str, String), Found>> = RefCell::new(HashMap::new());
    static HOVER_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Enable or disable inline glossary underlines and floating hover cards for the current frame.
pub fn set_hover_enabled(on: bool) {
    HOVER_ENABLED.with(|e| e.set(on));
    if !on {
        HOVER.with(|h| h.set(None));
    }
}

/// The term hovered this frame (and where), taken by the shell to draw its card.
pub fn take_hover() -> Option<(Rect, &'static str)> {
    HOVER.with(|h| h.take())
}

/// A term clicked this frame, taken by the shell to open it.
pub fn take_click() -> Option<&'static str> {
    CLICKED.with(|h| h.take())
}

/// `MODELDIVE_TERM`: show this term's card wherever it is drawn (for snapshots).
fn forced() -> Option<String> {
    std::env::var("MODELDIVE_TERM").ok().filter(|s| !s.is_empty())
}

fn terms_in(line: &str) -> Found {
    let lang = crate::lang::code();
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.len() > 4000 {
            f.clear();
        }
        f.entry((lang, line.to_string())).or_insert_with(|| glossary::find_terms(line)).clone()
    })
}

/// `Ui::paragraph`, with glossary terms underlined and explained. Returns the height used.
pub fn paragraph(ui: &mut Ui, r: Rect, s: &str, size: f32, font: Font, color: modeldive_ui::Color) -> f32 {
    let h = ui.paragraph(r, s, size, font, color);
    let force = forced();
    if !HOVER_ENABLED.with(Cell::get) && force.is_none() {
        return h;
    }
    let lines = ui.text.wrap(s, r.w, size, font, ui.canvas.scale);
    let lh = size * 1.5;
    let accent = ui.theme.series;
    for (i, line) in lines.iter().enumerate() {
        let y = r.y + i as f32 * lh;
        let lw = ui.text_width(line, size, font);
        let x0 = if ui.state.rtl { r.right() - lw } else { r.x };
        for (range, term) in terms_in(line) {
            let pieces = ui.text.span(line, range.clone(), size, font, ui.canvas.scale).filter(|p| !p.is_empty()).unwrap_or_else(|| {
                let before = ui.text_width(&line[..range.start], size, font);
                let w = ui.text_width(&line[range.clone()], size, font);
                vec![(before, before + w)]
            });
            for (a, b) in pieces {
                let hit = Rect::new(x0 + a, y, b - a, lh);
                let hot = ui.hover(hit);
                ui.canvas.fill_rect(Rect::new(hit.x, y + size * 1.32, hit.w, if hot { 1.6 } else { 1.0 }), accent.with_alpha(if hot { 0.9 } else { 0.45 }));
                if hot {
                    ui.set_cursor(Cursor::Hand);
                    HOVER.with(|h| h.set(Some((hit, term))));
                    if ui.input.pressed {
                        CLICKED.with(|c| c.set(Some(term)));
                    }
                } else if force.as_deref() == Some(term) && HOVER.with(|h| h.get().is_none()) {
                    HOVER.with(|h| h.set(Some((hit, term))));
                }
            }
        }
    }
    h
}

/// The view that shows a term on the real model, if any.
pub fn view_for(term: &str) -> Option<&'static str> {
    Some(match term {
        "token" | "tokenizer" | "vocabulary" | "bpe" | "sentencepiece" => "Tokenizer",
        "embedding" | "latent" => "Embeddings",
        "attention" | "query" | "key" | "value" => "Attention",
        "layer" | "transformer" | "encoder" | "decoder" | "rmsnorm" | "rope" | "alibi" | "mlp" | "swiglu" | "gelu" | "relu" | "silu" => "Architecture",
        "neuron" | "feature" | "superposition" | "probe" => "Logit lens",
        "logit" => "Logit lens",
        "moe" | "expert" | "router" => "Routing",
        "softmax" | "greedy" | "sampling" | "temperature" | "entropy" | "prefill" | "decode" => "Live",
        "perplexity" => "Perplexity",
        "mmlu" | "benchmark" => "Benchmark",
        "parameter" | "weight" | "tensor" | "matmul" => "Tensors",
        "quantisation" | "gguf" | "safetensors" | "bf16" | "fp16" | "int8" => "Health",
        "patch" => "Patching",
        "convolution" | "kernel" | "stride" | "pooling" | "channel" | "recurrence" | "lstm" | "gru" | "gate" | "bidirectional" => "Live network",
        _ => return None,
    })
}

/// Draw the card of the term hovered this frame (call last, above everything).
pub fn draw_card(ui: &mut Ui, t: f32) {
    let hovered = take_hover();
    if !HOVER_ENABLED.with(Cell::get) && forced().is_none() {
        return;
    }
    if let Some((anchor, id)) = hovered {
        if let Some(term) = glossary::get(id) {
            glossary::term_card(ui, anchor, term, t);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_mapped_view_exists() {
        let names: Vec<&str> = crate::views::all().iter().map(|v| v.name()).collect();
        for t in crate::glossary::TERMS {
            if let Some(v) = super::view_for(t.id) {
                assert!(names.contains(&v), "{} → {v}", t.id);
            }
        }
    }
}
