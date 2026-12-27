//! Beginner ML & AI learning system: a 6-step guided Learning Path and calm, plain-English
//! "What you're seeing" view banners for newcomers and students.

use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Cursor, Font, Ui};

use crate::lang::{mark, tr};
use crate::settings::Settings;

/// One milestone in the beginner ML & AI Learning Path.
pub struct Lesson {
    pub id: &'static str,
    pub step: usize,
    pub title: &'static str,
    pub summary: &'static str,
    pub view: &'static str,
    pub needs_model: bool,
}

/// 6-step hands-on path for learning how modern ML & AI models work.
pub const LEARNING_PATH: [Lesson; 6] = [
    Lesson {
        id: "from_zero",
        step: 1,
        title: mark("Start From Zero"),
        summary: mark("Short animated lessons for complete beginners, with voice"),
        view: "Start here",
        needs_model: false,
    },
    Lesson {
        id: "meet_model",
        step: 2,
        title: mark("Meet a Neural Network"),
        summary: mark("See how an AI model is built from layers and weights"),
        view: "Overview",
        needs_model: true,
    },
    Lesson {
        id: "tokens",
        step: 3,
        title: mark("How Words Become Numbers"),
        summary: mark("Type any sentence and watch text turn into numeric tokens"),
        view: "Tokenizer",
        needs_model: true,
    },
    Lesson {
        id: "live_think",
        step: 4,
        title: mark("Watch an AI Think Live"),
        summary: mark("Follow every predicted word and probability in slow motion"),
        view: "Live",
        needs_model: true,
    },
    Lesson {
        id: "inside_brain",
        step: 5,
        title: mark("Attention & Inside Layers"),
        summary: mark("See which words the model focuses on as it builds an answer"),
        view: "Attention",
        needs_model: true,
    },
    Lesson {
        id: "course_algos",
        step: 6,
        title: mark("Interactive Course & ML Algorithms"),
        summary: mark("Explore 100+ visual AI glossary cards and animated ML algorithms"),
        view: "Tutorial",
        needs_model: false,
    },
];

/// Map a view's canonical name to the Learning Path milestone it completes.
pub fn lesson_for_view(view: &str) -> Option<&'static str> {
    match view {
        "Start here" => Some("from_zero"),
        "Overview" | "Architecture map" => Some("meet_model"),
        "Tokenizer" | "Embeddings" => Some("tokens"),
        "Live" | "Chat" => Some("live_think"),
        "Attention" | "Logit lens" => Some("inside_brain"),
        "Tutorial" | "Math" | "Algorithms" => Some("course_algos"),
        _ => None,
    }
}

/// Count how many Learning Path milestones are completed.
pub fn completed_count(settings: &Settings) -> usize {
    LEARNING_PATH.iter().filter(|l| settings.lesson_done(l.id)).count()
}

/// Return the next uncompleted Learning Path milestone (if any).
pub fn next_lesson(settings: &Settings) -> Option<&'static Lesson> {
    LEARNING_PATH.iter().find(|l| !settings.lesson_done(l.id))
}

/// Plain-English one-line explanation + concrete "Try this" tip for key views.
pub struct ViewGuide {
    pub summary: &'static str,
    pub next_view: Option<(&'static str, &'static str)>,
    pub open_glossary: bool,
}

pub fn guide_for(view: &str, recurrent: bool) -> Option<ViewGuide> {
    Some(match view {
        "Overview" => ViewGuide {
            summary: mark("A model's identity card: how many parameters (weights) and stacked layers make up its brain."),
            next_view: Some(("Tokenizer", mark("Next: Tokenizer"))),
            open_glossary: false,
        },
        "Architecture map" => ViewGuide {
            summary: mark("A blueprint of how data flows from input tokens through layers to the final next-word guess."),
            next_view: Some(("Live", mark("Next: Watch Live"))),
            open_glossary: false,
        },
        "Chat" => ViewGuide {
            summary: mark("Talk directly with the model on your device. Lower Creativity gives steady facts; higher gives playful ideas."),
            next_view: Some(("Live", mark("See it think live"))),
            open_glossary: false,
        },
        "Live" => ViewGuide {
            summary: mark("Watch the model predict one word at a time — taller bars mean higher confidence in that word."),
            next_view: if recurrent {
                Some(("State", mark("Next: State")))
            } else {
                Some(("Attention", mark("Next: Attention")))
            },
            open_glossary: false,
        },
        "Tokenizer" => ViewGuide {
            summary: mark("AI reads numbers, not letters. Every coloured piece below is one token ID fed into the network."),
            next_view: Some(("Live", mark("Next: Watch Live"))),
            open_glossary: false,
        },
        "Embeddings" => ViewGuide {
            summary: mark("Each token lives as a point in space — words with similar meanings sit close together."),
            next_view: if recurrent {
                Some(("State", mark("Next: State")))
            } else {
                Some(("Attention", mark("Next: Attention")))
            },
            open_glossary: false,
        },
        "Attention" => ViewGuide {
            summary: mark("Brighter squares show which earlier words the model looked back at to understand the current word."),
            next_view: Some(("Logit lens", mark("Next: Logit lens"))),
            open_glossary: false,
        },
        "Logit lens" => ViewGuide {
            summary: mark("Peek at what the model would guess after every single layer — watch vague guesses sharpen into the answer."),
            next_view: Some(("Tutorial", mark("Open Visual Glossary"))),
            open_glossary: true,
        },
        "3-D world" => ViewGuide {
            summary: mark("Drag to look around the way your input takes through this model: what it reads, every layer with its real numbers, and its answer."),
            next_view: Some(("Overview", mark("Back to Overview"))),
            open_glossary: false,
        },
        "Math" => ViewGuide {
            summary: mark("Every formula here is tied to real numbers from the open model — switch tabs to step through layer math."),
            next_view: Some(("Tutorial", mark("Visual Glossary"))),
            open_glossary: true,
        },
        "Algorithms" => ViewGuide {
            summary: mark("Pick any classic ML or CS algorithm on the left and press Play to watch how it learns step by step."),
            next_view: Some(("Tutorial", mark("Visual Glossary"))),
            open_glossary: true,
        },
        "Hardware" => ViewGuide {
            summary: mark("Checks whether this model fits comfortably in your computer's RAM and GPU before you run or train it."),
            next_view: Some(("Chat", mark("Try Chat"))),
            open_glossary: false,
        },
        "Train" => ViewGuide {
            summary: mark("Training nudges weights tiny steps at a time to reduce prediction error (loss). Watch the loss curve drop."),
            next_view: Some(("Math", mark("See the Math"))),
            open_glossary: false,
        },
        "Convert" => ViewGuide {
            summary: mark("Quantisation shrinks weights from 16-bit to 4-bit numbers so big AI models run on everyday laptops."),
            next_view: Some(("Hardware", mark("Check Hardware"))),
            open_glossary: false,
        },
        "Design" => ViewGuide {
            summary: mark("Stack building blocks to design your own neural network and immediately see its parameter count and memory."),
            next_view: Some(("Architecture map", mark("Architecture map"))),
            open_glossary: false,
        },
        "Bioinformatics" => ViewGuide {
            summary: mark("Inspect 3-D AlphaFold protein structures and biological AI models right on your computer."),
            next_view: Some(("Tutorial", mark("Visual Glossary"))),
            open_glossary: true,
        },
        _ => return None,
    })
}

/// Outcome of drawing the calm beginner guide strip at the top of a view.
pub enum BannerAction {
    None,
    Go(&'static str),
    GoGlossary,
    DismissAll,
}

/// Draw a compact, calm 1-line beginner guide strip at the top of `area` when enabled.
/// Returns `(remaining_area, action)` so the view below never overlaps the banner.
pub fn draw_banner(ui: &mut Ui, settings: &Settings, area: Rect, view: &str, recurrent: bool) -> (Rect, BannerAction) {
    if !settings.learning_hints || settings.is_advanced() || area.h < 340.0 || area.w < 360.0 {
        return (area, BannerAction::None);
    }
    let Some(guide) = guide_for(view, recurrent) else {
        return (area, BannerAction::None);
    };
    let t = ui.theme.clone();
    let h = 40.0;
    let (strip, rest) = area.take_top(h);
    let pill = strip.pad(0.0, 0.0, 0.0, 10.0);
    if pill.w < 120.0 || pill.h < 22.0 {
        return (area, BannerAction::None);
    }

    ui.canvas.fill_round_rect(pill, 8.0, t.series.with_alpha(if t.dark { 0.13 } else { 0.08 }));
    ui.canvas.stroke_round_rect(pill, 8.0, 1.0, t.series.with_alpha(if t.dark { 0.28 } else { 0.20 }));

    // Leading "Guide" dot + tag.
    let dot_r = ui.at(pill, 10.0, 8.0, pill.y + (pill.h - 8.0) * 0.5, 8.0);
    ui.canvas.fill_circle(dot_r.x + 4.0, dot_r.y + 4.0, 3.5, t.series);

    let mut action = BannerAction::None;

    // Trailing dismiss X button.
    let close_r = ui.at(pill, pill.w - 26.0, 22.0, pill.y + (pill.h - 22.0) * 0.5, 22.0);
    let close_hover = ui.hover(close_r);
    if close_hover {
        ui.canvas.fill_round_rect(close_r, 6.0, t.wash);
        ui.set_cursor(Cursor::Hand);
    }
    let cx = close_r.x + close_r.w * 0.5;
    let cy = close_r.y + close_r.h * 0.5;
    let d = 3.5;
    let xcol = if close_hover { t.ink } else { t.muted };
    ui.canvas.line(cx - d, cy - d, cx + d, cy + d, 1.4, xcol);
    ui.canvas.line(cx + d, cy - d, cx - d, cy + d, 1.4, xcol);
    let hide_tip = tr("Hide beginner guides (turn back on anytime in Settings)");
    ui.tooltip(close_r, hide_tip.clone());
    if ui.clicked(close_r) | ui.a11y_control(Role::Button, close_r, &hide_tip, false) {
        action = BannerAction::DismissAll;
    }

    // Optional "Next step" compact link pill before X.
    let mut right_used = 32.0;
    if let Some((target_view, next_lbl_key)) = guide.next_view {
        if pill.w >= 540.0 {
            let next_lbl = tr(next_lbl_key);
            let nw = (ui.text_width(&next_lbl, 11.0, Font::Medium) + 18.0).min(170.0);
            let nr = ui.at(pill, pill.w - right_used - nw, nw, pill.y + (pill.h - 22.0) * 0.5, 22.0);
            let nh = ui.hover(nr);
            if nh {
                ui.set_cursor(Cursor::Hand);
            }
            ui.canvas.fill_round_rect(nr, 11.0, t.series.with_alpha(if nh { 0.28 } else { 0.16 }));
            ui.label_center(nr, &next_lbl, 11.0, Font::Medium, t.series_strong);
            if ui.clicked(nr) | ui.a11y_control(Role::Button, nr, &next_lbl, false) {
                action = if guide.open_glossary {
                    BannerAction::GoGlossary
                } else {
                    BannerAction::Go(target_view)
                };
            }
            right_used += nw + 8.0;
        }
    }

    let text_x = 24.0;
    let text_w = (pill.w - text_x - right_used - 6.0).max(40.0);
    let summary = tr(guide.summary);
    ui.label(ui.at(pill, text_x, text_w, pill.y, pill.h), &summary, 11.5, Font::Regular, t.ink2);

    (rest, action)
}
